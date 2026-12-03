"""Loss functions for reconstruction parameter optimization.

All loss functions take a reconstruction tensor and optical parameters,
and return a scalar to **minimize**. Functions that measure image quality
(higher = better) are negated so the optimizer minimizes.

All losses are normalized to be tile-size-invariant and handle both
2D ``(Y, X)`` and 3D ``(Z, Y, X)`` input by computing per-slice and
averaging over Z.
"""

from __future__ import annotations

from typing import Literal, Union

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor


class _LossBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MidbandPowerLossSettings(_LossBaseModel):
    """Maximize power in a midband spatial frequency annulus.

    The annulus is defined by fractions of the optical cutoff frequency
    ``2 * NA_det / wavelength``. Good default for general-purpose
    autofocus and parameter optimization.

    Parameters
    ----------
    midband_fractions : list[float]
        Inner and outer fractions of the cutoff frequency.
    """

    type: Literal["midband_power"] = "midband_power"
    midband_fractions: list[float] = Field(
        default=[0.125, 0.25],
        description="inner/outer fractions of cutoff frequency",
    )


class WeightedMidbandPowerLossSettings(_LossBaseModel):
    """High-frequency-biased rational spectral power objective with tempered drift.

    Maximizes a scale- and offset-invariant Hann-windowed spectral power ratio:

    ``J(phi) = sum(w_num * |FFT2(phi_win)|^2) / sum(w_den * |FFT2(phi_win)|^2)``

    Unlike unweighted midband power (which increases monotonically with scalar
    regularization because low-frequency WOTF drift dominates total variance),
    this objective weights upper-passband biological detail with a steep
    ``t^3.8`` curve, tempers ultra-low drift (``0.018x``) in the denominator,
    and penalizes outer WOTF-rim noise (``1.80x``), yielding a clean unimodal
    optimum in the high-resolution sweet spot.

    Parameters
    ----------
    midband_fractions : list[float]
        Inner and outer fractions of ``2 * NA_det / wavelength``.
    for_focus : bool
        If True, use smoother passband weighting (``0.25 + 0.75 * t^1.5``)
        better suited to coarse/fine defocus searches across large offsets.
    """

    type: Literal["weighted_midband_power"] = "weighted_midband_power"
    midband_fractions: list[float] = Field(
        default=[0.125, 0.25],
        description="inner/outer fractions of cutoff frequency",
    )
    for_focus: bool = Field(
        default=False,
        description="use smoother focus-search weighting instead of steep detail weighting",
    )


class AlternatingSliceCorrelationLossSettings(_LossBaseModel):
    """Maximize Pearson r between phase maps from even and odd acquisition planes.

    An optional annulus in cycles per micrometer is applied before the
    spatial mask. With multiple fields, each field contributes one r.
    """

    type: Literal["alternating_slice_correlation"] = "alternating_slice_correlation"
    band_cycles_per_um: tuple[float, float] | None = None

    @model_validator(mode="after")
    def validate_band(self):
        if self.band_cycles_per_um is not None:
            low, high = self.band_cycles_per_um
            if not 0 <= low < high < float("inf"):
                raise ValueError("band_cycles_per_um requires 0 <= low < high < infinity")
        return self


class TotalVariationLossSettings(_LossBaseModel):
    """Maximize total variation (mean of gradient magnitudes).

    Rewards sharp edges in the reconstruction. Operates in real space
    so it complements frequency-domain metrics. Always mean-normalized
    for tile-size invariance.
    """

    type: Literal["total_variation"] = "total_variation"


class LaplacianVarianceLossSettings(_LossBaseModel):
    """Maximize variance of the Laplacian (classic autofocus metric).

    The Laplacian highlights high-frequency content; its variance is
    highest for well-focused images. Produces a smooth loss landscape
    for defocus parameters. Already tile-size-invariant.
    """

    type: Literal["laplacian_variance"] = "laplacian_variance"


class NormalizedVarianceLossSettings(_LossBaseModel):
    """Maximize normalized variance: ``var(image) / mean(image)^2``.

    Rewards high contrast relative to brightness. Simple and
    differentiable. Already tile-size-invariant.
    """

    type: Literal["normalized_variance"] = "normalized_variance"


class SpectralFlatnessLossSettings(_LossBaseModel):
    """Maximize spectral flatness in the midband.

    Spectral flatness is the ratio of geometric to arithmetic mean of
    the power spectrum in the midband annulus. Rewards even distribution
    of power across frequencies. Already tile-size-invariant.

    Parameters
    ----------
    midband_fractions : list[float]
        Inner and outer fractions of the cutoff frequency.
    """

    type: Literal["spectral_flatness"] = "spectral_flatness"
    midband_fractions: list[float] = Field(
        default=[0.125, 0.25],
        description="inner/outer fractions of cutoff frequency",
    )


class NormalizedTenengradLossSettings(_LossBaseModel):
    """Maximize spatially masked, axial-Nyquist-bandlimited Normalized Tenengrad.

    Computes ``Mean_W(|grad(phi_bp)|^2) / Var_W(phi_hp)`` in real space after a
    smooth radial bandpass ``bp_spec``, making it scale-invariant, immune to
    discrete Z-sampling sawtooth beating (when ``dz_um`` is provided), penalizing
    out-of-band sensor noise in the denominator, and supporting both adaptive
    mitotic-sphere outlier masking and explicit boolean spatial ROI masks.

    Designed for ``z_focus_offset`` and low-order aberration optimization (not
    for scalar ``regularization_strength`` tuning, where ``weighted_midband_power``
    should be used).
    """

    type: Literal["normalized_tenengrad"] = "normalized_tenengrad"
    dz_um: float | None = Field(
        default=None,
        description="optional physical axial step (um) used to cap the passband below axial Nyquist",
    )
    mitotic_outlier_mask: bool = Field(
        default=True,
        description="dilate-mask compact extreme high-phase mitotic spheres / floating debris",
    )


LossSettings = Union[
    AlternatingSliceCorrelationLossSettings,
    MidbandPowerLossSettings,
    WeightedMidbandPowerLossSettings,
    NormalizedTenengradLossSettings,
    TotalVariationLossSettings,
    LaplacianVarianceLossSettings,
    NormalizedVarianceLossSettings,
    SpectralFlatnessLossSettings,
]


def build_loss_fn(
    loss_settings: LossSettings,
    NA_det: float,
    wavelength: float,
    pixel_size: float,
    *,
    NA_ill: float | None = None,
    mask: Tensor | None = None,
):
    """Create a loss function from settings and optical parameters.

    Parameters
    ----------
    loss_settings : LossSettings
        One of the loss settings classes.
    NA_det : float
        Detection numerical aperture.
    wavelength : float
        Illumination/emission wavelength.
    pixel_size : float
        Object-space pixel size.
    NA_ill : float, optional
        Illumination numerical aperture. When provided, sets the coherent WOTF
        cutoff ``(NA_det + NA_ill) / wavelength`` for ``weighted_midband_power``.

    Returns
    -------
    callable
        Function that takes a 2D ``(Y, X)`` or 3D ``(Z, Y, X)``
        reconstruction tensor and returns a scalar loss to minimize.
    """
    if isinstance(loss_settings, AlternatingSliceCorrelationLossSettings):
        return _make_alternating_loss(pixel_size, loss_settings.band_cycles_per_um, mask)
    if isinstance(loss_settings, NormalizedTenengradLossSettings):
        return _make_normalized_tenengrad_loss(
            NA_det,
            wavelength,
            pixel_size,
            NA_ill=NA_ill,
            dz_um=loss_settings.dz_um,
            mitotic_outlier_mask=loss_settings.mitotic_outlier_mask,
            mask=mask,
        )
    if mask is not None:
        raise ValueError(
            "A spatial mask is supported for alternating_slice_correlation and normalized_tenengrad only"
        )
    if loss_settings.type == "midband_power":
        return _make_midband_power_loss(
            NA_det,
            wavelength,
            pixel_size,
            loss_settings.midband_fractions,
        )
    elif loss_settings.type == "weighted_midband_power":
        return _make_weighted_midband_power_loss(
            NA_det,
            wavelength,
            pixel_size,
            loss_settings.midband_fractions,
            NA_ill=NA_ill,
            for_focus=loss_settings.for_focus,
        )
    elif loss_settings.type == "total_variation":
        return _make_total_variation_loss()
    elif loss_settings.type == "laplacian_variance":
        return _make_laplacian_variance_loss()
    elif loss_settings.type == "normalized_variance":
        return _make_normalized_variance_loss()
    elif loss_settings.type == "spectral_flatness":
        return _make_spectral_flatness_loss(
            NA_det,
            wavelength,
            pixel_size,
            loss_settings.midband_fractions,
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_settings.type}")


def _make_alternating_loss(pixel_size, band, mask):
    from waveorder._pixel_size import YXPixelSize

    spacing = YXPixelSize.from_value(pixel_size)

    def loss_fn(maps: Tensor) -> Tensor:
        if maps.ndim not in (3, 4) or maps.shape[-3] != 2:
            raise ValueError("Expected two alternating phase maps per field, (..., 2, Y, X)")
        if maps.ndim == 3:
            maps = maps.unsqueeze(0)
        if band is not None:
            ny, nx = maps.shape[-2:]
            fy = torch.fft.fftfreq(ny, spacing.y, device=maps.device)
            fx = torch.fft.rfftfreq(nx, spacing.x, device=maps.device)
            radius = torch.hypot(fy[:, None], fx)
            keep = (radius >= band[0]) & (radius < band[1])
            if not keep.any():
                raise ValueError("The requested band contains no Fourier bins")
            maps = torch.fft.irfft2(torch.fft.rfft2(maps) * keep, s=(ny, nx))
        if mask is None:
            centered = maps - maps.mean(dim=(-2, -1), keepdim=True)
        else:
            roi = torch.as_tensor(mask, device=maps.device)
            if roi.dtype != torch.bool or roi.shape not in (maps.shape[-2:], maps[:, 0].shape):
                raise ValueError("mask must be boolean YX or BYX matching the input fields")
            count = roi.sum(dim=(-2, -1), keepdim=True)
            if (count < 2).any():
                raise ValueError("At least two masked pixels are needed per field")
            roi = roi.unsqueeze(-3)
            mean = (maps * roi).sum(dim=(-2, -1), keepdim=True) / count.unsqueeze(-3)
            centered = (maps - mean) * roi
        vectors = centered.flatten(-2)
        norms = torch.linalg.vector_norm(vectors, dim=-1)
        r = (vectors[:, 0] * vectors[:, 1]).sum(-1) / norms.prod(-1).clamp_min(1e-18)
        return 1 - r.mean()

    return loss_fn


def _make_midband_power_loss(NA_det, wavelength, pixel_size, midband_fractions):
    from waveorder.focus import compute_midband_power

    def loss_fn(recon: Tensor) -> Tensor:
        power = compute_midband_power(
            recon,
            NA_det=NA_det,
            lambda_ill=wavelength,
            pixel_size=pixel_size,
            midband_fractions=midband_fractions,
        )
        # compute_midband_power sums over masked pixels; normalize
        # by mask size for tile-size invariance
        if recon.ndim == 2:
            Y, X = recon.shape
        else:
            _, Y, X = recon.shape

        import numpy as np

        from waveorder import util

        _, _, fxx, fyy = util.gen_coordinate((Y, X), pixel_size)
        frr = np.sqrt(fxx**2 + fyy**2)
        cutoff = 2 * NA_det / wavelength
        n_masked = ((frr > cutoff * midband_fractions[0]) & (frr < cutoff * midband_fractions[1])).sum()

        loss = -power / max(n_masked, 1)
        if loss.ndim > 0:
            loss = loss.mean()
        return loss

    return loss_fn


def _make_weighted_midband_power_loss(
    NA_det: float,
    wavelength: float,
    pixel_size,
    midband_fractions: list[float],
    *,
    NA_ill: float | None = None,
    for_focus: bool = False,
):
    import numpy as np

    from waveorder._pixel_size import YXPixelSize

    px = YXPixelSize.from_value(pixel_size)
    cutoff = 2.0 * float(NA_det) / float(wavelength)
    wotf_cutoff = (float(NA_det) + float(NA_ill)) / float(wavelength) if NA_ill is not None else None
    f_nyq = min(0.5 / px.y, 0.5 / px.x)
    low_f = float(midband_fractions[0]) * cutoff
    high_f = float(midband_fractions[1]) * cutoff
    if high_f > f_nyq + 1e-9:
        raise ValueError("The mid-band extends above Nyquist. Lower its upper fraction.")

    cache: dict[tuple[int, int, torch.device], tuple[Tensor, Tensor, Tensor, Tensor]] = {}

    def _get_weights(ny: int, nx: int, device: torch.device):
        key = (ny, nx, device)
        cached = cache.get(key)
        if cached is not None:
            return cached

        fy = np.fft.fftfreq(ny, px.y)
        fx = np.fft.fftfreq(nx, px.x)
        fr = np.hypot(fy[:, None], fx[None, :])
        band = (fr > low_f) & (fr < high_f)
        if not band.any():
            raise ValueError("The mid-band has no FFT bins. Widen the band or increase the crop.")

        window = np.outer(np.hanning(ny), np.hanning(nx))
        f_wotf = float(wotf_cutoff) if wotf_cutoff is not None else cutoff
        f_bound = min(f_wotf, f_nyq)

        if for_focus:
            t = np.clip((fr - low_f) / max(high_f - low_f, 1e-12), 0.0, 1.0)
            w_num = np.where(band, 0.25 + 0.75 * (t**1.5), 0.0)
            w_den = np.ones_like(fr, dtype=np.float64)
            w_den[0, 0] = 0.0
        else:
            if wotf_cutoff is not None:
                f_top = min(0.78 * f_bound, max(high_f, 0.72 * f_bound))
            else:
                f_top = high_f
            f_drift = max(0.025 * f_bound, min(0.045 * f_bound, 0.35 * low_f))

            w_num = np.zeros_like(fr, dtype=np.float64)
            in_cell = (fr >= f_drift) & (fr < low_f)
            in_main = (fr >= low_f) & (fr <= f_top)
            t = np.clip((fr - low_f) / max(f_top - low_f, 1e-12), 0.0, 1.0)
            w_num[in_cell] = 0.012
            w_num[in_main] = 0.018 + 0.982 * (t[in_main] ** 3.8)
            w_num[0, 0] = 0.0

            w_den = np.ones_like(fr, dtype=np.float64)
            w_den[(fr > 0) & (fr < f_drift)] = 0.018
            rim_start = max(f_top + 1e-9, 0.80 * f_bound) if wotf_cutoff is not None else f_top + 1e-9
            w_den[fr > f_top] = 1.20
            w_den[fr >= rim_start] = 1.80
            w_den[0, 0] = 0.0

        win_t = torch.as_tensor(window, dtype=torch.float32, device=device)
        win_sum = win_t.sum().clamp_min(1e-12)
        wn_t = torch.as_tensor(w_num, dtype=torch.float32, device=device)
        wd_t = torch.as_tensor(w_den, dtype=torch.float32, device=device)
        cache[key] = (win_t, win_sum, wn_t, wd_t)
        return cache[key]

    def _score_2d(img: Tensor) -> Tensor:
        ny, nx = img.shape[-2], img.shape[-1]
        win_t, win_sum, wn_t, wd_t = _get_weights(ny, nx, img.device)
        mean = (img * win_t).sum(dim=(-2, -1), keepdim=True) / win_sum
        centered = (img - mean) * win_t
        power = torch.abs(torch.fft.fft2(centered)) ** 2
        num = (wn_t * power).sum(dim=(-2, -1))
        den = (wd_t * power).sum(dim=(-2, -1)).clamp_min(1e-20)
        return -(num / den)

    def loss_fn(recon: Tensor) -> Tensor:
        val = _score_2d(recon.float())
        if val.ndim > 0:
            val = val.mean()
        return val

    return loss_fn


def _make_total_variation_loss():
    def _tv_2d(img: Tensor) -> Tensor:
        dy = img[1:, :] - img[:-1, :]
        dx = img[:, 1:] - img[:, :-1]
        return (dy.abs().mean() + dx.abs().mean()) / 2

    def loss_fn(recon: Tensor) -> Tensor:
        if recon.ndim == 2:
            return -_tv_2d(recon)
        # 3D: average TV over all slices
        tv = torch.stack([_tv_2d(recon[z]) for z in range(recon.shape[0])])
        return -tv.mean()

    return loss_fn


def _make_laplacian_variance_loss():
    def _lap_var_2d(img: Tensor) -> Tensor:
        kernel = (
            torch.tensor(
                [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                dtype=img.dtype,
                device=img.device,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )
        padded = img.unsqueeze(0).unsqueeze(0)
        lap = torch.nn.functional.conv2d(padded, kernel, padding=1)
        return lap.var()

    def loss_fn(recon: Tensor) -> Tensor:
        if recon.ndim == 2:
            return -_lap_var_2d(recon)
        vals = torch.stack([_lap_var_2d(recon[z]) for z in range(recon.shape[0])])
        return -vals.mean()

    return loss_fn


def _make_normalized_variance_loss():
    def _nvar_2d(img: Tensor) -> Tensor:
        mean = img.mean()
        var = img.var()
        return var / (mean**2 + 1e-12)

    def loss_fn(recon: Tensor) -> Tensor:
        if recon.ndim == 2:
            return -_nvar_2d(recon)
        vals = torch.stack([_nvar_2d(recon[z]) for z in range(recon.shape[0])])
        return -vals.mean()

    return loss_fn


def _make_spectral_flatness_loss(NA_det, wavelength, pixel_size, midband_fractions):
    from waveorder import util

    def _flatness_2d(img: Tensor) -> Tensor:
        Y, X = img.shape
        device = img.device

        _, _, fxx, fyy = util.gen_coordinate((Y, X), pixel_size)
        frr = torch.sqrt(fxx**2 + fyy**2).to(device)
        cutoff = 2 * NA_det / wavelength
        mask = torch.logical_and(
            frr > cutoff * midband_fractions[0],
            frr < cutoff * midband_fractions[1],
        )

        power = torch.abs(torch.fft.fftn(img.float(), dim=(-2, -1)))
        midband_power = power[mask]

        log_mean = midband_power.log().mean()
        arith_mean = midband_power.mean()
        return log_mean.exp() / (arith_mean + 1e-12)

    def loss_fn(recon: Tensor) -> Tensor:
        if recon.ndim == 2:
            return -_flatness_2d(recon)
        vals = torch.stack([_flatness_2d(recon[z]) for z in range(recon.shape[0])])
        return -vals.mean()

    return loss_fn


def _make_normalized_tenengrad_loss(
    NA_det: float,
    wavelength: float,
    pixel_size,
    *,
    NA_ill: float | None = None,
    dz_um: float | None = None,
    mitotic_outlier_mask: bool = True,
    mask: Tensor | None = None,
):
    import math
    import torch.nn.functional as F
    from waveorder._pixel_size import YXPixelSize

    px = YXPixelSize.from_value(pixel_size)
    max_px = max(float(px.y), float(px.x))
    min_px = min(float(px.y), float(px.x))
    na_d = float(NA_det)
    na_i = float(NA_ill) if NA_ill is not None else na_d
    wl = float(wavelength)
    f_nyq = 0.5 / max_px
    f_wotf = (na_d + na_i) / wl
    f_bound = min(f_wotf, f_nyq)
    if dz_um is not None and dz_um > 0:
        f_axial_safe = 0.5 / max(float(dz_um) * na_d, 1e-6)
        f_hi = min(0.75 * f_bound, 1.15 * f_axial_safe)
    else:
        f_hi = 0.75 * f_bound

    spec_cache: dict[tuple[int, int, torch.device], tuple[Tensor, Tensor, Tensor, int]] = {}

    def _get_filters(ny: int, nx: int, dev: torch.device):
        key = (ny, nx, dev)
        cached = spec_cache.get(key)
        if cached is not None:
            return cached
        fy = torch.fft.fftfreq(ny, float(px.y), device=dev)[:, None]
        fx = torch.fft.fftfreq(nx, float(px.x), device=dev)[None, :]
        fr = torch.hypot(fy, fx)
        f_fund = 1.5 / (max(ny, nx) * max_px)
        hp = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp((fr - 0.5 * f_fund) / max(f_fund, 1e-6), 0.0, 1.0)))
        lp = 0.5 * (1.0 + torch.cos(math.pi * torch.clamp((fr - 0.68 * f_hi) / max(0.36 * f_hi, 1e-6), 0.0, 1.0)))
        hp_spec = hp.to(torch.float32)
        hp_spec[0, 0] = 0.0
        bp_spec = (hp * lp).to(torch.float32)
        bp_spec[0, 0] = 0.0

        min_dim = min(ny, nx)
        border = min(14, max(2, min_dim // 16)) if min_dim >= 32 else 1
        interior = torch.zeros((ny - 1, nx - 1), dtype=torch.float32, device=dev)
        if ny - 1 - border > border and nx - 1 - border > border:
            interior[border : ny - 1 - border, border : nx - 1 - border] = 1.0
        else:
            interior.fill_(1.0)
        cone_px = max(3, min(24, round(3.0 * (float(dz_um) if dz_um else 1.0) * 0.5 / max(min_px, 1e-3))))
        cone_px = min(cone_px, max(1, min_dim // 6))
        spec_cache[key] = (bp_spec, hp_spec, interior, int(cone_px))
        return spec_cache[key]

    def _score_batch(imgs: Tensor, roi_mask: Tensor | None) -> Tensor:
        # imgs: (B, Y, X)
        B, ny, nx = imgs.shape
        bp_spec, hp_spec, interior, cp = _get_filters(ny, nx, imgs.device)
        spec = torch.fft.fft2(imgs.float())
        phi_bp = torch.fft.ifft2(spec * bp_spec[None]).real
        phi_hp = torch.fft.ifft2(spec * hp_spec[None]).real

        with torch.no_grad():
            w = interior[None].expand(B, -1, -1).clone()
            if mitotic_outlier_mask and min(ny, nx) >= 16:
                abs_p = imgs.detach().float().abs()
                q98 = torch.quantile(abs_p.flatten(-2), 0.98, dim=-1)[:, None, None]
                thresh = torch.clamp(3.5 * q98, min=1.8, max=5.5)
                outlier = (abs_p > thresh).to(torch.float32)
                dil = F.max_pool2d(outlier[:, None], kernel_size=2 * cp + 1, stride=1, padding=cp)[:, 0]
                clean = (dil[:, :-1, :-1] < 0.5).to(torch.float32) * w
                valid_frac = clean.mean(dim=(-2, -1), keepdim=True)
                w = torch.where(valid_frac >= 0.25, clean, w)
            if roi_mask is not None:
                rm = torch.as_tensor(roi_mask, device=imgs.device)
                if rm.dtype != torch.bool:
                    raise ValueError("mask must be a boolean tensor")
                if rm.shape == (ny, nx):
                    rm_sub = (rm[:-1, :-1] & rm[:-1, 1:] & rm[1:, :-1]).to(torch.float32)[None].expand(B, -1, -1)
                elif rm.shape == (B, ny, nx):
                    rm_sub = (rm[:, :-1, :-1] & rm[:, :-1, 1:] & rm[:, 1:, :-1]).to(torch.float32)
                else:
                    raise ValueError(f"mask shape {tuple(rm.shape)} must match {(ny, nx)} or {(B, ny, nx)}")
                w = w * rm_sub

        w_sum = torch.clamp(w.sum(dim=(-2, -1)), min=1.0)
        gx = phi_bp[:, :-1, 1:] - phi_bp[:, :-1, :-1]
        gy = phi_bp[:, 1:, :-1] - phi_bp[:, :-1, :-1]
        g_energy = ((gx * gx + gy * gy) * w).sum(dim=(-2, -1)) / w_sum

        sub_hp = phi_hp[:, :-1, :-1]
        p_mean = (sub_hp * w).sum(dim=(-2, -1), keepdim=True) / w_sum[:, None, None]
        p_var = torch.clamp((((sub_hp - p_mean) ** 2) * w).sum(dim=(-2, -1)) / w_sum, min=1e-12)
        return -(g_energy / p_var)

    def loss_fn(recon: Tensor) -> Tensor:
        if recon.ndim == 2:
            return _score_batch(recon.unsqueeze(0), mask).squeeze(0)
        if recon.ndim == 3:
            return _score_batch(recon, mask).mean()
        raise ValueError(f"Expected 2D or 3D reconstruction tensor, got shape {tuple(recon.shape)}")

    return loss_fn
