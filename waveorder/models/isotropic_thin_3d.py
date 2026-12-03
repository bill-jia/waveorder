from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from typing import Literal, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from waveorder import optics, sampling, util
from waveorder._pixel_size import YXPixelSize
from waveorder.filter import apply_filter_bank
from waveorder.reconstruct import tikhonov_regularized_inverse_filter

_COMPACT_DYNAMIC_Z_GRID = 768


def _auto_wotf_batch_z(os_shape: tuple[int, int], nz: int) -> int:
    """Choose a bounded Z-chunk size for oversampled 2D WOTF FFTs."""
    pixels = int(os_shape[0]) * int(os_shape[1])
    if pixels >= 45_000_000:  # e.g. 8336x8336 (2x oversampled 4168x4168)
        return 1
    if pixels >= 20_000_000:  # e.g. 6000x6000
        return 2
    if pixels >= 8_000_000:  # e.g. 4096x4096
        return 4
    return max(1, int(nz))


def _auto_recon_z_chunk(yx_shape: tuple[int, int], nz: int) -> int:
    """Choose a bounded Z-chunk size for streamed full-frame FFT contraction."""
    pixels = int(yx_shape[0]) * int(yx_shape[1])
    if pixels >= 12_000_000:  # e.g. 4168x4168 (prime factor 521 -> Bluestein cuFFT)
        return 3
    if pixels >= 6_500_000:  # e.g. 3000x3000
        return 5
    return max(1, int(nz))


def _requires_grad(*values) -> bool:
    for v in values:
        if isinstance(v, Tensor) and v.requires_grad:
            return True
        if isinstance(v, (list, tuple)):
            for item in v:
                if isinstance(item, Tensor) and item.requires_grad:
                    return True
    return False


def focus_z_index(nz: int, z_focus_offset: float = 0.0) -> int:
    """Slice index closest to zero optical defocus ``(nz // 2 - z + z_focus_offset) == 0``."""
    return max(0, min(nz - 1, int(round(nz // 2 + float(z_focus_offset)))))


def select_focus_rois(zyx: np.ndarray | Tensor, crop_px: int = 256, max_tiles: int = 4) -> list[tuple[int, int]]:
    """Select up to ``max_tiles`` central ``(y0, x0)`` tiles rich in adherent-monolayer contrast.

    Tiles the central 80% of the frame with a dense grid (up to ``12x12 = 144`` patches,
    eliminating blind gaps between sparse pinholes), scores each patch by slice-mean-normalized
    Winsorized upper-half variance ``mean(clip(|I_hi/mean_hi - I_lo/mean_lo| - p50, 0, p99 - p50)^2)``
    (sensitive down to a single cell at ~1-2% tile occupancy while capping <1% dust/caustic
    spikes), and rejects empty background tiles near the frame's shot-noise floor so sparse
    FOVs are never outvoted by cell-free crops.
    """
    arr = zyx.detach().cpu().numpy() if isinstance(zyx, Tensor) else np.asarray(zyx)
    nz, y, x = arr.shape
    if y <= crop_px or x <= crop_px:
        return [(max(0, (y - crop_px) // 2), max(0, (x - crop_px) // 2))]
    stride = 4 if min(y, x) >= 512 else 1
    z_lo = max(0, nz // 2 - max(1, nz // 4))
    z_hi = min(nz - 1, nz // 2 + max(1, nz // 4))
    hi_s = arr[z_hi, ::stride, ::stride].astype(np.float32)
    lo_s = arr[z_lo, ::stride, ::stride].astype(np.float32)
    hi_s *= 1.0 / max(float(hi_s.mean()), 1e-12)
    lo_s *= 1.0 / max(float(lo_s.mean()), 1e-12)
    diff = np.abs(hi_s - lo_s)

    cs = max(8, crop_px // stride)
    hy, hx = diff.shape
    margin_y = min(int(0.10 * hy), max(0, (hy - cs) // 2))
    margin_x = min(int(0.10 * hx), max(0, (hx - cs) // 2))
    span_y = max(1, hy - cs - 2 * margin_y)
    span_x = max(1, hx - cs - 2 * margin_x)
    ny_grid = int(np.clip(round(span_y / max(cs, 1)) + 1, 4, 12))
    nx_grid = int(np.clip(round(span_x / max(cs, 1)) + 1, 4, 12))
    y_starts = np.unique(np.linspace(margin_y, max(margin_y, hy - cs - margin_y), ny_grid, dtype=int))
    x_starts = np.unique(np.linspace(margin_x, max(margin_x, hx - cs - margin_x), nx_grid, dtype=int))

    patches = []
    coords: list[tuple[int, int]] = []
    for ys in y_starts:
        y0 = min(int(ys * stride), y - crop_px)
        for xs in x_starts:
            x0 = min(int(xs * stride), x - crop_px)
            patches.append(diff[ys : ys + cs, xs : xs + cs].ravel())
            coords.append((y0, x0))

    patch_mat = np.stack(patches, axis=0)
    p50, p99 = np.percentile(patch_mat, [50.0, 99.0], axis=1)
    cap = np.maximum(p99 - p50, 1e-9)
    excess = np.clip(patch_mat - p50[:, None], 0.0, cap[:, None])
    scores = np.mean(excess * excess, axis=1)

    order = np.argsort(scores)[::-1]
    best_score = float(scores[order[0]])
    noise_floor = float(np.percentile(scores, 15.0)) if len(scores) >= 8 else 0.0
    min_keep_score = max(0.25 * best_score, 2.0 * noise_floor)

    chosen: list[tuple[int, int]] = []
    for idx in order:
        sc = float(scores[idx])
        if chosen and sc < min_keep_score:
            break
        y0, x0 = coords[int(idx)]
        if all(abs(y0 - cy) >= crop_px // 2 or abs(x0 - cx) >= crop_px // 2 for cy, cx in chosen):
            chosen.append((y0, x0))
            if len(chosen) >= max_tiles:
                break
    return chosen or [((y - crop_px) // 2, (x - crop_px) // 2)]


class OpticalWorkspace:
    """Z-independent pupils, axial oblique propagation factor, and cuboid index maps.

    Precomputes the oversampled frequency grids, detection pupil (with optional
    Zernike aberrations), tilted Ewald-sphere illumination pupil, normalization
    factor, and target-cuboid FFT index maps once so WOTF construction across
    multiple defocus planes or focus offsets avoids redundant oversampled setup.
    """

    def __init__(
        self,
        yx_shape: tuple[int, int],
        yx_pixel_size: float | YXPixelSize,
        wavelength_illumination: float,
        index_of_refraction_media: float,
        numerical_aperture_illumination: float,
        numerical_aperture_detection: float,
        tilt_angle_zenith: float = 0.0,
        tilt_angle_azimuth: float = 0.0,
        device: str | torch.device | None = None,
        pupil_steepness: float = 10000.0,
        zernike_coefficients: list | None = None,
        half_plane: bool | None = None,
    ):
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.yx_shape = (int(yx_shape[0]), int(yx_shape[1]))
        y, x = self.yx_shape
        self.even_yx = (y % 2 == 0) and (x % 2 == 0)
        self.half_plane = self.even_yx if half_plane is None else bool(half_plane and self.even_yx)
        self.spec_w = (x // 2 + 1) if self.half_plane else x

        na_ill_f = float(numerical_aperture_illumination)
        na_det_f = float(numerical_aperture_detection)
        if na_ill_f >= na_det_f:
            warnings.warn(
                "numerical_aperture_illumination is >= "
                "numerical_aperture_detection. Setting "
                "numerical_aperture_illumination to 0.9 * "
                "numerical_aperture_detection to avoid singularities."
            )
            clamped_ill = 0.9 * na_det_f
        else:
            clamped_ill = na_ill_f

        px = YXPixelSize.from_value(yx_pixel_size)
        self.yx_pixel_size = px
        self.wavelength_illumination = float(wavelength_illumination)
        self.index_of_refraction_media = float(index_of_refraction_media)
        self.na_ill = na_ill_f
        self.na_det = na_det_f

        trans_nyq = sampling.transverse_nyquist(self.wavelength_illumination, na_ill_f, na_det_f)
        y_factor = int(np.ceil(px.y / trans_nyq))
        x_factor = int(np.ceil(px.x / trans_nyq))
        yos, xos = y * y_factor, x * x_factor
        self.os_shape = (yos, xos)
        os_px = YXPixelSize(y=px.y / y_factor, x=px.x / x_factor)

        fyy, fxx = util.generate_frequencies(self.os_shape, os_px, device=self.device)
        frr = torch.sqrt(fyy * fyy + fxx * fxx)

        det_pupil = optics.generate_pupil(frr, na_det_f, self.wavelength_illumination, steepness=pupil_steepness)
        if zernike_coefficients is not None:
            zernike_phase = optics.compute_zernike_phase(
                fxx,
                fyy,
                na_det_f,
                self.wavelength_illumination,
                zernike_coefficients,
            )
            det_pupil_aberrated = det_pupil * torch.exp(1j * zernike_phase)
        else:
            det_pupil_aberrated = det_pupil

        ill_pupil = optics.generate_tilted_pupil(
            fxx,
            fyy,
            clamped_ill,
            self.wavelength_illumination,
            self.index_of_refraction_media,
            float(tilt_angle_zenith),
            float(tilt_angle_azimuth),
        )

        wl_media = self.wavelength_illumination / self.index_of_refraction_media
        arg = torch.clamp(1.0 - (wl_media * frr) ** 2, min=0.0)
        self.two_pi_oblique = (2.0 * math.pi / wl_media) * torch.sqrt(arg)

        # In isotropic_thin_3d: det_prop = det_pupil_aberrated * (det_pupil * exp(i * z * 2pi * oblique))
        self.p0 = det_pupil_aberrated * det_pupil
        if not self.p0.is_complex():
            self.p0 = self.p0.to(torch.float32)
        else:
            self.p0 = self.p0.to(torch.complex64)
        self.sp0 = ill_pupil * self.p0
        p0_abs2 = (self.p0.real * self.p0.real + self.p0.imag * self.p0.imag) if self.p0.is_complex() else (self.p0 * self.p0)
        self.inv_i_norm = float((1.0 / torch.sum(ill_pupil * p0_abs2)).item())

        full_y_idx = sampling.nd_fourier_central_cuboid(torch.arange(yos, device=self.device), (y,))
        full_x_idx = sampling.nd_fourier_central_cuboid(torch.arange(xos, device=self.device), (x,))
        self.y_idx = full_y_idx
        self.x_idx = full_x_idx[: self.spec_w]
        self.neg_y_idx = (-self.y_idx) % yos
        self.neg_x_idx = (-self.x_idx) % xos

        if self.half_plane:
            # For exact rfft2 equivalence on the single Nyquist row ky = y // 2 when y_factor > 1 & tilted:
            # F_full[y // 2, -kx] lives at column index full_x_idx[(-kx) % x] in the target cuboid.
            neg_kx_in_cuboid = (-torch.arange(self.spec_w, device=self.device)) % x
            self.nyq_row_x_neg = full_x_idx[neg_kx_in_cuboid]
            self.nyq_row_nx_neg = (-self.nyq_row_x_neg) % xos
        else:
            self.nyq_row_x_neg = None
            self.nyq_row_nx_neg = None


def _resolve_z_positions(
    nz: int | None,
    z_pixel_size: float | None,
    z_focus_offset: float,
    invert_phase_contrast: bool,
    device: torch.device,
    z_position_list: Union[list, Tensor, None] = None,
) -> Tensor:
    if z_position_list is not None:
        z_list = torch.as_tensor(z_position_list, dtype=torch.float32, device=device)
    else:
        if nz is None or z_pixel_size is None:
            raise ValueError("Provide either z_position_list or both nz and z_pixel_size")
        z_list = (
            (int(nz) // 2 - torch.arange(int(nz), dtype=torch.float32, device=device) + float(z_focus_offset))
            * float(z_pixel_size)
        )
    if invert_phase_contrast:
        z_list = -z_list
    return z_list


def calculate_wotf_and_gram(
    ws: OpticalWorkspace,
    nz: int | None = None,
    z_pixel_size: float | None = None,
    z_focus_offset: float = 0.0,
    invert_phase_contrast: bool = False,
    batch_z: int | None = None,
    z_position_list: Union[list, Tensor, None] = None,
):
    """Compute half-plane (even YX) or full-plane WOTF ``(a_tf, p_tf)`` and 2x2 Gram accumulators.

    Uses Z-chunked 3-FFT conjugate WOTF indexing so peak GPU memory remains bounded
    even for large oversampled grids (e.g. ``8336x8336``), and computes the peak
    squared phase singular value ``s2_max`` analytically from the 2x2 Hermitian
    Gram eigenvalues without invoking ``torch.linalg.svd``.
    """
    dev = ws.device
    y, _ = ws.yx_shape
    sw = ws.spec_w
    z_list = _resolve_z_positions(
        nz, z_pixel_size, z_focus_offset, invert_phase_contrast, dev, z_position_list=z_position_list
    )
    nz_resolved = int(z_list.shape[0])
    if batch_z is None:
        batch_z = _auto_wotf_batch_z(ws.os_shape, nz_resolved)

    a_tf = torch.empty((nz_resolved, y, sw), dtype=torch.complex64, device=dev)
    p_tf = torch.empty((nz_resolved, y, sw), dtype=torch.complex64, device=dev)
    g00 = torch.zeros((y, sw), dtype=torch.float32, device=dev)
    g11 = torch.zeros((y, sw), dtype=torch.float32, device=dev)
    g01 = torch.zeros((y, sw), dtype=torch.complex64, device=dev)

    if ws.half_plane:
        a_nyq_neg = torch.empty((nz_resolved, sw), dtype=torch.complex64, device=dev)
        p_nyq_neg = torch.empty((nz_resolved, sw), dtype=torch.complex64, device=dev)
        y_nyq = ws.y_idx[y // 2]
        ny_nyq = ws.neg_y_idx[y // 2]
    else:
        a_nyq_neg = None
        p_nyq_neg = None

    inv_i = ws.inv_i_norm
    yi = ws.y_idx[:, None]
    xi = ws.x_idx[None, :]
    nyi = ws.neg_y_idx[:, None]
    nxi = ws.neg_x_idx[None, :]

    for z0 in range(0, nz_resolved, batch_z):
        z1 = min(z0 + batch_z, nz_resolved)
        zb = z_list[z0:z1, None, None]
        angle = zb * ws.two_pi_oblique[None, :, :]
        phi = torch.polar(torch.ones_like(angle), angle)
        del angle
        p_hat = torch.fft.fft2(ws.p0[None, :, :] * phi)
        sp_hat = torch.fft.fft2(ws.sp0[None, :, :] * phi)
        del phi
        c_prod = torch.conj(sp_hat) * p_hat
        del p_hat, sp_hat
        h1_os = torch.fft.ifft2(c_prod)
        del c_prod

        h1_sub = h1_os[:, yi, xi]
        h2_sub = torch.conj(h1_os[:, nyi, nxi])
        ab = (h1_sub + h2_sub) * inv_i
        ph = (h1_sub - h2_sub) * (inv_i * 1j)
        del h1_sub, h2_sub

        if ws.half_plane:
            h1_nr = h1_os[:, y_nyq, ws.nyq_row_x_neg]
            h2_nr = torch.conj(h1_os[:, ny_nyq, ws.nyq_row_nx_neg])
            a_nyq_neg[z0:z1] = (h1_nr + h2_nr) * inv_i
            p_nyq_neg[z0:z1] = (h1_nr - h2_nr) * (inv_i * 1j)
            del h1_nr, h2_nr
        del h1_os

        a_tf[z0:z1] = ab
        p_tf[z0:z1] = ph
        g00.add_(torch.sum(ab.real * ab.real + ab.imag * ab.imag, dim=0))
        g11.add_(torch.sum(ph.real * ph.real + ph.imag * ph.imag, dim=0))
        g01.add_(torch.sum(ab * torch.conj(ph), dim=0))
        del ab, ph

    tr = g00 + g11
    diff = g00 - g11
    c_abs2 = g01.real * g01.real + g01.imag * g01.imag
    disc = torch.sqrt(torch.clamp(diff * diff + 4.0 * c_abs2, min=0.0))
    s2_max = float(torch.max(0.5 * torch.clamp(tr - disc, min=0.0)).item())

    return a_tf, p_tf, g00, g11, g01, a_nyq_neg, p_nyq_neg, s2_max


def gram_to_phase_filter(
    ws: OpticalWorkspace,
    a_tf: Tensor,
    p_tf: Tensor,
    g00: Tensor,
    g11: Tensor,
    g01: Tensor,
    a_nyq_neg: Tensor | None,
    p_nyq_neg: Tensor | None,
    regularization_strength: float,
    taper_spec: Tensor | None = None,
) -> Tensor:
    """Form exact 2x2 Hermitian Gram Tikhonov phase inverse filter from WOTF & Gram tensors.

    When ``ws.half_plane`` is True, applies exact Hermitian folding on the Nyquist
    row (``ky = Y // 2``) and Nyquist column (``kx = X // 2``) so ``irfft2`` matches
    full complex ``real(ifft2(...))`` to float32 machine precision (<= 1e-6 rel. L2).
    """
    dev = ws.device
    y, _ = ws.yx_shape
    reg = float(regularization_strength)
    g00_reg = g00 + reg
    g11_reg = g11 + reg
    det = g00_reg * g11_reg - (g01.real * g01.real + g01.imag * g01.imag)
    inv_det = 1.0 / torch.clamp(det, min=1e-30)

    w_p = (g00_reg * inv_det).to(torch.complex64)
    w_a = -g01 * inv_det
    if taper_spec is not None:
        w_p = w_p * taper_spec
        w_a = w_a * taper_spec

    f_phase = torch.conj(p_tf) * w_p[None, :, :] + torch.conj(a_tf) * w_a[None, :, :]

    if ws.half_plane:
        if a_nyq_neg is not None and p_nyq_neg is not None:
            gn00 = torch.sum(a_nyq_neg.real * a_nyq_neg.real + a_nyq_neg.imag * a_nyq_neg.imag, dim=0) + reg
            gn11 = torch.sum(p_nyq_neg.real * p_nyq_neg.real + p_nyq_neg.imag * p_nyq_neg.imag, dim=0) + reg
            gn01 = torch.sum(a_nyq_neg * torch.conj(p_nyq_neg), dim=0)
            inv_dn = 1.0 / torch.clamp(
                gn00 * gn11 - (gn01.real * gn01.real + gn01.imag * gn01.imag), min=1e-30
            )
            wp_n = (gn00 * inv_dn).to(torch.complex64)
            wa_n = -gn01 * inv_dn
            if taper_spec is not None:
                # Taper is even in kx, so taper[y//2, -kx] == taper[y//2, +kx].
                wp_n = wp_n * taper_spec[y // 2]
                wa_n = wa_n * taper_spec[y // 2]
            f_row_neg = torch.conj(p_nyq_neg) * wp_n[None, :] + torch.conj(a_nyq_neg) * wa_n[None, :]
            f_phase[:, y // 2, :] = 0.5 * (f_phase[:, y // 2, :] + torch.conj(f_row_neg))

        neg_ky = (-torch.arange(y, device=dev)) % y
        col = f_phase[:, :, -1]
        f_phase[:, :, -1] = 0.5 * (col + torch.conj(col[:, neg_ky]))
        f_phase[:, 0, 0] = f_phase[:, 0, 0].real.to(torch.complex64)
        f_phase[:, y // 2, 0] = f_phase[:, y // 2, 0].real.to(torch.complex64)

    return f_phase


def gram_inverse_filters(
    absorption_tf: Tensor,
    phase_tf: Tensor,
    regularization_strength: float | Tensor,
    *,
    phase_only: bool = False,
    apodization_rolloff: float = 0.0,
    taper_weights: Tensor | None = None,
) -> Tensor:
    """Closed-form differentiable 2x2 Hermitian Gram Tikhonov inverse filter.

    Mathematically identical to the full SVD Tikhonov inverse
    ``sum_j conj(U[:, j]) * (S[j] / (S[j]^2 + reg)) * conj(Vh[j, :])``
    without calling ``torch.linalg.svd``, and fully differentiable on all
    devices (CPU, CUDA, MPS) with no singular-vector phase ambiguity.

    Parameters
    ----------
    absorption_tf, phase_tf : Tensor
        Transfer functions of shape ``(Z, Y, X)`` or ``(B, Z, Y, X)``.
    regularization_strength : float or Tensor
        Scalar Tikhonov regularization parameter.
    phase_only : bool, optional
        If True, return only the phase filter ``(..., Z, Y, X)``.
        Otherwise return ``(..., Z, 2, Y, X)`` matching ``apply_filter_bank``.
    apodization_rolloff : float, optional
        Raised-cosine roll-off fraction at the Nyquist edge (0 = off).
    taper_weights : Tensor, optional
        Optional ``(Y, X)`` multiplicative apodization window (e.g. from
        :func:`waveorder.sampling.rim_taper_weights`).

    Returns
    -------
    Tensor
        Phase-only filter ``(..., Z, Y, X)`` or 2-channel filter bank
        ``(..., Z, 2, Y, X)``.
    """
    a_conj = torch.conj(absorption_tf)
    p_conj = torch.conj(phase_tf)
    g00 = torch.sum(absorption_tf.real * absorption_tf.real + absorption_tf.imag * absorption_tf.imag, dim=-3)
    g11 = torch.sum(phase_tf.real * phase_tf.real + phase_tf.imag * phase_tf.imag, dim=-3)
    g01 = torch.sum(absorption_tf * p_conj, dim=-3)

    g00_reg = g00 + regularization_strength
    g11_reg = g11 + regularization_strength
    det = g00_reg * g11_reg - (g01.real * g01.real + g01.imag * g01.imag)
    inv_det = 1.0 / torch.clamp(det, min=1e-30)

    if apodization_rolloff > 0:
        inv_det = sampling.apply_transverse_apodization(inv_det, apodization_rolloff)
    if taper_weights is not None:
        inv_det = inv_det * taper_weights.to(device=inv_det.device, dtype=inv_det.dtype)

    w_pp = (g00_reg * inv_det).unsqueeze(-3)
    w_pa = (-g01 * inv_det).unsqueeze(-3)
    f_phase = p_conj * w_pp + a_conj * w_pa
    if phase_only:
        return f_phase

    w_aa = (g11_reg * inv_det).unsqueeze(-3)
    w_ap = (-torch.conj(g01) * inv_det).unsqueeze(-3)
    f_abs = a_conj * w_aa + p_conj * w_ap
    return torch.stack((f_abs, f_phase), dim=-3)


def apply_phase_filter_streaming(
    zyx_data: np.ndarray | Tensor,
    f_phase: Tensor,
    half_plane: bool,
    *,
    z_chunk: int | None = None,
    bg_filter: bool = False,
) -> Tensor:
    """Streamed Z-chunked phase reconstruction using ``rfft2`` (half-plane) or ``fft2``.

    Accepts either a NumPy array (including native ``uint16``, transferred chunk-by-chunk
    to halve PCIe traffic) or a PyTorch tensor, without mutating the caller's input.
    """
    dev = f_phase.device
    nz, y, x = zyx_data.shape
    sw = f_phase.shape[-1]
    if z_chunk is None:
        z_chunk = _auto_recon_z_chunk((y, x), nz)
    is_numpy = not isinstance(zyx_data, Tensor)
    zyx_src = np.ascontiguousarray(zyx_data) if is_numpy else zyx_data
    out_spec = torch.zeros((y, sw), dtype=torch.complex64, device=dev)

    # Z-chunked linear accumulation bounds peak VRAM and is mathematically exact: all cross-slice
    # optical coupling (jointly decoupling absorption vs. phase across all Z slices) is already
    # encoded in f_phase via the 2x2 Gram matrix inverse, so applying f_phase to Y has no
    # cross-slice data terms Y(z1)*Y(z2), only the linear sum_z f_phase[z] * Y[z].
    for z0 in range(0, nz, z_chunk):
        z1 = min(z0 + z_chunk, nz)
        if is_numpy:
            if zyx_src.dtype == np.uint16:
                sub = torch.from_numpy(zyx_src[z0:z1]).to(device=dev, dtype=torch.float32)
            else:
                sub = torch.as_tensor(zyx_src[z0:z1], dtype=torch.float32, device=dev)
                if sub.data_ptr() == zyx_src[z0:z1].ctypes.data:
                    sub = sub.clone()
        else:
            sub = zyx_src[z0:z1].to(device=dev, dtype=torch.float32)
            if sub.data_ptr() == zyx_src.data_ptr():
                sub = sub.clone()

        if bg_filter:
            sub = util.inten_normalization(sub, bg_filter=True)
        else:
            means = torch.clamp(sub.mean(dim=(-2, -1), keepdim=True), min=1e-12)
            sub.div_(means).sub_(1.0)

        y_hat = torch.fft.rfft2(sub) if half_plane else torch.fft.fft2(sub)
        del sub
        out_spec.add_(torch.sum(f_phase[z0:z1] * y_hat, dim=0))
        del y_hat

    if half_plane:
        phase_yx = torch.fft.irfft2(out_spec, s=(y, x))
    else:
        phase_yx = torch.fft.ifft2(out_spec).real
    return phase_yx.to(torch.float32)


def reconstruct_compact_dynamic_z(
    zyx_data: np.ndarray | Tensor,
    ws_compact: OpticalWorkspace,
    z_pixel_size: float,
    z_focus_offset: float,
    invert_phase_contrast: bool,
    regularization_strength: float,
    taper_full_spec: Tensor | None = None,
    *,
    bg_filter: bool = False,
) -> Tensor:
    """Reconstruct large full-frame ``(Z, Y, X)`` at arbitrary continuous ``z_focus_offset``.

    Builds the exact continuous-offset WOTF + 2x2 Tikhonov filter on ``ws_compact``
    (e.g. ``768x768``, ~4 ms on GPU), windows its compact spatial PSF with a flat-top
    Tukey roll-off, and zero-pads chunk-by-chunk into ``(Y, X)`` during streamed ``Z``
    contraction so peak VRAM remains bounded even at 4K+ resolution (~0.04% rel. L2
    accuracy vs. a full-frame exact WOTF).
    """
    dev = ws_compact.device
    nz, y, x = zyx_data.shape
    even_full = (y % 2 == 0) and (x % 2 == 0)
    # Real-valued brightfield frames have conjugate-symmetric 2D FFTs, so rfft2 stores only the
    # non-negative horizontal frequencies (sw = x // 2 + 1, e.g. 4168 -> 2085), halving VRAM/compute.
    sw = (x // 2 + 1) if even_full else x
    mc_y, mc_x = ws_compact.yx_shape

    a_c, p_c, g00_c, g11_c, g01_c, an_c, pn_c, _ = calculate_wotf_and_gram(
        ws_compact, nz, z_pixel_size, z_focus_offset, invert_phase_contrast, batch_z=nz
    )
    f_comp = gram_to_phase_filter(
        ws_compact, a_c, p_c, g00_c, g11_c, g01_c, an_c, pn_c, regularization_strength, taper_spec=None
    )
    del a_c, p_c, g00_c, g11_c, g01_c, an_c, pn_c

    psf_comp = torch.fft.irfft2(f_comp, s=(mc_y, mc_x)) if ws_compact.half_plane else torch.fft.ifft2(f_comp).real
    del f_comp
    psf_shift = torch.fft.fftshift(psf_comp, dim=(-2, -1))
    del psf_comp

    ty = torch.clamp((1.0 - torch.abs(torch.linspace(-1.0, 1.0, mc_y, device=dev))) / 0.25, 0.0, 1.0)
    tx = torch.clamp((1.0 - torch.abs(torch.linspace(-1.0, 1.0, mc_x, device=dev))) / 0.25, 0.0, 1.0)
    win = (0.5 - 0.5 * torch.cos(math.pi * ty))[:, None] * (0.5 - 0.5 * torch.cos(math.pi * tx))[None, :]
    psf_shift.mul_(win[None, :, :])

    y0 = (y - mc_y) // 2
    x0 = (x - mc_x) // 2
    z_chunk = _auto_recon_z_chunk((y, x), nz)
    is_numpy = not isinstance(zyx_data, Tensor)
    zyx_src = np.ascontiguousarray(zyx_data) if is_numpy else zyx_data
    out_spec = torch.zeros((y, sw), dtype=torch.complex64, device=dev)

    # Z-chunked linear accumulation bounds peak VRAM and is mathematically exact: all cross-slice
    # optical coupling (jointly decoupling absorption vs. phase across all Z slices) is already
    # encoded in f_phase via the 2x2 Gram matrix inverse, so applying f_phase to Y has no
    # cross-slice data terms Y(z1)*Y(z2), only the linear sum_z f_phase[z] * Y[z].
    for z0 in range(0, nz, z_chunk):
        z1 = min(z0 + z_chunk, nz)
        bz = z1 - z0
        if is_numpy:
            if zyx_src.dtype == np.uint16:
                sub = torch.from_numpy(zyx_src[z0:z1]).to(device=dev, dtype=torch.float32)
            else:
                sub = torch.as_tensor(zyx_src[z0:z1], dtype=torch.float32, device=dev)
                if sub.data_ptr() == zyx_src[z0:z1].ctypes.data:
                    sub = sub.clone()
        else:
            sub = zyx_src[z0:z1].to(device=dev, dtype=torch.float32)
            if sub.data_ptr() == zyx_src.data_ptr():
                sub = sub.clone()

        if bg_filter:
            sub = util.inten_normalization(sub, bg_filter=True)
        else:
            means = torch.clamp(sub.mean(dim=(-2, -1), keepdim=True), min=1e-12)
            sub.div_(means).sub_(1.0)

        y_hat = torch.fft.rfft2(sub) if even_full else torch.fft.fft2(sub)
        del sub

        psf_pad = torch.zeros((bz, y, x), dtype=torch.float32, device=dev)
        psf_pad[:, y0 : y0 + mc_y, x0 : x0 + mc_x] = psf_shift[z0:z1]
        psf_unshifted = torch.fft.ifftshift(psf_pad, dim=(-2, -1))
        del psf_pad
        f_sub = torch.fft.rfft2(psf_unshifted) if even_full else torch.fft.fft2(psf_unshifted)
        del psf_unshifted
        out_spec.add_(torch.sum(f_sub * y_hat, dim=0))
        del f_sub, y_hat

    del psf_shift
    if taper_full_spec is not None:
        out_spec.mul_(taper_full_spec)
    if even_full:
        phase_yx = torch.fft.irfft2(out_spec, s=(y, x))
    else:
        phase_yx = torch.fft.ifft2(out_spec).real
    return phase_yx.to(torch.float32)


class FocusOffsetBank:
    """Precomputed GPU filter bank for per-FOV monolayer ``z_focus_offset`` estimation.

    Folds an axial-Nyquist-safe bandpass (``[f_fund, min(0.78*f_bound, 1.15*0.5/(dz_um*NA_det))]``)
    into a single precomputed ``256x256`` phase filter bank so discrete Z-sampling does
    not produce integer/half-integer sawtooth beating, masks compact extreme mitotic
    spheres / floating debris via an adaptive per-tile quantile threshold
    (``clamp(3.5 * p98(|phi|), 1.8, 5.5)`` rad) dilated by the physical defocus-cone
    radius, and maximizes scale-invariant normalized Tenengrad ``mean(|grad phi|^2) / var(phi)``
    across up to 6 central tiles (median-aggregated) with 3-point parabolic refinement.
    """

    def __init__(
        self,
        crop_px: int,
        nz: int,
        yx_pixel_size: float | YXPixelSize,
        z_pixel_size: float,
        wavelength_illumination: float,
        index_of_refraction_media: float,
        numerical_aperture_illumination: float,
        numerical_aperture_detection: float,
        *,
        z_focus_offset: float = 0.0,
        z_focus_search_slices: float = 3.0,
        invert_phase_contrast: bool = False,
        regularization_strength: float = 2e-3,
        tilt_angle_zenith: float = 0.0,
        tilt_angle_azimuth: float = 0.0,
        zernike_coefficients: list | None = None,
        max_tiles: int = 6,
        device: str | torch.device | None = None,
    ):
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.crop_px = int(crop_px)
        self.nz = int(nz)
        self.max_tiles = int(max_tiles)
        px = YXPixelSize.from_value(yx_pixel_size)

        ws = OpticalWorkspace(
            (self.crop_px, self.crop_px),
            px,
            wavelength_illumination,
            index_of_refraction_media,
            numerical_aperture_illumination,
            numerical_aperture_detection,
            tilt_angle_zenith=tilt_angle_zenith,
            tilt_angle_azimuth=tilt_angle_azimuth,
            device=self.device,
            zernike_coefficients=zernike_coefficients,
        )
        self.half_plane = ws.half_plane
        center_off = float(z_focus_offset)
        _, _, _, _, _, _, _, s2_max = calculate_wotf_and_gram(
            ws, nz, z_pixel_size, center_off, invert_phase_contrast, batch_z=nz
        )
        focus_reg = (
            float(np.clip(0.02 * s2_max, 5e-4, 0.03))
            if s2_max > 0
            else max(float(regularization_strength), 1e-3)
        )

        max_px = max(float(px.y), float(px.x))
        min_px = min(float(px.y), float(px.x))
        dz_um = float(z_pixel_size) / max(float(index_of_refraction_media), 1.0)
        na_det = float(numerical_aperture_detection)
        na_ill = float(numerical_aperture_illumination)
        wl_um = float(wavelength_illumination)

        f_nyq = 0.5 / max_px
        f_wotf = (na_det + na_ill) / wl_um
        f_bound = min(f_wotf, f_nyq)
        # Transverse spatial frequency above which WOTF axial bandwidth exceeds Z-stack Nyquist:
        f_axial_safe = 0.5 / max(dz_um * na_det, 1e-6)
        f_hi = min(0.78 * f_bound, 1.15 * f_axial_safe)
        f_fund = 1.5 / (self.crop_px * max_px)

        fy = torch.fft.fftfreq(self.crop_px, float(px.y), device=self.device)[:, None]
        # For real-valued even crops, rfft2 exploits conjugate symmetry Y(-fx, -fy) = Y*(fx, fy) and
        # stores only the non-negative horizontal frequencies: W_spec = crop_px // 2 + 1 (e.g. 256 -> 129).
        fx = (
            torch.fft.rfftfreq(self.crop_px, float(px.x), device=self.device)[None, :]
            if self.half_plane
            else torch.fft.fftfreq(self.crop_px, float(px.x), device=self.device)[None, :]
        )
        fr = torch.hypot(fy, fx)

        # Radial bandpass filter: smooth raised-cosine high-pass (hp) multiplied by low-pass (lp).
        # Composed (pre-multiplied) into each WOTF inverse filter below so runtime needs only one contraction.
        hp = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp((fr - 0.5 * f_fund) / max(f_fund, 1e-6), 0.0, 1.0)))
        lp = 0.5 * (1.0 + torch.cos(math.pi * torch.clamp((fr - 0.72 * f_hi) / max(0.40 * f_hi, 1e-6), 0.0, 1.0)))
        bp_spec = (hp * lp).to(torch.float32)
        bp_spec[0, 0] = 0.0

        # Keep bilateral Z support around candidate focal planes so absorption & phase stay decoupled
        max_safe_span = max(0.5, 0.5 * float(nz - 1) - 1.0)
        span = float(np.clip(z_focus_search_slices, 0.25, max_safe_span))
        step = 0.25
        half_steps = max(1, int(round(span / step)))
        n_steps = 2 * half_steps + 1
        self.offsets = np.linspace(center_off - span, center_off + span, n_steps, dtype=np.float32)

        # Build the filter bank tensor: a stack of K precomputed 3D Fourier filters (one per candidate
        # focal-plane offset self.offsets[k]), each pre-multiplied by bp_spec(fr).
        bank = []
        for off in self.offsets:
            a_c, p_c, g00_c, g11_c, g01_c, an_c, pn_c, _ = calculate_wotf_and_gram(
                ws, nz, z_pixel_size, float(off), invert_phase_contrast, batch_z=nz
            )
            bank.append(
                gram_to_phase_filter(
                    ws, a_c, p_c, g00_c, g11_c, g01_c, an_c, pn_c, focus_reg, taper_spec=bp_spec
                )
            )
        self.bank = torch.stack(bank, dim=0)  # (K, Z, H, W_spec), where W_spec = H // 2 + 1 for rfft2

        border = min(14, max(3, self.crop_px // 16))
        interior = np.zeros((self.crop_px - 1, self.crop_px - 1), dtype=np.float32)
        interior[border : self.crop_px - 1 - border, border : self.crop_px - 1 - border] = 1.0
        self.interior_mask = torch.as_tensor(interior, dtype=torch.float32, device=self.device)

        # Physical defocus-cone radius in pixels so Fresnel halos around extreme mitotic spheres are masked out.
        sin_a = min(0.95, na_det / max(float(index_of_refraction_media), 1.0))
        tan_a = sin_a / math.sqrt(max(1.0 - sin_a * sin_a, 0.05))
        cone_um = (span + 0.5) * float(z_pixel_size) * tan_a
        self.cone_px = int(min(36, max(12, round(cone_um / max(min_px, 1e-3)))))

    @torch.no_grad()
    def estimate_offset_with_diagnostics(self, zyx: np.ndarray | Tensor) -> dict[str, float | bool | int]:
        """Estimate continuous monolayer focus offset and return focus-lock QC diagnostics."""
        arr = zyx.detach().cpu().numpy() if isinstance(zyx, Tensor) else np.asarray(zyx)
        rois = select_focus_rois(arr, crop_px=self.crop_px, max_tiles=self.max_tiles)
        crops = np.stack(
            [arr[:, y0 : y0 + self.crop_px, x0 : x0 + self.crop_px] for y0, x0 in rois],
            axis=0,
        )  # (M, Z, H, W)
        if crops.dtype == np.uint16:
            t_crops = torch.from_numpy(np.ascontiguousarray(crops)).to(device=self.device, dtype=torch.float32)
        else:
            t_crops = torch.as_tensor(np.ascontiguousarray(crops), dtype=torch.float32, device=self.device).clone()
        means = torch.clamp(t_crops.mean(dim=(-2, -1), keepdim=True), min=1e-12)
        t_crops.div_(means).sub_(1.0)
        c_spec = torch.fft.rfft2(t_crops) if self.half_plane else torch.fft.fft2(t_crops)
        # Contract over Z for all M crops and all K candidate focus offsets in parallel:
        # bank[k, z, r, c] * c_spec[m, z, r, c] -> recons_spec[m, k, r, c]
        recons_spec = torch.einsum("kzrc,mzrc->mkrc", self.bank, c_spec)
        if self.half_plane:
            recons = torch.fft.irfft2(recons_spec, s=(self.crop_px, self.crop_px))
        else:
            recons = torch.fft.ifft2(recons_spec).real  # (M, K, H, W)

        # Adaptive mitotic-sphere / floating-debris mask: preserves normal 1.2-2.5 rad nuclei
        # while rejecting compact elevated >3.5-4.5 rad spheres and their Fresnel cones.
        k_mid = len(self.offsets) // 2
        ref_mid = recons[:, k_mid]
        q98 = torch.quantile(ref_mid.abs().flatten(-2), 0.98, dim=-1)[:, None, None]
        thresh = torch.clamp(3.5 * q98, min=1.8, max=5.5)
        max_dev = recons.abs().amax(dim=1)  # (M, H, W)
        outlier = (max_dev > thresh).to(torch.float32)
        cp = self.cone_px
        dil = F.max_pool2d(outlier[:, None], kernel_size=2 * cp + 1, stride=1, padding=cp)[:, 0]
        clean = (dil < 0.5).to(torch.float32)[:, :-1, :-1] * self.interior_mask[None]
        valid_frac = clean.mean(dim=(-2, -1), keepdim=True)
        fallback = self.interior_mask[None].expand_as(clean)
        w_mask = torch.where(valid_frac >= 0.25, clean, fallback)[:, None]  # (M, 1, H-1, W-1)

        gx = recons[:, :, :-1, 1:] - recons[:, :, :-1, :-1]
        gy = recons[:, :, 1:, :-1] - recons[:, :, :-1, :-1]
        w_sum = torch.clamp(w_mask.sum(dim=(-2, -1)), min=16.0)  # (M, 1)
        g_energy = ((gx * gx + gy * gy) * w_mask).sum(dim=(-2, -1)) / w_sum  # (M, K) rad^2
        sub_p = recons[:, :, :-1, :-1]
        p_mean = (sub_p * w_mask).sum(dim=(-2, -1), keepdim=True) / w_sum[:, :, None, None]
        p_var = torch.clamp((((sub_p - p_mean) ** 2) * w_mask).sum(dim=(-2, -1)) / w_sum, min=1e-12)  # rad^2
        tile_scores = g_energy / p_var  # Scale-invariant dimensionless sharpness
        g_norm = tile_scores / torch.clamp(tile_scores.mean(dim=-1, keepdim=True), min=1e-20)
        if g_norm.shape[0] >= 3:
            scores = g_norm.median(dim=0).values.cpu().numpy()
            raw_curve = tile_scores.median(dim=0).values.cpu().numpy()
        else:
            scores = g_norm.mean(dim=0).cpu().numpy()
            raw_curve = tile_scores.mean(dim=0).cpu().numpy()

        pre_obj = float(scores[k_mid])
        min_obj = max(float(np.min(scores)), 1e-12)
        max_obj = float(np.max(scores))
        prominence = max_obj / min_obj
        center_off = float(self.offsets[k_mid])
        span = float(abs(self.offsets[-1] - center_off))
        # Guard completely cell-free FOVs (pure shot noise -> flat objective curve across Z)
        if max_obj < 1.10 * min_obj:
            return {
                "z_focus_offset": center_off,
                "pre_objective": pre_obj,
                "post_objective": pre_obj,
                "focus_prominence": float(prominence),
                "focus_raw_sharpness": float(raw_curve[k_mid]),
                "focus_at_limit": False,
                "n_focus_rois": int(len(rois)),
                "empty_fov_guard": True,
            }
        k_best = int(np.argmax(scores))
        best_off = float(self.offsets[k_best])
        post_obj = float(scores[k_best])
        raw_sharpness = float(raw_curve[k_best])
        if 0 < k_best < len(scores) - 1:
            s_m, s_0, s_p = float(scores[k_best - 1]), float(scores[k_best]), float(scores[k_best + 1])
            denom = s_m - 2.0 * s_0 + s_p
            if denom < -1e-12:
                delta = float(np.clip(0.5 * (s_m - s_p) / denom, -0.5, 0.5))
                step = float(self.offsets[1] - self.offsets[0])
                best_off += delta * step
                post_obj = max(post_obj, float(s_0 + 0.5 * (s_p - s_m) * delta + 0.5 * denom * delta * delta))
        prominence = float(post_obj / min_obj)
        at_limit = bool(abs(best_off - center_off) >= max(span - 1e-3, 1e-6))
        return {
            "z_focus_offset": best_off,
            "pre_objective": pre_obj,
            "post_objective": post_obj,
            "focus_prominence": prominence,
            "focus_raw_sharpness": raw_sharpness,
            "focus_at_limit": at_limit,
            "n_focus_rois": int(len(rois)),
            "empty_fov_guard": False,
        }

    @torch.no_grad()
    def estimate_offset_with_stats(self, zyx: np.ndarray | Tensor) -> tuple[float, float, float]:
        """Return ``(best_offset_slices, pre_objective, post_objective)``."""
        diag = self.estimate_offset_with_diagnostics(zyx)
        return float(diag["z_focus_offset"]), float(diag["pre_objective"]), float(diag["post_objective"])

    def estimate_offset(self, zyx: np.ndarray | Tensor) -> float:
        return self.estimate_offset_with_stats(zyx)[0]


def compute_phase2d_qc_metrics(
    phase_yx: np.ndarray | Tensor,
    *,
    yx_pixel_size: float | YXPixelSize,
    wavelength_illumination: float,
    numerical_aperture_detection: float,
    numerical_aperture_illumination: float | None = None,
    dz_um: float | None = None,
    focus_info: Mapping | None = None,
    bf_rms: float | None = None,
) -> dict[str, float | bool | int | None]:
    """Compute complementary 2D phase reconstruction quality-control metrics.

    Combines four orthogonal QC signals so none of a single metric's blind spots
    can hide a bad reconstruction:

    1. **Focus sharpness & Z-lock prominence** (``bandlimited_tenengrad``,
       ``focus_prominence``, ``focus_at_limit``): detects defocus, empty FOVs,
       and autofocus/stage run-out.
    2. **Quantitative phase amplitude & polarity** (``phase_p98_p02_rad``,
       ``phase_std_rad``, ``phase_skewness``): detects missing cells, washed-out
       contrast, and inverted phase contrast (``phase_skewness < 0``).
    3. **High-frequency rim-to-midband noise ratio** (``rim_to_midband_ratio``):
       catches WOTF-rim grid artifacts and under-regularized sensor shot noise
       above the focus passband.
    4. **Forward-model residual** (``bf_rms``, optional): catches optical/hardware
       mismatch (dead LEDs, saturated frames, wrong NA).
    """
    px = YXPixelSize.from_value(yx_pixel_size)
    max_px = max(float(px.y), float(px.x))
    na_det = float(numerical_aperture_detection)
    na_ill = float(numerical_aperture_illumination) if numerical_aperture_illumination is not None else na_det
    wl_um = float(wavelength_illumination)

    with torch.no_grad():
        t_img = (
            phase_yx.detach().to(torch.float32)
            if isinstance(phase_yx, Tensor)
            else torch.as_tensor(np.asarray(phase_yx), dtype=torch.float32)
        )
        ny, nx = t_img.shape[-2], t_img.shape[-1]
        # Sample evenly strided pixels for global amplitude/skewness quantiles when >16M elements
        flat = t_img.reshape(-1)
        if flat.numel() > (1 << 22):
            stride = flat.numel() // (1 << 22) + 1
            flat_sub = flat[::stride]
        else:
            flat_sub = flat
        q02, q98 = torch.quantile(flat_sub, torch.tensor([0.02, 0.98], device=t_img.device))
        p98_p02 = float((q98 - q02).item())
        mean_val = flat_sub.mean()
        centered_all = flat_sub - mean_val
        std_val = float(torch.sqrt(torch.clamp((centered_all * centered_all).mean(), min=1e-24)).item())
        skew_val = float(((centered_all**3).mean() / max(std_val**3, 1e-24)).item())

        # Extract native-resolution patches (up to 4 quadrant centers of 512x512) so Nyquist
        # frequencies are preserved without full-4K FFT overhead.
        patch_sz = min(512, ny, nx)
        if patch_sz > 32 and patch_sz % 2 == 1:
            patch_sz -= 1
        if ny > patch_sz * 2 and nx > patch_sz * 2:
            ys = [ny // 4 - patch_sz // 2, (3 * ny) // 4 - patch_sz // 2]
            xs = [nx // 4 - patch_sz // 2, (3 * nx) // 4 - patch_sz // 2]
            patches = torch.stack([t_img[y0 : y0 + patch_sz, x0 : x0 + patch_sz] for y0 in ys for x0 in xs], dim=0)
        else:
            y0 = (ny - patch_sz) // 2
            x0 = (nx - patch_sz) // 2
            patches = t_img[y0 : y0 + patch_sz, x0 : x0 + patch_sz].unsqueeze(0)

        f_nyq = 0.5 / max_px
        f_wotf = (na_det + na_ill) / wl_um
        f_bound = min(f_wotf, f_nyq)
        f_axial_safe = 0.5 / max(float(dz_um) * na_det, 1e-6) if (dz_um is not None and dz_um > 0) else f_bound
        f_hi = min(0.75 * f_bound, 1.15 * f_axial_safe)
        f_fund = 1.5 / (patch_sz * max_px)

        fy = torch.fft.fftfreq(patch_sz, float(px.y), device=t_img.device)[:, None]
        fx = torch.fft.rfftfreq(patch_sz, float(px.x), device=t_img.device)[None, :]
        fr = torch.hypot(fy, fx)

        hp = 0.5 * (1.0 - torch.cos(math.pi * torch.clamp((fr - 0.5 * f_fund) / max(f_fund, 1e-6), 0.0, 1.0)))
        lp = 0.5 * (1.0 + torch.cos(math.pi * torch.clamp((fr - 0.68 * f_hi) / max(0.36 * f_hi, 1e-6), 0.0, 1.0)))
        hp_spec = hp.to(torch.float32)
        hp_spec[0, 0] = 0.0
        bp_spec = (hp * lp).to(torch.float32)
        bp_spec[0, 0] = 0.0

        p_mean_patch = patches.mean(dim=(-2, -1), keepdim=True)
        patches_z = patches - p_mean_patch
        spec = torch.fft.rfft2(patches_z)
        phi_bp = torch.fft.irfft2(spec * bp_spec[None], s=(patch_sz, patch_sz))
        phi_hp = torch.fft.irfft2(spec * hp_spec[None], s=(patch_sz, patch_sz))

        bdr = min(14, max(2, patch_sz // 16))
        phi_bp_c = phi_bp[:, bdr : patch_sz - bdr, bdr : patch_sz - bdr]
        phi_hp_c = phi_hp[:, bdr : patch_sz - bdr, bdr : patch_sz - bdr]
        gx = phi_bp_c[:, :-1, 1:] - phi_bp_c[:, :-1, :-1]
        gy = phi_bp_c[:, 1:, :-1] - phi_bp_c[:, :-1, :-1]
        g_e = (gx * gx + gy * gy).mean(dim=(-2, -1))
        v_hp = torch.clamp(phi_hp_c[:, :-1, :-1].var(dim=(-2, -1), unbiased=False), min=1e-12)
        bl_tenengrad = float((g_e / v_hp).median().item())

        # Hann-windowed rim-to-midband spectral power density ratio
        wy = torch.hann_window(patch_sz, periodic=False, device=t_img.device)[:, None]
        wx = torch.hann_window(patch_sz, periodic=False, device=t_img.device)[None, :]
        win_spec = torch.fft.rfft2(patches_z * (wy * wx)[None])
        pwr = (win_spec.real * win_spec.real + win_spec.imag * win_spec.imag).mean(dim=0)
        mid_mask = (fr >= 0.12 * f_bound) & (fr <= 0.65 * f_bound)
        # Include all outer-rim and 2D corner frequencies (up to sqrt(2) * f_nyq) so both
        # WOTF-rim rings (~2.1 px) and +-45 deg diagonal Nyquist grids (~1.41 px) are caught.
        rim_mask = fr >= 0.80 * f_bound
        mid_pwr = float(pwr[mid_mask].mean().item()) if bool(mid_mask.any()) else 0.0
        rim_pwr = float(pwr[rim_mask].mean().item()) if bool(rim_mask.any()) else 0.0
        rim_ratio = float(rim_pwr / max(mid_pwr, 1e-20))

    info = dict(focus_info) if focus_info is not None else {}
    return {
        "phase_p98_p02_rad": p98_p02,
        "phase_std_rad": std_val,
        "phase_skewness": skew_val,
        "bandlimited_tenengrad": bl_tenengrad,
        "rim_to_midband_ratio": rim_ratio,
        "z_focus_offset": info.get("z_focus_offset"),
        "focus_prominence": info.get("focus_prominence"),
        "focus_raw_sharpness": info.get("focus_raw_sharpness"),
        "focus_at_limit": info.get("focus_at_limit"),
        "n_focus_rois": info.get("n_focus_rois"),
        "empty_fov_guard": info.get("empty_fov_guard"),
        "bf_rms": float(bf_rms) if bf_rms is not None else None,
    }


def compute_bf_rms_error(
    zyx_data: np.ndarray | Tensor,
    transfer_function: Mapping | object,
    regularization_strength: float,
) -> float:
    """Compute RMS residual between normalized brightfield stack and forward-modeled stack.

    Supports both fast Gram/WOTF dictionaries (containing ``a_tf``, ``p_tf``,
    ``g00``, ``g11``, ``g01``) and standard SVD ``xr.Dataset``/dict transfer
    functions (containing ``singular_system_S`` and ``singular_system_Vh``).
    """
    if transfer_function is None:
        return float("nan")
    if isinstance(transfer_function, Mapping) and "a_tf" in transfer_function and "p_tf" in transfer_function:
        a_tf = transfer_function["a_tf"]
        p_tf = transfer_function["p_tf"]
        half_plane = bool(transfer_function.get("half_plane", transfer_function.get("even_yx", False)))
        zyx = np.asarray(zyx_data.detach().cpu().numpy() if isinstance(zyx_data, Tensor) else zyx_data, dtype=np.float32)
        nz, y, x = zyx.shape
        expected_w = (x // 2 + 1) if half_plane else x
        if tuple(a_tf.shape) != (nz, y, expected_w):
            return float("nan")
        with torch.no_grad():
            dev = a_tf.device
            t_in = torch.as_tensor(np.ascontiguousarray(zyx), dtype=torch.float32, device=dev)
            means = torch.clamp(t_in.mean(dim=(-2, -1), keepdim=True), min=1e-12)
            y_norm = t_in / means - 1.0
            y_hat = torch.fft.rfft2(y_norm) if half_plane else torch.fft.fft2(y_norm)
            reg = float(regularization_strength)
            g00 = transfer_function["g00"] + reg
            g11 = transfer_function["g11"] + reg
            g01 = transfer_function["g01"]
            inv_det = 1.0 / torch.clamp(g00 * g11 - (g01.real * g01.real + g01.imag * g01.imag), min=1e-30)
            u0 = torch.sum(torch.conj(a_tf) * y_hat, dim=0)
            u1 = torch.sum(torch.conj(p_tf) * y_hat, dim=0)
            x0 = (g11 * u0 - torch.conj(g01) * u1) * inv_det
            x1 = (-g01 * u0 + g00 * u1) * inv_det
            y_pred = a_tf * x0[None] + p_tf * x1[None]
            diff2 = (y_hat.real - y_pred.real) ** 2 + (y_hat.imag - y_pred.imag) ** 2
            if half_plane:
                col_w = torch.full((expected_w,), 2.0, dtype=torch.float32, device=dev)
                col_w[0] = 1.0
                if x % 2 == 0:
                    col_w[-1] = 1.0
                total_sq = torch.sum(diff2 * col_w[None, None, :])
            else:
                total_sq = torch.sum(diff2)
            return float(torch.sqrt(total_sq / float(nz * y * x * y * x)).item())

    if "singular_system_S" not in transfer_function or "singular_system_Vh" not in transfer_function:
        return float("nan")
    s_raw = transfer_function["singular_system_S"]
    vh_raw = transfer_function["singular_system_Vh"]
    S = s_raw.detach().cpu().numpy() if isinstance(s_raw, Tensor) else np.asarray(s_raw.values)
    Vh = vh_raw.detach().cpu().numpy() if isinstance(vh_raw, Tensor) else np.asarray(vh_raw.values)
    zyx = np.asarray(zyx_data.detach().cpu().numpy() if isinstance(zyx_data, Tensor) else zyx_data, dtype=np.float32)
    if Vh.shape[1:] != zyx.shape:
        return float("nan")
    means = np.maximum(zyx.mean(axis=(-2, -1), keepdims=True), 1e-12)
    y_norm = zyx / means - 1.0
    y_hat = np.fft.fft2(y_norm)
    reg = float(regularization_strength)
    s_reg = S / (S * S + reg)
    proj = np.einsum("jfxy,fxy->jxy", np.conj(Vh), y_hat)
    y_pred_hat = np.einsum("jfxy,jxy,jxy->fxy", Vh, S * s_reg, proj)
    diff = y_hat - y_pred_hat
    return float(np.sqrt(np.mean(diff.real**2 + diff.imag**2) / (zyx.shape[-2] * zyx.shape[-1])))


class FastPhase2DReconstructor:
    """High-throughput, low-VRAM 2D quantitative phase reconstructor.

    Supports two operating modes on CPU or CUDA:

    - **Fixed-Z mode** (``auto_z_focus_offset=False``, default): Precomputes the
      folded half-plane ``rfft2`` phase inverse filter (with optional ``rim_taper``
      and ``apodization_rolloff`` folded in) once on ``device`` via 3-FFT conjugate
      WOTF construction and closed-form 2x2 Hermitian Gram inversion, then streams
      each FOV in bounded Z-chunks with zero SVD calls and zero host->GPU filter
      re-uploads.
    - **Auto-Z mode** (``auto_z_focus_offset=True``): Precomputes a compact
      :class:`FocusOffsetBank` and dynamic-Z workspace (~132-164 MB resident VRAM)
      to track per-FOV focal drift in ~12 ms and reconstruct large frames via
      streamed compact-PSF dynamic-Z convolution (~0.04% rel. L2 accuracy).
    """

    def __init__(
        self,
        zyx_shape: tuple[int, int, int],
        yx_pixel_size: float | YXPixelSize,
        z_pixel_size: float,
        wavelength_illumination: float,
        index_of_refraction_media: float,
        numerical_aperture_illumination: float,
        numerical_aperture_detection: float,
        *,
        z_focus_offset: float = 0.0,
        invert_phase_contrast: bool = False,
        regularization_strength: float = 1e-3,
        rim_taper: float = 0.0,
        apodization_rolloff: float = 0.0,
        tilt_angle_zenith: float = 0.0,
        tilt_angle_azimuth: float = 0.0,
        zernike_coefficients: list | None = None,
        auto_z_focus_offset: bool = False,
        z_focus_search_slices: float = 3.0,
        bg_filter: bool = False,
        device: str | torch.device | None = None,
        keep_gram_state: bool = False,
    ):
        from waveorder.device import resolve_device

        self.device = resolve_device(device)
        self.nz, y, x = int(zyx_shape[0]), int(zyx_shape[1]), int(zyx_shape[2])
        self.yx_shape = (y, x)
        self.yx_pixel_size = YXPixelSize.from_value(yx_pixel_size)
        self.z_pixel_size = float(z_pixel_size)
        self.wavelength_illumination = float(wavelength_illumination)
        self.index_of_refraction_media = float(index_of_refraction_media)
        self.na_ill = float(numerical_aperture_illumination)
        self.na_det = float(numerical_aperture_detection)
        self.z_focus_offset = float(z_focus_offset)
        self.invert_phase_contrast = bool(invert_phase_contrast)
        self.regularization_strength = float(regularization_strength)
        self.rim_taper = float(rim_taper or 0.0)
        self.apodization_rolloff = float(apodization_rolloff or 0.0)
        self.tilt_angle_zenith = float(tilt_angle_zenith)
        self.tilt_angle_azimuth = float(tilt_angle_azimuth)
        self.zernike_coefficients = zernike_coefficients
        self.auto_z_focus_offset = bool(auto_z_focus_offset)
        self.z_focus_search_slices = float(z_focus_search_slices)
        self.bg_filter = bool(bg_filter)

        even_full = (y % 2 == 0) and (x % 2 == 0)
        self.half_plane = even_full
        full_spec_w = (x // 2 + 1) if even_full else x
        self.taper_full = self._build_taper_spec(self.yx_shape, full_spec_w, even_full)

        self.phase_s2_max: float | None = None
        self.f_phase: Tensor | None = None
        self.gram_state: dict | None = None
        self.focus_bank: FocusOffsetBank | None = None
        self.ws_stage2: OpticalWorkspace | None = None
        self.use_compact = False

        with torch.no_grad():
            if self.auto_z_focus_offset:
                crop_px = min(256, y, x)
                if crop_px > 32 and crop_px % 2 == 1:
                    crop_px -= 1
                self.use_compact = max(self.yx_shape) > _COMPACT_DYNAMIC_Z_GRID
                stage2_shape = (_COMPACT_DYNAMIC_Z_GRID, _COMPACT_DYNAMIC_Z_GRID) if self.use_compact else self.yx_shape
                self.focus_bank = FocusOffsetBank(
                    crop_px=crop_px,
                    nz=self.nz,
                    yx_pixel_size=self.yx_pixel_size,
                    z_pixel_size=self.z_pixel_size,
                    wavelength_illumination=self.wavelength_illumination,
                    index_of_refraction_media=self.index_of_refraction_media,
                    numerical_aperture_illumination=self.na_ill,
                    numerical_aperture_detection=self.na_det,
                    z_focus_offset=self.z_focus_offset,
                    z_focus_search_slices=self.z_focus_search_slices,
                    invert_phase_contrast=self.invert_phase_contrast,
                    regularization_strength=self.regularization_strength,
                    tilt_angle_zenith=self.tilt_angle_zenith,
                    tilt_angle_azimuth=self.tilt_angle_azimuth,
                    zernike_coefficients=self.zernike_coefficients,
                    device=self.device,
                )
                self.ws_stage2 = OpticalWorkspace(
                    stage2_shape,
                    self.yx_pixel_size,
                    self.wavelength_illumination,
                    self.index_of_refraction_media,
                    self.na_ill,
                    self.na_det,
                    tilt_angle_zenith=self.tilt_angle_zenith,
                    tilt_angle_azimuth=self.tilt_angle_azimuth,
                    device=self.device,
                    zernike_coefficients=self.zernike_coefficients,
                )
            else:
                ws = OpticalWorkspace(
                    self.yx_shape,
                    self.yx_pixel_size,
                    self.wavelength_illumination,
                    self.index_of_refraction_media,
                    self.na_ill,
                    self.na_det,
                    tilt_angle_zenith=self.tilt_angle_zenith,
                    tilt_angle_azimuth=self.tilt_angle_azimuth,
                    device=self.device,
                    zernike_coefficients=self.zernike_coefficients,
                )
                a_tf, p_tf, g00, g11, g01, an, pn, s2_max = calculate_wotf_and_gram(
                    ws,
                    self.nz,
                    self.z_pixel_size,
                    self.z_focus_offset,
                    self.invert_phase_contrast,
                )
                self.phase_s2_max = s2_max
                self.f_phase = gram_to_phase_filter(
                    ws,
                    a_tf,
                    p_tf,
                    g00,
                    g11,
                    g01,
                    an,
                    pn,
                    self.regularization_strength,
                    taper_spec=self.taper_full,
                )
                if keep_gram_state:
                    self.gram_state = {
                        "a_tf": a_tf,
                        "p_tf": p_tf,
                        "g00": g00,
                        "g11": g11,
                        "g01": g01,
                        "half_plane": ws.half_plane,
                        "phase_s2_max": s2_max,
                    }

    def _build_taper_spec(self, yx_shape: tuple[int, int], spec_w: int, half_plane: bool) -> Tensor | None:
        taper = None
        if self.rim_taper > 0.0:
            wotf_cutoff = (self.na_det + self.na_ill) / self.wavelength_illumination
            taper = sampling.rim_taper_weights(
                yx_shape,
                self.yx_pixel_size,
                wotf_cutoff,
                self.rim_taper,
                rfft=half_plane,
                device=self.device,
            )
        if self.apodization_rolloff > 0.0:
            wy = sampling.raised_cosine_window(yx_shape[0], self.apodization_rolloff, device=self.device)
            wx = sampling.raised_cosine_window(yx_shape[1], self.apodization_rolloff, device=self.device)[:spec_w]
            apod = (wy[:, None] * wx[None, :]).to(torch.float32)
            taper = apod if taper is None else (taper * apod)
        return taper

    @torch.no_grad()
    def reconstruct(
        self,
        zyx_data: np.ndarray | Tensor,
        *,
        return_focus_info: bool = False,
    ) -> Tensor | tuple[Tensor, dict]:
        """Reconstruct 2D phase from a ``(Z, Y, X)`` brightfield stack.

        Returns a ``float32`` ``(Y, X)`` tensor on ``self.device`` (or
        ``(phase_yx, info_dict)`` when ``return_focus_info=True``).
        """
        if self.auto_z_focus_offset:
            assert self.focus_bank is not None and self.ws_stage2 is not None
            diag = self.focus_bank.estimate_offset_with_diagnostics(zyx_data)
            best_offset = float(diag["z_focus_offset"])
            if self.use_compact:
                phase_yx = reconstruct_compact_dynamic_z(
                    zyx_data,
                    self.ws_stage2,
                    self.z_pixel_size,
                    best_offset,
                    self.invert_phase_contrast,
                    self.regularization_strength,
                    taper_full_spec=self.taper_full,
                    bg_filter=self.bg_filter,
                )
            else:
                ws = self.ws_stage2
                a_c, p_c, g00_c, g11_c, g01_c, an_c, pn_c, _ = calculate_wotf_and_gram(
                    ws,
                    self.nz,
                    self.z_pixel_size,
                    best_offset,
                    self.invert_phase_contrast,
                    batch_z=self.nz,
                )
                f_dyn = gram_to_phase_filter(
                    ws,
                    a_c,
                    p_c,
                    g00_c,
                    g11_c,
                    g01_c,
                    an_c,
                    pn_c,
                    self.regularization_strength,
                    taper_spec=self.taper_full,
                )
                phase_yx = apply_phase_filter_streaming(
                    zyx_data, f_dyn, ws.half_plane, bg_filter=self.bg_filter
                )
            if return_focus_info:
                return phase_yx, {
                    **diag,
                    "focus_z_index": focus_z_index(self.nz, best_offset),
                }
            return phase_yx

        assert self.f_phase is not None
        phase_yx = apply_phase_filter_streaming(
            zyx_data, self.f_phase, self.half_plane, bg_filter=self.bg_filter
        )
        if return_focus_info:
            return phase_yx, {
                "z_focus_offset": self.z_focus_offset,
                "pre_objective": None,
                "post_objective": None,
                "focus_z_index": focus_z_index(self.nz, self.z_focus_offset),
            }
        return phase_yx


def generate_test_phantom(
    yx_shape: Tuple[int, int],
    yx_pixel_size: float,
    wavelength_illumination: float,
    index_of_refraction_media: float,
    index_of_refraction_sample: float,
    sphere_radius: float,
) -> Tuple[Tensor, Tensor]:
    yx_pixel_size = YXPixelSize.from_value(yx_pixel_size)
    sphere, _, _ = util.generate_sphere_target(
        (3,) + yx_shape,
        yx_pixel_size,
        z_pixel_size=1.0,
        radius=sphere_radius,
        blur_size=2 * min(yx_pixel_size.y, yx_pixel_size.x),
    )
    yx_phase = (
        sphere[1] * (index_of_refraction_sample - index_of_refraction_media) * 0.1 / wavelength_illumination
    )  # phase in radians

    yx_absorption = torch.clone(yx_phase)

    return yx_absorption, yx_phase


def calculate_transfer_function(
    yx_shape: Tuple[int, int],
    yx_pixel_size: float,
    z_position_list: Union[list, Tensor],
    wavelength_illumination: float,
    index_of_refraction_media: float,
    numerical_aperture_illumination: Union[float, Tensor],
    numerical_aperture_detection: Union[float, Tensor],
    invert_phase_contrast: bool = False,
    tilt_angle_zenith: Union[float, Tensor] = 0.0,
    tilt_angle_azimuth: Union[float, Tensor] = 0.0,
    pupil_steepness: float = 10000.0,
    zernike_coefficients: list | None = None,
) -> Tuple[Tensor, Tensor]:
    """Calculate the transfer function for 2D phase imaging.

    Parameters
    ----------
    yx_shape : tuple[int, int]
        Shape of YX dimensions
    yx_pixel_size : float
        Pixel size in YX plane
    z_position_list : list or Tensor
        Defocus distances in micrometers
    wavelength_illumination : float
        Wavelength of illumination light
    index_of_refraction_media : float
        Refractive index of the surrounding medium
    numerical_aperture_illumination : float or Tensor
        Illumination numerical aperture
    numerical_aperture_detection : float or Tensor
        Detection numerical aperture
    invert_phase_contrast : bool, optional
        Invert phase contrast, by default False
    tilt_angle_zenith : float or Tensor, optional
        Illumination tilt zenith angle in radians, by default 0.0
        Scalar for shared tilt; ``(B,)`` tensor for per-tile tilt
        (produces batched output).
    tilt_angle_azimuth : float or Tensor, optional
        Illumination tilt azimuth angle in radians, by default 0.0
        Scalar for shared tilt; ``(B,)`` tensor for per-tile tilt.
    pupil_steepness : float, optional
        Sigmoid steepness for smooth pupil cutoff, by default 10000.0

    Returns
    -------
    Tuple[Tensor, Tensor]
        ``(absorption_tf, phase_tf)`` with shape ``(Z, Y, X)`` or
        ``(B, Z, Y, X)`` when batched tilt angles are provided.
    """
    tilt_zenith_t = torch.as_tensor(tilt_angle_zenith, dtype=torch.float32)
    batched = tilt_zenith_t.ndim >= 1 and tilt_zenith_t.shape[0] > 1
    needs_grad = _requires_grad(
        z_position_list,
        numerical_aperture_illumination,
        numerical_aperture_detection,
        tilt_angle_zenith,
        tilt_angle_azimuth,
        zernike_coefficients,
    )

    if not batched and not needs_grad:
        z_t = torch.as_tensor(z_position_list, dtype=torch.float32)
        with torch.no_grad():
            ws = OpticalWorkspace(
                yx_shape,
                yx_pixel_size,
                wavelength_illumination,
                index_of_refraction_media,
                float(torch.as_tensor(numerical_aperture_illumination).detach()),
                float(torch.as_tensor(numerical_aperture_detection).detach()),
                tilt_angle_zenith=float(tilt_zenith_t.detach()),
                tilt_angle_azimuth=float(torch.as_tensor(tilt_angle_azimuth, dtype=torch.float32).detach()),
                device=z_t.device,
                pupil_steepness=pupil_steepness,
                zernike_coefficients=zernike_coefficients,
                half_plane=False,
            )
            a_tf, p_tf, _, _, _, _, _, _ = calculate_wotf_and_gram(
                ws,
                invert_phase_contrast=invert_phase_contrast,
                z_position_list=z_t,
            )
        return a_tf, p_tf

    # Extract float values for Nyquist computation (not in gradient chain)
    na_ill_val = float(torch.as_tensor(numerical_aperture_illumination).detach())
    na_det_val = float(torch.as_tensor(numerical_aperture_detection).detach())

    yx_pixel_size = YXPixelSize.from_value(yx_pixel_size)

    transverse_nyquist = sampling.transverse_nyquist(
        wavelength_illumination,
        na_ill_val,
        na_det_val,
    )
    y_factor = int(np.ceil(yx_pixel_size.y / transverse_nyquist))
    x_factor = int(np.ceil(yx_pixel_size.x / transverse_nyquist))

    (
        absorption_2d_to_3d_transfer_function,
        phase_2d_to_3d_transfer_function,
    ) = _calculate_wrap_unsafe_transfer_function(
        (
            yx_shape[0] * y_factor,
            yx_shape[1] * x_factor,
        ),
        YXPixelSize(y=yx_pixel_size.y / y_factor, x=yx_pixel_size.x / x_factor),
        z_position_list,
        wavelength_illumination,
        index_of_refraction_media,
        numerical_aperture_illumination,
        numerical_aperture_detection,
        invert_phase_contrast=invert_phase_contrast,
        tilt_angle_zenith=tilt_angle_zenith,
        tilt_angle_azimuth=tilt_angle_azimuth,
        pupil_steepness=pupil_steepness,
        zernike_coefficients=zernike_coefficients,
    )

    # nd_fourier_central_cuboid preserves leading batch dims
    return (
        sampling.nd_fourier_central_cuboid(absorption_2d_to_3d_transfer_function, yx_shape),
        sampling.nd_fourier_central_cuboid(phase_2d_to_3d_transfer_function, yx_shape),
    )


def _calculate_wrap_unsafe_transfer_function(
    yx_shape: Tuple[int, int],
    yx_pixel_size: float,
    z_position_list: Union[list, Tensor],
    wavelength_illumination: float,
    index_of_refraction_media: float,
    numerical_aperture_illumination: Union[float, Tensor],
    numerical_aperture_detection: Union[float, Tensor],
    invert_phase_contrast: bool = False,
    tilt_angle_zenith: Union[float, Tensor] = 0.0,
    tilt_angle_azimuth: Union[float, Tensor] = 0.0,
    pupil_steepness: float = 10000.0,
    zernike_coefficients: list | None = None,
) -> Tuple[Tensor, Tensor]:
    na_ill = torch.as_tensor(numerical_aperture_illumination, dtype=torch.float32)
    na_det = torch.as_tensor(numerical_aperture_detection, dtype=torch.float32)

    # Clamp illumination NA if >= detection NA (differentiable)
    clamped_ill = torch.where(
        na_ill >= na_det,
        0.9 * na_det,
        na_ill,
    )
    if (na_ill >= na_det).any():
        warnings.warn(
            "numerical_aperture_illumination is >= "
            "numerical_aperture_detection. Setting "
            "numerical_aperture_illumination to 0.9 * "
            "numerical_aperture_detection to avoid singularities."
        )

    z_positions = torch.as_tensor(z_position_list, dtype=torch.float32)
    if invert_phase_contrast:
        z_positions = -z_positions

    with torch.no_grad():
        fyy, fxx = util.generate_frequencies(yx_shape, yx_pixel_size, device=z_positions.device)
        radial_frequencies = torch.sqrt(fyy**2 + fxx**2)

    # Detect batched tilt angles
    tilt_zenith_t = torch.as_tensor(tilt_angle_zenith, dtype=torch.float32)
    tilt_azimuth_t = torch.as_tensor(tilt_angle_azimuth, dtype=torch.float32)
    batched = tilt_zenith_t.ndim >= 1 and tilt_zenith_t.shape[0] > 1

    detection_pupil = optics.generate_pupil(
        radial_frequencies,
        na_det,
        wavelength_illumination,
        steepness=pupil_steepness,
    )

    # Apply Zernike aberrations as complex phase on detection pupil
    if zernike_coefficients is not None:
        zernike_phase = optics.compute_zernike_phase(
            fxx,
            fyy,
            na_det,
            wavelength_illumination,
            zernike_coefficients,
        )
        detection_pupil_aberrated = detection_pupil * torch.exp(1j * zernike_phase)
    else:
        detection_pupil_aberrated = detection_pupil

    propagation_kernel = optics.generate_propagation_kernel(
        radial_frequencies,
        detection_pupil,
        wavelength_illumination / index_of_refraction_media,
        z_positions,
    )

    # det_prop: (Z, Yos, Xos) — uses aberrated pupil for WOTF
    det_prop = detection_pupil_aberrated.unsqueeze(0) * propagation_kernel

    # Generate tilted illumination pupil
    # For batched (B,) tilt angles, reshape to (B, 1, 1) so
    # generate_tilted_pupil broadcasts against (Yos, Xos) grids
    if batched:
        tilt_angle_zenith = tilt_zenith_t[:, None, None]
        tilt_angle_azimuth = tilt_azimuth_t[:, None, None]

    illumination_pupil = optics.generate_tilted_pupil(
        fxx,
        fyy,
        clamped_ill,
        wavelength_illumination,
        index_of_refraction_media,
        tilt_angle_zenith,
        tilt_angle_azimuth,
    )  # (Yos, Xos) or (B, Yos, Xos)

    if not batched:
        # Unbatched WOTF: ill (Yos, Xos) broadcasts against det_prop (Z, Yos, Xos)
        return optics.compute_weak_object_transfer_function_2d(illumination_pupil, det_prop)

    # Batched WOTF: ill (B, 1, Yos, Xos) broadcasts against
    # det_prop (1, Z, Yos, Xos) -> (B, Z, Yos, Xos)
    return optics.compute_weak_object_transfer_function_2d(illumination_pupil[:, None], det_prop[None])


def calculate_singular_system(
    absorption_2d_to_3d_transfer_function: Tensor,
    phase_2d_to_3d_transfer_function: Tensor,
    use_svd: bool = True,
    max_svd_pixels: int = 65536,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Calculates the singular system of the absorption and phase transfer
    functions.

    Parameters
    ----------
    absorption_2d_to_3d_transfer_function : Tensor
        Transfer function for absorption, shape ``(Z, Vy, Vx)`` or
        ``(B, Z, Vy, Vx)``
    phase_2d_to_3d_transfer_function : Tensor
        Transfer function for phase, same shape as absorption TF
    use_svd : bool
        If True (default), use torch.linalg.svd for best reconstruction
        accuracy. Set to False for a norm-based decomposition that
        supports gradient backpropagation on all devices
    max_svd_pixels : int, optional
        Pixel chunk size for bounded-memory ``torch.linalg.svd`` when gradients
        are not required, by default 65536.

    Returns
    -------
    Tuple[Tensor, Tensor, Tensor]
        - U : ``(2, 2, Vy, Vx)`` or ``(B, 2, 2, Vy, Vx)``
        - S : ``(2, Vy, Vx)`` or ``(B, 2, Vy, Vx)``
        - Vh : ``(2, Z, Vy, Vx)`` or ``(B, 2, Z, Vy, Vx)``
    """
    batched = absorption_2d_to_3d_transfer_function.ndim == 4
    if not batched:
        absorption_2d_to_3d_transfer_function = absorption_2d_to_3d_transfer_function.unsqueeze(0)
        phase_2d_to_3d_transfer_function = phase_2d_to_3d_transfer_function.unsqueeze(0)

    # sfYX shape: (B, s=2, Z, Vy, Vx)
    sfYX = torch.stack(
        (
            absorption_2d_to_3d_transfer_function,
            phase_2d_to_3d_transfer_function,
        ),
        dim=1,
    )
    B, s, Z, Vy, Vx = sfYX.shape

    if use_svd:
        n_pix = Vy * Vx
        if not sfYX.requires_grad and max_svd_pixels > 0 and n_pix > max_svd_pixels:
            dev = sfYX.device
            U = torch.empty((B, s, s, n_pix), dtype=sfYX.dtype, device=dev)
            S = torch.empty((B, s, n_pix), dtype=sfYX.real.dtype, device=dev)
            Vh = torch.empty((B, s, Z, n_pix), dtype=sfYX.dtype, device=dev)
            flat = sfYX.reshape(B, s, Z, n_pix)
            for start in range(0, n_pix, max_svd_pixels):
                end = min(start + max_svd_pixels, n_pix)
                chunk = flat[:, :, :, start:end].permute(0, 3, 1, 2)  # (B, chunk, s, Z)
                Up, Sp, Vhp = torch.linalg.svd(chunk, full_matrices=False)
                U[:, :, :, start:end] = Up.permute(0, 2, 3, 1)
                S[:, :, start:end] = Sp.permute(0, 2, 1)
                Vh[:, :, :, start:end] = Vhp.permute(0, 2, 3, 1)
            U = U.reshape(B, s, s, Vy, Vx)
            S = S.reshape(B, s, Vy, Vx)
            Vh = Vh.reshape(B, s, Z, Vy, Vx)
        else:
            BVyVxsZ = sfYX.permute(0, 3, 4, 1, 2)
            Up, Sp, Vhp = torch.linalg.svd(BVyVxsZ, full_matrices=False)
            U = Up.permute(0, 3, 4, 1, 2)  # (B, s, s, Vy, Vx)
            S = Sp.permute(0, 3, 1, 2)  # (B, s, Vy, Vx)
            Vh = Vhp.permute(0, 3, 4, 1, 2)  # (B, s, Z, Vy, Vx)
    else:
        S = torch.sqrt(torch.clamp(torch.sum(torch.abs(sfYX) ** 2, dim=2), min=1e-12))  # (B, s=2, Vy, Vx)
        Vh = sfYX / (S[:, :, None] + 1e-12)  # (B, s=2, Z, Vy, Vx)
        U = torch.zeros(B, s, s, Vy, Vx, dtype=sfYX.dtype, device=sfYX.device)
        for i in range(s):
            U[:, i, i] = 1.0

    if not batched:
        U = U.squeeze(0)
        S = S.squeeze(0)
        Vh = Vh.squeeze(0)

    return U, S, Vh


def visualize_transfer_function(
    viewer,
    absorption_2d_to_3d_transfer_function: Tensor,
    phase_2d_to_3d_transfer_function: Tensor,
) -> None:
    """Note: unlike other `visualize_transfer_function` calls, this transfer
    function is a mixed 3D-to-2D transfer function, so it cannot reuse
    util.add_transfer_function_to_viewer. If more 3D-to-2D transfer functions
    are added, consider refactoring.
    """
    arrays = [
        (torch.imag(absorption_2d_to_3d_transfer_function), "Im(absorb TF)"),
        (torch.real(absorption_2d_to_3d_transfer_function), "Re(absorb TF)"),
        (torch.imag(phase_2d_to_3d_transfer_function), "Im(phase TF)"),
        (torch.real(phase_2d_to_3d_transfer_function), "Re(phase TF)"),
    ]

    for array in arrays:
        lim = (0.5 * torch.max(torch.abs(array[0]))).item()
        viewer.add_image(
            torch.fft.ifftshift(array[0], dim=(1, 2)).cpu().numpy(),
            name=array[1],
            colormap="bwr",
            contrast_limits=(-lim, lim),
            scale=(1, 1, 1),
        )
    viewer.dims.order = (2, 0, 1)


def visualize_point_spread_function(
    viewer,
    absorption_2d_to_3d_transfer_function: Tensor,
    phase_2d_to_3d_transfer_function: Tensor,
) -> None:
    arrays = [
        (torch.fft.ifftn(absorption_2d_to_3d_transfer_function), "absorb PSF"),
        (torch.fft.ifftn(phase_2d_to_3d_transfer_function), "phase PSF"),
    ]

    for array in arrays:
        lim = (0.5 * torch.max(torch.abs(array[0]))).item()
        viewer.add_image(
            torch.fft.ifftshift(array[0], dim=(1, 2)).cpu().numpy(),
            name=array[1],
            colormap="bwr",
            contrast_limits=(-lim, lim),
            scale=(1, 1, 1),
        )
    viewer.dims.order = (0, 1, 2)


def apply_transfer_function(
    yx_absorption: Tensor,
    yx_phase: Tensor,
    absorption_2d_to_3d_transfer_function: Tensor,
    phase_2d_to_3d_transfer_function: Tensor,
) -> Tensor:
    # Very simple simulation, consider adding noise and bkg knobs

    # simulate absorbing object
    yx_absorption_hat = torch.fft.fftn(yx_absorption)
    zyx_absorption_data_hat = yx_absorption_hat[None, ...] * absorption_2d_to_3d_transfer_function
    zyx_absorption_data = torch.real(torch.fft.ifftn(zyx_absorption_data_hat, dim=(1, 2)))

    # simulate phase object
    yx_phase_hat = torch.fft.fftn(yx_phase)
    zyx_phase_data_hat = yx_phase_hat[None, ...] * phase_2d_to_3d_transfer_function
    zyx_phase_data = torch.real(torch.fft.ifftn(zyx_phase_data_hat, dim=(1, 2)))

    # sum and add background
    data = zyx_absorption_data + zyx_phase_data
    data = data + 10  # Add a direct background
    return data


def _fold_full_phase_filter_to_rfft(f_full: Tensor) -> Tensor:
    """Fold a full-plane ``(Z, Y, X)`` phase filter into an exact ``rfft2`` half-plane filter."""
    y, x = f_full.shape[-2], f_full.shape[-1]
    sw = x // 2 + 1
    dev = f_full.device
    f_half = f_full[..., :sw].clone()
    neg_kx = (-torch.arange(sw, device=dev)) % x
    f_half[:, y // 2, :] = 0.5 * (f_full[:, y // 2, :sw] + torch.conj(f_full[:, y // 2, neg_kx]))
    neg_ky = (-torch.arange(y, device=dev)) % y
    col = f_half[:, :, -1]
    f_half[:, :, -1] = 0.5 * (col + torch.conj(col[:, neg_ky]))
    f_half[:, 0, 0] = f_half[:, 0, 0].real.to(f_half.dtype)
    f_half[:, y // 2, 0] = f_half[:, y // 2, 0].real.to(f_half.dtype)
    return f_half


def apply_inverse_transfer_function(
    zyx_data: Tensor,
    singular_system: Tuple[Tensor, Tensor, Tensor],
    reconstruction_algorithm: Literal["Tikhonov", "TV", "RL", "RLGC"] = "Tikhonov",
    regularization_strength: float = 1e-3,
    reg_p: float = 1e-6,  # TODO: use this parameter
    TV_rho_strength: float = 1e-3,
    TV_iterations: int = 10,
    bg_filter: bool = False,
    apodization_rolloff: float = 0.0,
    taper_weights: Tensor | None = None,
    phase_only: bool = False,
) -> Tuple[Tensor | None, Tensor]:
    """Reconstructs absorption and phase from zyx_data.

    Parameters
    ----------
    zyx_data : Tensor
        Raw data of shape ``(Z, Y, X)`` or ``(B, Z, Y, X)``
    singular_system : Tuple[Tensor, Tensor, Tensor]
        Singular system ``(U, S, Vh)``. Unbatched shapes:
        ``(2, 2, Vy, Vx)``, ``(2, Vy, Vx)``, ``(2, Z, Vy, Vx)``.
        Batched shapes have a leading ``B`` dimension.
    reconstruction_algorithm : {"Tikhonov", "TV"}, optional
        By default "Tikhonov". "TV" is not implemented.
    regularization_strength : float, optional
        Regularization parameter, by default 1e-3
    reg_p : float, optional
        TV-specific phase regularization parameter, by default 1e-6
    TV_rho_strength : float, optional
        TV-specific rho strength, by default 1e-3
    TV_iterations : int, optional
        TV-specific number of iterations, by default 10
    bg_filter : bool, optional
        Slow-varying 2D background normalization, by default False
    apodization_rolloff : float, optional
        Raised-cosine roll-off fraction applied to the inverse filter at
        the transverse Nyquist edge. Suppresses Nyquist-rate checkerboard
        artifacts in the reconstruction when the optical band limit
        exceeds the sampling Nyquist frequency. By default 0.0.
    taper_weights : Tensor, optional
        Optional ``(Vy, Vx)`` multiplicative apodization window (e.g. from
        :func:`waveorder.sampling.rim_taper_weights`).
    phase_only : bool, optional
        If True, skip the absorption channel and use Z-chunked half-plane
        ``rfft2`` streaming when applicable, returning ``(None, phase_yx)``.

    Returns
    -------
    Tuple[Tensor | None, Tensor]
        ``(yx_absorption, yx_phase)`` with shape ``(Y, X)`` or ``(B, Y, X)``
        (``yx_absorption`` is ``None`` when ``phase_only=True``).
    """
    batched = zyx_data.ndim == 4
    if not batched:
        zyx_data = zyx_data.unsqueeze(0)

    if reconstruction_algorithm == "Tikhonov":
        U, S, Vh = singular_system
        batched_ss = S.ndim == 4  # (B, 2, Vy, Vx)
        needs_grad = _requires_grad(zyx_data, U, S, Vh, regularization_strength)

        S_reg = tikhonov_regularized_inverse_filter(S, regularization_strength, apodization_rolloff=apodization_rolloff)
        if taper_weights is not None:
            S_reg = S_reg * taper_weights.to(device=S_reg.device, dtype=S_reg.dtype)

        # Fast phase-only streaming path for unbatched singular systems matching input YX
        if (
            phase_only
            and not batched_ss
            and not needs_grad
            and tuple(S.shape[-2:]) == tuple(zyx_data.shape[-2:])
        ):
            y, x = zyx_data.shape[-2], zyx_data.shape[-1]
            even_yx = (y % 2 == 0) and (x % 2 == 0)
            # Contract only the phase row (s = 1) -> (Z, Y, X)
            w_phase = torch.conj(U[1]) * S_reg
            f_phase_full = torch.einsum("j...,jf...->f...", w_phase, torch.conj(Vh))
            if even_yx:
                f_phase = _fold_full_phase_filter_to_rfft(f_phase_full)
                del f_phase_full
            else:
                f_phase = f_phase_full
            results = [
                apply_phase_filter_streaming(zyx_data[b], f_phase, even_yx, bg_filter=bg_filter)
                for b in range(zyx_data.shape[0])
            ]
            phase_yx = torch.stack(results, dim=0)
            if not batched:
                phase_yx = phase_yx.squeeze(0)
            return None, phase_yx

        # Normalize: (B, Z, Y, X)
        zyx = util.inten_normalization(zyx_data, bg_filter=bg_filter)

        if not batched_ss:
            # Shared singular system: compute inverse filter once
            sfyx_inverse_filter = torch.einsum("sj...,j...,jf...->fs...", torch.conj(U), S_reg, torch.conj(Vh))
            results = []
            for b in range(zyx.shape[0]):
                results.append(apply_filter_bank(sfyx_inverse_filter, zyx[b]))
            output = torch.stack(results, dim=0)  # (B, 2, Y, X)
        else:
            # Per-tile singular system: compute inverse filter per tile
            results = []
            for b in range(zyx.shape[0]):
                filt_b = torch.einsum("sj...,j...,jf...->fs...", torch.conj(U[b]), S_reg[b], torch.conj(Vh[b]))
                results.append(apply_filter_bank(filt_b, zyx[b]))
            output = torch.stack(results, dim=0)  # (B, 2, Y, X)

    # ADMM deconvolution with anisotropic TV regularization
    elif reconstruction_algorithm == "TV":
        raise NotImplementedError

    elif reconstruction_algorithm in ("RL", "RLGC"):
        raise NotImplementedError("RL/RLGC reconstruction is only implemented for 3D fluorescence")

    absorption_yx = None if phase_only else output[:, 0]  # (B, Y, X)
    phase_yx = output[:, 1]  # (B, Y, X)

    if not batched:
        if absorption_yx is not None:
            absorption_yx = absorption_yx.squeeze(0)
        phase_yx = phase_yx.squeeze(0)

    return absorption_yx, phase_yx


def reconstruct(
    zyx_data: Tensor,
    yx_pixel_size: float,
    z_position_list: Union[list, Tensor],
    wavelength_illumination: float,
    index_of_refraction_media: float,
    numerical_aperture_illumination: Union[float, Tensor] = 0.9,
    numerical_aperture_detection: Union[float, Tensor] = 1.2,
    invert_phase_contrast: bool = False,
    reconstruction_algorithm: Literal["Tikhonov", "TV", "RL", "RLGC"] = "Tikhonov",
    regularization_strength: float = 1e-3,
    reg_p: float = 1e-6,
    TV_rho_strength: float = 1e-3,
    TV_iterations: int = 10,
    bg_filter: bool = False,
    tilt_angle_zenith: Union[float, Tensor] = 0.0,
    tilt_angle_azimuth: Union[float, Tensor] = 0.0,
    pupil_steepness: float = 10000.0,
    apodization_rolloff: float = 0.0,
    rim_taper: float = 0.0,
    decomposition: Literal["auto", "gram", "svd", "per_channel"] = "auto",
    zernike_coefficients: list | None = None,
    phase_only: bool = False,
) -> Tuple[Tensor | None, Tensor]:
    """Reconstruct 2D absorption and phase from a brightfield defocus stack.

    Parameters
    ----------
    zyx_data : Tensor
        Raw data of shape ``(Z, Y, X)`` or ``(B, Z, Y, X)``
    yx_pixel_size : float
        Pixel size in the transverse (Y, X) dimensions
    z_position_list : list or Tensor
        Defocus distances in micrometers
    wavelength_illumination : float
        Wavelength of illumination light
    index_of_refraction_media : float
        Refractive index of the surrounding medium
    numerical_aperture_illumination : float or Tensor
        Illumination numerical aperture
    numerical_aperture_detection : float or Tensor
        Detection numerical aperture
    invert_phase_contrast : bool, optional
        Invert phase contrast, by default False
    reconstruction_algorithm : {"Tikhonov", "TV"}, optional
        By default "Tikhonov".
    regularization_strength : float, optional
        Regularization parameter, by default 1e-3
    reg_p : float, optional
        TV-specific phase regularization parameter, by default 1e-6
    TV_rho_strength : float, optional
        TV-specific regularization parameter, by default 1e-3
    TV_iterations : int, optional
        TV-specific number of iterations, by default 10
    bg_filter : bool, optional
        Slow-varying 2D background normalization, by default False
    tilt_angle_zenith : float or Tensor, optional
        Illumination tilt zenith angle in radians, by default 0.0
        Scalar for shared tilt, ``(B,)`` tensor for per-tile tilt.
    tilt_angle_azimuth : float or Tensor, optional
        Illumination tilt azimuth angle in radians, by default 0.0
        Scalar for shared tilt, ``(B,)`` tensor for per-tile tilt.
    pupil_steepness : float, optional
        Sigmoid steepness for smooth pupil cutoff, by default 10000.0
    apodization_rolloff : float, optional
        Raised-cosine roll-off fraction applied to the inverse filter at
        the transverse Nyquist edge, by default 0.0 (no apodization).
    rim_taper : float, optional
        Isotropic raised-cosine apodization fraction over the outermost rim
        of ``min(f_WOTF, f_Nyquist)`` (0 = off; 0.16 recommended to suppress
        WOTF-rim woven and +-45 deg diagonal grid artifacts).
    decomposition : {"auto", "gram", "svd", "per_channel"}, optional
        Inversion method for the joint absorption-phase transfer function,
        by default "auto".

        - "gram": closed-form 2x2 Hermitian Gram inverse
          ``(H H^H + reg I)^-1 H``. Mathematically identical to exact SVD
          Tikhonov, zero SVD calls, and fully differentiable on all devices.
        - "svd": explicit ``torch.linalg.svd`` singular system.
        - "per_channel": invert each channel independently (ignoring
          absorption-phase coupling).
        - "auto": uses "gram" for Tikhonov (matching exact SVD for both
          inference and gradient optimization).
    zernike_coefficients : list, optional
        7 Zernike coefficients (Noll 4-10) in radians.
    phase_only : bool, optional
        If True, skip computing absorption and return ``(None, yx_phase)``.

    Returns
    -------
    Tuple[Tensor | None, Tensor]
        ``(yx_absorption, yx_phase)`` with shape ``(Y, X)`` or ``(B, Y, X)``.
    """
    if decomposition not in ("auto", "gram", "svd", "per_channel"):
        raise ValueError(
            f"Unknown decomposition {decomposition!r}; choose 'auto', 'gram', 'svd', or 'per_channel'"
        )

    if not isinstance(z_position_list, Tensor):
        z_position_list = torch.as_tensor(z_position_list, dtype=torch.float32, device=zyx_data.device)

    use_gram = decomposition == "gram" or (decomposition == "auto" and reconstruction_algorithm == "Tikhonov")
    batched = zyx_data.ndim == 4
    yx_shape = (int(zyx_data.shape[-2]), int(zyx_data.shape[-1]))
    needs_grad = _requires_grad(
        zyx_data,
        z_position_list,
        numerical_aperture_illumination,
        numerical_aperture_detection,
        tilt_angle_zenith,
        tilt_angle_azimuth,
        regularization_strength,
        zernike_coefficients,
    )

    na_ill_val = float(torch.as_tensor(numerical_aperture_illumination).detach())
    na_det_val = float(torch.as_tensor(numerical_aperture_detection).detach())
    wotf_cutoff = (na_det_val + na_ill_val) / float(wavelength_illumination)

    if use_gram:
        if reconstruction_algorithm == "TV":
            raise NotImplementedError
        if reconstruction_algorithm in ("RL", "RLGC"):
            raise NotImplementedError("RL/RLGC reconstruction is only implemented for 3D fluorescence")

        # Ultra-fast half-plane streaming path for non-differentiable unbatched phase-only inference
        if phase_only and not batched and not needs_grad:
            tilt_z_t = torch.as_tensor(tilt_angle_zenith, dtype=torch.float32)
            tilt_a_t = torch.as_tensor(tilt_angle_azimuth, dtype=torch.float32)
            if tilt_z_t.ndim == 0 or tilt_z_t.shape[0] == 1:
                dev = zyx_data.device
                z_t = torch.as_tensor(z_position_list, dtype=torch.float32, device=dev)
                with torch.no_grad():
                    ws = OpticalWorkspace(
                        yx_shape,
                        yx_pixel_size,
                        wavelength_illumination,
                        index_of_refraction_media,
                        na_ill_val,
                        na_det_val,
                        tilt_angle_zenith=float(tilt_z_t.item()),
                        tilt_angle_azimuth=float(tilt_a_t.item()),
                        device=dev,
                        pupil_steepness=pupil_steepness,
                        zernike_coefficients=zernike_coefficients,
                    )
                    a_tf, p_tf, g00, g11, g01, an, pn, _ = calculate_wotf_and_gram(
                        ws,
                        invert_phase_contrast=invert_phase_contrast,
                        z_position_list=z_t,
                    )
                    taper_spec = None
                    if rim_taper > 0.0:
                        taper_spec = sampling.rim_taper_weights(
                            yx_shape, yx_pixel_size, wotf_cutoff, rim_taper, rfft=ws.half_plane, device=dev
                        )
                    if apodization_rolloff > 0.0:
                        wy = sampling.raised_cosine_window(yx_shape[0], apodization_rolloff, device=dev)
                        wx = sampling.raised_cosine_window(yx_shape[1], apodization_rolloff, device=dev)[: ws.spec_w]
                        apod = (wy[:, None] * wx[None, :]).to(torch.float32)
                        taper_spec = apod if taper_spec is None else (taper_spec * apod)
                    f_phase = gram_to_phase_filter(
                        ws, a_tf, p_tf, g00, g11, g01, an, pn, float(regularization_strength), taper_spec=taper_spec
                    )
                    phase_yx = apply_phase_filter_streaming(zyx_data, f_phase, ws.half_plane, bg_filter=bg_filter)
                return None, phase_yx

        # Differentiable / batched / dual-channel Gram inverse path
        absorption_tf, phase_tf = calculate_transfer_function(
            yx_shape,
            yx_pixel_size,
            z_position_list,
            wavelength_illumination,
            index_of_refraction_media,
            numerical_aperture_illumination,
            numerical_aperture_detection,
            invert_phase_contrast=invert_phase_contrast,
            tilt_angle_zenith=tilt_angle_zenith,
            tilt_angle_azimuth=tilt_angle_azimuth,
            pupil_steepness=pupil_steepness,
            zernike_coefficients=zernike_coefficients,
        )
        taper_w = (
            sampling.rim_taper_weights(
                yx_shape, yx_pixel_size, wotf_cutoff, rim_taper, rfft=False, device=absorption_tf.device
            )
            if rim_taper > 0.0
            else None
        )
        zyx = util.inten_normalization(zyx_data, bg_filter=bg_filter)
        if not batched:
            zyx = zyx.unsqueeze(0)
        y_hat = torch.fft.fft2(zyx)  # (B, Z, Y, X)

        if phase_only:
            f_phase = gram_inverse_filters(
                absorption_tf,
                phase_tf,
                regularization_strength,
                phase_only=True,
                apodization_rolloff=apodization_rolloff,
                taper_weights=taper_w,
            )  # (Z, Y, X) or (B, Z, Y, X)
            if f_phase.ndim == 3:
                f_phase = f_phase.unsqueeze(0)
            phase_yx = torch.fft.ifft2(torch.sum(f_phase * y_hat, dim=1)).real
            if not batched:
                phase_yx = phase_yx.squeeze(0)
            return None, phase_yx

        filt = gram_inverse_filters(
            absorption_tf,
            phase_tf,
            regularization_strength,
            phase_only=False,
            apodization_rolloff=apodization_rolloff,
            taper_weights=taper_w,
        )  # (Z, 2, Y, X) or (B, Z, 2, Y, X)
        if filt.ndim == 4:
            filt = filt.unsqueeze(0)
        # filt: (B_or_1, Z, 2, Y, X), y_hat: (B, Z, Y, X) -> (B, 2, Y, X)
        out_spec = torch.sum(filt * y_hat.unsqueeze(2), dim=1)
        out = torch.fft.ifft2(out_spec).real
        absorption_yx, phase_yx = out[:, 0], out[:, 1]
        if not batched:
            absorption_yx = absorption_yx.squeeze(0)
            phase_yx = phase_yx.squeeze(0)
        return absorption_yx, phase_yx

    # Legacy explicit SVD or per_channel path
    absorption_tf, phase_tf = calculate_transfer_function(
        yx_shape,
        yx_pixel_size,
        z_position_list,
        wavelength_illumination,
        index_of_refraction_media,
        numerical_aperture_illumination,
        numerical_aperture_detection,
        invert_phase_contrast=invert_phase_contrast,
        tilt_angle_zenith=tilt_angle_zenith,
        tilt_angle_azimuth=tilt_angle_azimuth,
        pupil_steepness=pupil_steepness,
        zernike_coefficients=zernike_coefficients,
    )
    taper_w = (
        sampling.rim_taper_weights(
            yx_shape, yx_pixel_size, wotf_cutoff, rim_taper, rfft=False, device=absorption_tf.device
        )
        if rim_taper > 0.0
        else None
    )
    use_svd = decomposition == "svd"
    singular_system = calculate_singular_system(absorption_tf, phase_tf, use_svd=use_svd)
    return apply_inverse_transfer_function(
        zyx_data,
        singular_system,
        reconstruction_algorithm=reconstruction_algorithm,
        regularization_strength=regularization_strength,
        reg_p=reg_p,
        TV_rho_strength=TV_rho_strength,
        TV_iterations=TV_iterations,
        bg_filter=bg_filter,
        apodization_rolloff=apodization_rolloff,
        taper_weights=taper_w,
        phase_only=phase_only,
    )
