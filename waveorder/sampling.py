import numpy as np
import torch

from waveorder._pixel_size import YXPixelSize


def transverse_nyquist(
    wavelength_emission,
    numerical_aperture_illumination,
    numerical_aperture_detection,
):
    """Transverse Nyquist sample spacing in `wavelength_emission` units.

    For widefield label-free imaging, the transverse Nyquist sample spacing is
    lambda / (2 * (NA_ill + NA_det)).

    Perhaps surprisingly, the transverse Nyquist sample spacing for widefield
    fluorescence is lambda / (4 * NA), which is equivalent to the above formula
    when NA_ill = NA_det.

    Parameters
    ----------
    wavelength_emission : float
        Output units match these units
    numerical_aperture_illumination : float
        For widefield fluorescence, set to numerical_aperture_detection
    numerical_aperture_detection : float

    Returns
    -------
    float
        Transverse Nyquist sample spacing

    """
    return wavelength_emission / (2 * (numerical_aperture_detection + numerical_aperture_illumination))


def axial_nyquist(
    wavelength_emission,
    numerical_aperture_detection,
    index_of_refraction_media,
):
    """Axial Nyquist sample spacing in `wavelength_emission` units.

    For widefield microscopes, the axial Nyquist cutoff frequency is:

    (n/lambda) - sqrt( (n/lambda)^2 - (NA_det/lambda)^2 ),

    and the axial Nyquist sample spacing is 1 / (2 * cutoff_frequency).

    Perhaps surprisingly, the axial Nyquist sample spacing is independent of
    the illumination numerical aperture.

    Parameters
    ----------
    wavelength_emission : float
        Output units match these units
    numerical_aperture_detection : float
    index_of_refraction_media: float

    Returns
    -------
    float
        Axial Nyquist sample spacing

    """
    n_on_lambda = index_of_refraction_media / wavelength_emission
    cutoff_frequency = n_on_lambda - np.sqrt(n_on_lambda**2 - (numerical_aperture_detection / wavelength_emission) ** 2)
    return 1 / (2 * cutoff_frequency)


def raised_cosine_window(size, rolloff, device=None):
    """1D raised-cosine apodization window in unshifted (fftfreq) order.

    The window is 1 over the inner ``1 - rolloff`` fraction of the band
    and rolls off smoothly (half-cosine) to 0 at the Nyquist frequency.

    Parameters
    ----------
    size : int
        Number of frequency samples.
    rolloff : float
        Fraction of the band (0 to 1] over which the window rolls off
        from 1 to 0 at the band edge.
    device : str, torch.device, or None
        Output tensor device.

    Returns
    -------
    torch.Tensor
        Window of shape ``(size,)`` in fftfreq (unshifted) order.
    """
    normalized_frequency = torch.abs(torch.fft.fftfreq(size, device=device)) * 2  # 1.0 at Nyquist
    rolloff_start = 1 - rolloff
    window = torch.ones(size, device=device)
    mask = normalized_frequency > rolloff_start
    window[mask] = 0.5 * (1 + torch.cos(torch.pi * (normalized_frequency[mask] - rolloff_start) / rolloff))
    return window


def apply_transverse_apodization(fourier_filter: torch.Tensor, rolloff: float) -> torch.Tensor:
    """Apply a raised-cosine window to the final Y/X axes in unshifted FFT order.

    ``rolloff`` is a fraction between 0 and 1. Zero returns the input tensor
    unchanged, without allocation. Positive rolloff returns a new tensor,
    preserving leading axes and leaving the input untouched.
    """
    if rolloff > 0:
        window = raised_cosine_window(fourier_filter.shape[-2], rolloff, device=fourier_filter.device)[
            :, None
        ] * raised_cosine_window(fourier_filter.shape[-1], rolloff, device=fourier_filter.device)
        return fourier_filter * window
    return fourier_filter


def rim_taper_weights(
    yx_shape: tuple[int, int],
    yx_pixel_size: float | YXPixelSize,
    wotf_cutoff: float,
    rim_taper: float,
    *,
    rfft: bool = False,
    device=None,
) -> torch.Tensor | None:
    """Isotropic raised-cosine apodization over the outermost ``rim_taper`` fraction
    of ``min(wotf_cutoff, f_nyquist)``.

    Suppresses both the WOTF-rim Tikhonov noise-amplification ring (~2 px woven grid
    when ``wotf_cutoff <= f_nyquist``) and super-Nyquist +-45 deg corner lobes
    (diagonal cross-hatch grid when ``wotf_cutoff > f_nyquist``) while leaving
    passband biological features untouched.

    Parameters
    ----------
    yx_shape : tuple[int, int]
        Full spatial ``(Y, X)`` shape.
    yx_pixel_size : float or YXPixelSize
        Transverse pixel size in the same inverse units as ``wotf_cutoff``.
    wotf_cutoff : float
        Coherent WOTF frequency cutoff ``(NA_det + NA_ill) / wavelength``.
    rim_taper : float
        Outer rim roll-off fraction (0 disables; 0.16 recommended; capped at 0.45).
    rfft : bool, optional
        If True, return half-plane ``(Y, X // 2 + 1)`` weights matching ``rfft2``.
    device : str, torch.device, or None, optional
        Output tensor device.

    Returns
    -------
    torch.Tensor or None
        ``float32`` weight tensor in unshifted FFT order, or ``None`` when
        ``rim_taper <= 0`` or non-finite.
    """
    taper = float(rim_taper or 0.0)
    if taper <= 0.0 or not np.isfinite(taper):
        return None
    px = YXPixelSize.from_value(yx_pixel_size)
    ny, nx = int(yx_shape[0]), int(yx_shape[1])
    fy = torch.fft.fftfreq(ny, d=px.y, device=device)
    fx = torch.fft.rfftfreq(nx, d=px.x, device=device) if rfft else torch.fft.fftfreq(nx, d=px.x, device=device)
    fr = torch.hypot(fy[:, None], fx[None, :])
    f_nyq = min(0.5 / px.y, 0.5 / px.x)
    f_bound = min(float(wotf_cutoff), f_nyq)
    f1 = 0.98 * f_bound
    f0 = max(0.50 * f_bound, (0.98 - min(taper, 0.45)) * f_bound)
    t = torch.clamp((fr - f0) / max(f1 - f0, 1e-12), 0.0, 1.0)
    return (0.5 * (1.0 + torch.cos(torch.pi * t))).to(torch.float32)


def nd_fourier_central_cuboid(source, target_shape):
    """Central cuboid of an N-D Fourier transform.

    If ``target_shape`` has fewer dimensions than ``source``, the
    central cuboid is taken from the last ``len(target_shape)``
    dimensions, preserving leading (batch) dimensions.

    Parameters
    ----------
    source : torch.Tensor
        Source tensor.
    target_shape : tuple of int
        Target spatial shape.

    Returns
    -------
    torch.Tensor
        Center cuboid in Fourier space.
    """
    n_dim = len(target_shape)
    dims = tuple(range(source.ndim))[-n_dim:]
    center_slices = tuple(
        slice((s - o) // 2, (s - o) // 2 + o) for s, o in zip(source.shape[-n_dim:], target_shape, strict=True)
    )
    center_slices = (slice(None),) * (source.ndim - n_dim) + center_slices
    return torch.fft.ifftshift(torch.fft.fftshift(source, dim=dims)[center_slices], dim=dims)
