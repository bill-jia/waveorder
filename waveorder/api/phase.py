"""Phase reconstruction: settings, transfer functions, inverse, and simulation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal, Union

import numpy as np
import torch
import xarray as xr
from pydantic import Field, NonNegativeFloat, model_validator

from waveorder import optics, sampling, util
from waveorder._pixel_size import YXPixelSize
from waveorder.api._settings import (
    FourierApplyInverseSettings,
    MyBaseModel,
    OptimizableFourierTransferFunctionSettings,
    WavelengthIllumination,
    _float_val,
)
from waveorder.api._utils import (
    _named_dataarray,
    _output_channel_names,
    _position_list_from_shape_scale_offset,
    _to_singular_system,
    _to_tensor,
    _wrap_output_tensor,
)
from waveorder.device import resolve_device
from waveorder.models import isotropic_thin_3d, phase_thick_3d
from waveorder.models.isotropic_thin_3d import (
    FastPhase2DReconstructor,
    FocusOffsetBank,
    compute_bf_rms_error,
    compute_phase2d_qc_metrics,
    select_focus_rois,
)
from waveorder.optim import (
    NullLogger,
    TensorBoardLogger,
    extract_optimizable_params,
    optimize_reconstruction,
)
from waveorder.optim._types import OptimizableFloat
from waveorder.optim.losses import (
    AlternatingSliceCorrelationLossSettings,
    MidbandPowerLossSettings,
    NormalizedTenengradLossSettings,
    WeightedMidbandPowerLossSettings,
    build_loss_fn,
)

# --- Settings ---


class TransferFunctionSettings(
    OptimizableFourierTransferFunctionSettings,
    WavelengthIllumination,
):
    numerical_aperture_illumination: Union[NonNegativeFloat, OptimizableFloat] = Field(
        default=0.9, description="(optimizable) condenser numerical aperture"
    )
    invert_phase_contrast: bool = Field(
        default=False,
        description="invert contrast for positive/negative phase",
    )

    @model_validator(mode="after")
    def validate_numerical_aperture_illumination(self):
        na_ill = _float_val(self.numerical_aperture_illumination)
        if na_ill > self.index_of_refraction_media:
            raise ValueError(
                f"numerical_aperture_illumination = {na_ill} must be less than or equal to index_of_refraction_media = {self.index_of_refraction_media}"
            )
        return self


class ApplyInverseSettings(FourierApplyInverseSettings):
    rim_taper: float = Field(
        default=0.0,
        ge=0.0,
        le=0.45,
        description=(
            "isotropic raised-cosine apodization fraction over the outermost rim of "
            "min(f_WOTF, f_Nyquist) for 2D phase; suppresses WOTF-rim woven and +-45 deg "
            "diagonal grid artifacts while preserving passband biological detail (0 = off; "
            "0.16 recommended for high-NA 2D phase)"
        ),
    )

    def to_model_kwargs(self) -> dict:
        kwargs = super().to_model_kwargs()
        # Resolved into isotropic frequency weights using transfer_function optics.
        kwargs.pop("rim_taper", None)
        return kwargs


class Settings(MyBaseModel):
    transfer_function: TransferFunctionSettings = TransferFunctionSettings()
    apply_inverse: ApplyInverseSettings = ApplyInverseSettings()


# --- Functions ---


def simulate(
    settings: Settings = None,
    recon_dim: Literal[2, 3] = 3,
    zyx_shape: tuple[int, int, int] = (100, 256, 256),
    index_of_refraction_sample: float = 1.33,
    sphere_radius: float = 5,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Simulate brightfield phase data from a spherical phantom.

    For ``recon_dim=3``: thick 3D phantom imaged to 3D data.
    For ``recon_dim=2``: thin 2D phantom imaged through defocus to 3D data.

    Parameters
    ----------
    settings : Settings, optional
        Phase reconstruction settings. Uses defaults if None.
    recon_dim : {2, 3}
        Reconstruction dimensionality.
    zyx_shape : tuple of int
        (Z, Y, X) shape of the output arrays.
    index_of_refraction_sample : float
        Refractive index of the sample sphere.
    sphere_radius : float
        Radius of the phantom sphere in micrometers.

    Returns
    -------
    phantom : xr.DataArray
        CZYX array with a single Phantom channel.
    data : xr.DataArray
        CZYX array with a single Brightfield channel.
    """
    if settings is None:
        settings = Settings()

    s = settings.transfer_function.resolve_floats()
    yx_pixel_size = YXPixelSize.from_value(s.yx_pixel_size)
    Z, Y, X = zyx_shape
    zyx_coords = {
        "z": np.arange(Z) * s.z_pixel_size,
        "y": np.arange(Y) * yx_pixel_size.y,
        "x": np.arange(X) * yx_pixel_size.x,
    }

    if recon_dim == 3:
        zyx_phase = phase_thick_3d.generate_test_phantom(
            zyx_shape,
            yx_pixel_size,
            s.z_pixel_size,
            wavelength_illumination=s.wavelength_illumination,
            index_of_refraction_media=s.index_of_refraction_media,
            index_of_refraction_sample=index_of_refraction_sample,
            sphere_radius=sphere_radius,
        )
        real_tf, _ = phase_thick_3d.calculate_transfer_function(
            zyx_shape,
            yx_pixel_size,
            s.z_pixel_size,
            wavelength_illumination=s.wavelength_illumination,
            z_padding=0,
            index_of_refraction_media=s.index_of_refraction_media,
            numerical_aperture_illumination=s.numerical_aperture_illumination,
            numerical_aperture_detection=s.numerical_aperture_detection,
            tilt_angle_zenith=s.tilt_angle_zenith,
            tilt_angle_azimuth=s.tilt_angle_azimuth,
            zernike_coefficients=s.fixed_zernike_coefficients(),
        )
        zyx_data = phase_thick_3d.apply_transfer_function(zyx_phase, real_tf, z_padding=0, brightness=1e3)
        phantom_zyx = zyx_phase.numpy()

    elif recon_dim == 2:
        yx_shape = (Y, X)
        _, yx_phase = isotropic_thin_3d.generate_test_phantom(
            yx_shape=yx_shape,
            yx_pixel_size=s.yx_pixel_size,
            wavelength_illumination=s.wavelength_illumination,
            index_of_refraction_media=s.index_of_refraction_media,
            index_of_refraction_sample=index_of_refraction_sample,
            sphere_radius=sphere_radius,
        )
        z_position_list = _position_list_from_shape_scale_offset(
            shape=Z,
            scale=s.z_pixel_size,
            offset=s.z_focus_offset,
        )
        absorption_tf, phase_tf = isotropic_thin_3d.calculate_transfer_function(
            yx_shape=yx_shape,
            yx_pixel_size=s.yx_pixel_size,
            wavelength_illumination=s.wavelength_illumination,
            z_position_list=z_position_list,
            index_of_refraction_media=s.index_of_refraction_media,
            numerical_aperture_illumination=s.numerical_aperture_illumination,
            numerical_aperture_detection=s.numerical_aperture_detection,
            invert_phase_contrast=s.invert_phase_contrast,
            tilt_angle_zenith=s.tilt_angle_zenith,
            tilt_angle_azimuth=s.tilt_angle_azimuth,
            zernike_coefficients=s.fixed_zernike_coefficients(),
        )
        # Zero absorption, phase-only object
        yx_absorption = torch.zeros_like(yx_phase)
        zyx_data = isotropic_thin_3d.apply_transfer_function(yx_absorption, yx_phase, absorption_tf, phase_tf)
        # Tile 2D phantom along Z so it appears at every defocus plane
        phantom_zyx = np.broadcast_to(yx_phase.numpy()[None, :, :], (Z, Y, X)).copy()

    phantom = xr.DataArray(
        phantom_zyx[None, ...],
        dims=("c", "z", "y", "x"),
        coords={"c": ["Phantom"], **zyx_coords},
    )
    data = xr.DataArray(
        zyx_data.numpy()[None, ...],
        dims=("c", "z", "y", "x"),
        coords={"c": ["Brightfield"], **zyx_coords},
    )
    return phantom, data


def compute_transfer_function(
    czyx_data: xr.DataArray,
    recon_dim: Literal[2, 3],
    settings: Settings = None,
    device: str | torch.device | None = None,
) -> xr.Dataset:
    """Compute phase transfer function.

    Parameters
    ----------
    czyx_data : xr.DataArray
        Input CZYX data array (shape is used to determine ZYX dimensions).
    recon_dim : {2, 3}
        Reconstruction dimensionality.
    settings : Settings, optional
        Phase reconstruction settings. Uses defaults if None.
    device : str, torch.device, or None
        Compute device. None = CPU, "auto" = best available.

    Returns
    -------
    xr.Dataset
        For 2D: contains ``singular_system_U``, ``singular_system_S``,
        ``singular_system_Vh``.
        For 3D: contains ``real_potential_transfer_function``,
        ``imaginary_potential_transfer_function``.
    """
    if settings is None:
        settings = Settings()
    device = resolve_device(device)

    zyx_shape = czyx_data.shape[1:]  # CZYX -> ZYX
    s = settings.transfer_function.resolve_floats()

    if recon_dim == 2:
        z_position_list = torch.tensor(
            _position_list_from_shape_scale_offset(
                shape=zyx_shape[0],
                scale=s.z_pixel_size,
                offset=s.z_focus_offset,
            ),
            dtype=torch.float32,
            device=device,
        )

        absorption_tf, phase_tf = isotropic_thin_3d.calculate_transfer_function(
            yx_shape=[zyx_shape[1], zyx_shape[2]],
            yx_pixel_size=s.yx_pixel_size,
            z_position_list=z_position_list,
            wavelength_illumination=s.wavelength_illumination,
            index_of_refraction_media=s.index_of_refraction_media,
            numerical_aperture_illumination=s.numerical_aperture_illumination,
            numerical_aperture_detection=s.numerical_aperture_detection,
            invert_phase_contrast=s.invert_phase_contrast,
            tilt_angle_zenith=s.tilt_angle_zenith,
            tilt_angle_azimuth=s.tilt_angle_azimuth,
            zernike_coefficients=s.fixed_zernike_coefficients(),
        )
        U, S, Vh = isotropic_thin_3d.calculate_singular_system(absorption_tf, phase_tf)

        return xr.Dataset(
            {
                "singular_system_U": _named_dataarray(U.cpu().numpy(), "singular_system_U"),
                "singular_system_S": _named_dataarray(S.cpu().numpy(), "singular_system_S"),
                "singular_system_Vh": _named_dataarray(Vh.cpu().numpy(), "singular_system_Vh"),
            }
        )

    elif recon_dim == 3:
        real_tf, imag_tf = phase_thick_3d.calculate_transfer_function(
            zyx_shape=zyx_shape,
            yx_pixel_size=s.yx_pixel_size,
            z_pixel_size=s.z_pixel_size,
            wavelength_illumination=s.wavelength_illumination,
            z_padding=s.z_padding,
            index_of_refraction_media=s.index_of_refraction_media,
            numerical_aperture_illumination=s.numerical_aperture_illumination,
            numerical_aperture_detection=s.numerical_aperture_detection,
            invert_phase_contrast=s.invert_phase_contrast,
            tilt_angle_zenith=s.tilt_angle_zenith,
            tilt_angle_azimuth=s.tilt_angle_azimuth,
            zernike_coefficients=s.fixed_zernike_coefficients(),
        )

        return xr.Dataset(
            {
                "real_potential_transfer_function": _named_dataarray(
                    real_tf.cpu().numpy(),
                    "real_potential_transfer_function",
                ),
                "imaginary_potential_transfer_function": _named_dataarray(
                    imag_tf.cpu().numpy(),
                    "imaginary_potential_transfer_function",
                ),
            }
        )


def apply_inverse_transfer_function(
    czyx_data: xr.DataArray | list[xr.DataArray],
    transfer_function: xr.Dataset | Mapping[str, torch.Tensor],
    recon_dim: Literal[2, 3],
    settings: Settings = None,
    device: str | torch.device | None = None,
) -> xr.DataArray | list[xr.DataArray]:
    """Reconstruct phase from brightfield data.

    Parameters
    ----------
    czyx_data : xr.DataArray or list[xr.DataArray]
        Input CZYX brightfield data. When a list is provided, tiles are
        stacked into a batch for efficient processing and the result
        is returned as a list of xr.DataArrays.
    transfer_function : xr.Dataset or Mapping[str, torch.Tensor]
        Transfer function from ``compute_transfer_function``, or a mapping
        of the same variable names to tensors, which are used without
        copying.
    recon_dim : {2, 3}
        Reconstruction dimensionality.
    settings : Settings, optional
        Phase reconstruction settings. Uses defaults if None.
    device : str, torch.device, or None
        Compute device. None = CPU, "auto" = best available.

    Returns
    -------
    xr.DataArray or list[xr.DataArray]
        CZYX array(s) with a single Phase channel.
    """
    if settings is None:
        settings = Settings()
    device = resolve_device(device)

    # Normalize input: list -> (B,Z,Y,X), single -> (Z,Y,X)
    is_list = isinstance(czyx_data, list)

    # Fast precomputed half-plane / streaming phase filter path for 2D phase
    if recon_dim == 2 and isinstance(transfer_function, Mapping) and "f_phase" in transfer_function:
        f_phase = transfer_function["f_phase"].to(device)
        half_plane = bool(transfer_function.get("half_plane", transfer_function.get("even_yx", False)))
        data_list = czyx_data if is_list else [czyx_data]
        with torch.no_grad():
            outputs = [
                isotropic_thin_3d.apply_phase_filter_streaming(d.values[0], f_phase, half_plane)
                for d in data_list
            ]
        ch = _output_channel_names(recon_phase=True, recon_dim=2)
        if is_list:
            return [_wrap_output_tensor(out, ch, d, True) for out, d in zip(outputs, data_list)]
        return _wrap_output_tensor(outputs[0], ch, czyx_data, True)

    if is_list:
        data_list = czyx_data
        zyx_tensor = torch.stack(
            [torch.tensor(d.values[0], dtype=torch.float32, device=device) for d in data_list]
        )  # (B, Z, Y, X)
    else:
        zyx_tensor = torch.tensor(czyx_data.values[0], dtype=torch.float32, device=device)  # (Z, Y, X)

    # Single model call — handles both (Z,Y,X) and (B,Z,Y,X)
    # [phase only, 2]
    if recon_dim == 2:
        U, S, Vh = _to_singular_system(transfer_function)
        taper_w = None
        if settings.apply_inverse.rim_taper > 0.0:
            s_tf = settings.transfer_function.resolve_floats()
            wotf_cut = (s_tf.numerical_aperture_detection + s_tf.numerical_aperture_illumination) / (
                s_tf.wavelength_illumination
            )
            taper_w = sampling.rim_taper_weights(
                (int(S.shape[-2]), int(S.shape[-1])),
                s_tf.yx_pixel_size,
                wotf_cut,
                settings.apply_inverse.rim_taper,
                rfft=False,
                device=device,
            )
        _, output = isotropic_thin_3d.apply_inverse_transfer_function(
            zyx_tensor,
            (U.to(device), S.to(device), Vh.to(device)),
            taper_weights=taper_w,
            phase_only=True,
            **settings.apply_inverse.to_model_kwargs(),
        )
    # [phase only, 3]
    elif recon_dim == 3:
        output = phase_thick_3d.apply_inverse_transfer_function(
            zyx_tensor,
            _to_tensor(transfer_function, "real_potential_transfer_function").to(device),
            _to_tensor(transfer_function, "imaginary_potential_transfer_function").to(device),
            z_padding=settings.transfer_function.z_padding,
            **settings.apply_inverse.to_model_kwargs(),
        )

    # Wrap output tensor(s) back into xr.DataArray(s)
    ch = _output_channel_names(recon_phase=True, recon_dim=recon_dim)
    sz = recon_dim == 2
    if is_list:
        return [_wrap_output_tensor(output[i], ch, data_list[i], sz) for i in range(len(data_list))]
    return _wrap_output_tensor(output, ch, czyx_data, sz)


def reconstruct(
    czyx_data: xr.DataArray,
    recon_dim: Literal[2, 3],
    settings: Settings = None,
    device: str | torch.device | None = None,
    *,
    auto_z_focus_offset: bool = False,
    z_focus_search_slices: float = 3.0,
) -> xr.DataArray:
    """Reconstruct phase from brightfield data.

    For 2D Tikhonov reconstruction, uses the fast closed-form 2x2 Hermitian
    Gram + half-plane ``rfft2`` streaming path (zero SVDs, bounded VRAM).
    For 3D (or non-Tikhonov), chains ``compute_transfer_function`` and
    ``apply_inverse_transfer_function``.

    Parameters
    ----------
    czyx_data : xr.DataArray
        Input CZYX brightfield data.
    recon_dim : {2, 3}
        Reconstruction dimensionality.
    settings : Settings, optional
        Phase reconstruction settings. Uses defaults if None.
    device : str, torch.device, or None
        Compute device. None = CPU, "auto" = best available.
    auto_z_focus_offset : bool, optional
        For 2D phase, automatically estimate per-FOV ``z_focus_offset`` via
        outlier-masked multi-tile Tenengrad search before reconstructing.
    z_focus_search_slices : float, optional
        Half-range in slices for ``auto_z_focus_offset``, by default 3.0.

    Returns
    -------
    xr.DataArray
        CZYX array with a single Phase channel.
    """
    if settings is None:
        settings = Settings()

    if recon_dim == 2 and settings.apply_inverse.reconstruction_algorithm == "Tikhonov":
        s = settings.transfer_function.resolve_floats()
        zyx = czyx_data.values[0]
        recon = FastPhase2DReconstructor(
            zyx_shape=zyx.shape,
            yx_pixel_size=s.yx_pixel_size,
            z_pixel_size=s.z_pixel_size,
            wavelength_illumination=s.wavelength_illumination,
            index_of_refraction_media=s.index_of_refraction_media,
            numerical_aperture_illumination=s.numerical_aperture_illumination,
            numerical_aperture_detection=s.numerical_aperture_detection,
            z_focus_offset=s.z_focus_offset,
            invert_phase_contrast=s.invert_phase_contrast,
            regularization_strength=settings.apply_inverse.regularization_strength,
            rim_taper=settings.apply_inverse.rim_taper,
            apodization_rolloff=settings.apply_inverse.apodization_rolloff,
            tilt_angle_zenith=s.tilt_angle_zenith,
            tilt_angle_azimuth=s.tilt_angle_azimuth,
            zernike_coefficients=s.fixed_zernike_coefficients(),
            auto_z_focus_offset=auto_z_focus_offset,
            z_focus_search_slices=z_focus_search_slices,
            device=device,
        )
        phase_yx = recon.reconstruct(zyx)
        ch = _output_channel_names(recon_phase=True, recon_dim=2)
        return _wrap_output_tensor(phase_yx, ch, czyx_data, singleton_z=True)

    tf = compute_transfer_function(czyx_data, recon_dim, settings, device=device)
    return apply_inverse_transfer_function(czyx_data, tf, recon_dim, settings, device=device)


def optimize(
    czyx_data: xr.DataArray | list[xr.DataArray],
    recon_dim: Literal[2, 3] = 2,
    settings: Settings = None,
    max_iterations: int = 10,
    method: str = "adam",
    convergence_tol: float | None = None,
    convergence_patience: int | None = 5,
    use_gradients: bool | None = None,
    grid_points: int = 7,
    loss_settings=None,
    log_dir: str | None = None,
    log_images: bool = False,
    device: str | torch.device | None = None,
    *,
    loss_mask=None,
    parameter_bounds: dict[str, tuple[float, float]] | None = None,
    log_regularization_lr: float = 0.0,
) -> tuple[Settings, xr.DataArray | list[xr.DataArray]]:
    """Optimize reconstruction parameters.

    Parameters
    ----------
    czyx_data : xr.DataArray
        CZYX brightfield data, or equal-sized CZYX fields sharing one pupil.
    loss_mask : array-like, optional
        Boolean YX or per-field BYX mask for alternating-slice correlation.
    parameter_bounds : dict, optional
        Projected Adam bounds by parameter name. Bounds on log_regularization
        use natural log units.
    log_regularization_lr : float
        Positive to learn log regularization alongside the optical parameters.
    recon_dim : {2, 3}
        Reconstruction dimensionality.
    settings : Settings
        Phase settings. Fields with ``lr > 0`` will be optimized.
    max_iterations : int
        Maximum optimizer steps (ignored by grid_search).
    method : str
        Optimizer method: "adam", "lbfgs", "nelder_mead", "grid_search".
    convergence_tol : float, optional
        Stop early if loss does not improve by at least this amount.
    convergence_patience : int, optional
        Iterations without improvement before early stopping.
    use_gradients : bool, optional
        Whether to compute gradients. Auto-detected from method if None.
    grid_points : int
        Number of grid points per parameter (grid_search only).
    loss_settings : LossSettings, optional
        Loss function configuration. Defaults to MidbandPowerLossSettings.
    log_dir : str, optional
        TensorBoard log directory. None = no logging.
    log_images : bool
        If True, log reconstruction images to TensorBoard each iteration.
    device : str, torch.device, or None
        Compute device. None = CPU, "auto" = best available.

    Returns
    -------
    tuple[Settings, xr.DataArray]
        Updated settings with optimized values, and the final reconstruction.
    """
    if settings is None:
        settings = Settings()
    device = resolve_device(device)

    opt_params, _ = extract_optimizable_params(settings.transfer_function)

    if not np.isfinite(log_regularization_lr) or log_regularization_lr < 0:
        raise ValueError("log_regularization_lr must be nonnegative")
    if log_regularization_lr:
        eta = settings.apply_inverse.regularization_strength
        if eta <= 0:
            raise ValueError("Learning log regularization requires a positive initial value")
        opt_params["log_regularization"] = (float(np.log(eta)), log_regularization_lr)

    multiple = isinstance(czyx_data, list)
    fields = czyx_data if multiple else [czyx_data]
    if not fields or any(
        f.dims != ("c", "z", "y", "x") or f.shape[0] != 1 or f.shape != fields[0].shape for f in fields
    ):
        raise ValueError("Expected equal-sized single-channel CZYX fields")
    alternating = isinstance(loss_settings, AlternatingSliceCorrelationLossSettings)
    if alternating and (recon_dim != 2 or fields[0].shape[1] < 3):
        raise ValueError("Alternating-slice correlation requires 2D phase and at least three z planes")

    def final_reconstruct(config):
        if not multiple:
            return reconstruct(fields[0], recon_dim=recon_dim, settings=config, device=device)
        tf = compute_transfer_function(fields[0], recon_dim, config, device)
        return apply_inverse_transfer_function(fields, tf, recon_dim, config, device)

    if not opt_params:
        return settings, final_reconstruct(settings)
    logger = TensorBoardLogger(log_dir) if log_dir else NullLogger()
    s = settings.transfer_function.resolve_floats()
    volumes = [torch.as_tensor(f.values[0], dtype=torch.float32, device=device) for f in fields]
    zyx_data = torch.stack(volumes) if multiple else volumes[0]
    Z, *yx_shape = zyx_data.shape[-3:]

    # Soft pupil cutoff for smooth gradients during optimization.
    # The final reconstruction (after optimize returns) uses the default 1e4.
    optim_steepness = 100.0

    # When both polar tilt angles are optimizable and no explicit polar bounds
    # were supplied, optimize smoothly in Cartesian (tilt_x, tilt_y) to avoid
    # the (0, 0) polar gradient zero and 0/2pi azimuth wrap discontinuity.
    polar_keys = ("tilt_angle_zenith", "tilt_angle_azimuth")
    bounds_keys = set(parameter_bounds.keys()) if parameter_bounds else set()
    use_cartesian_tilt = (
        all(k in opt_params for k in polar_keys)
        and not any(k in bounds_keys for k in polar_keys)
        and method in ("adam", "nadam", "lbfgs", "nelder_mead")
    )
    if use_cartesian_tilt:
        z0, lr_z = opt_params.pop("tilt_angle_zenith")
        a0, _ = opt_params.pop("tilt_angle_azimuth")
        seed_x = float(z0) * math.cos(float(a0))
        seed_y = float(z0) * math.sin(float(a0))
        if math.hypot(seed_x, seed_y) < 1e-4:
            seed_x += min(1e-3, 0.1 * lr_z)
            seed_y += min(0.5e-3, 0.05 * lr_z)
        opt_params["tilt_x"] = (seed_x, lr_z)
        opt_params["tilt_y"] = (seed_y, lr_z)

    # Pre-allocate z index tensor on device (avoids GPU sync per iteration)
    z_indices = -torch.arange(Z, device=device) + (Z // 2)

    # Zernike field names for resolving tensor params
    zernike_field_names = s.zernike_field_names
    zernike_defaults = s.get_zernike_coefficients()

    def reconstruct_fn(data, **tensor_params):
        na_ill = tensor_params.get("numerical_aperture_illumination", s.numerical_aperture_illumination)
        na_det = tensor_params.get("numerical_aperture_detection", s.numerical_aperture_detection)
        z_offset = tensor_params.get("z_focus_offset", s.z_focus_offset)
        if use_cartesian_tilt:
            tx = tensor_params["tilt_x"]
            ty = tensor_params["tilt_y"]
            tilt_zenith = torch.sqrt(tx * tx + ty * ty + 1e-16)
            tilt_azimuth = torch.atan2(ty, tx)
        else:
            tilt_zenith = tensor_params.get("tilt_angle_zenith", s.tilt_angle_zenith)
            tilt_azimuth = tensor_params.get("tilt_angle_azimuth", s.tilt_angle_azimuth)

        # Collect Zernike coefficients from tensor_params or defaults
        zernike_coeffs = [
            tensor_params.get(name, default) for name, default in zip(zernike_field_names, zernike_defaults)
        ]
        # Only pass zernike if any are non-zero or optimizable
        has_zernike = any(not (isinstance(c, (int, float)) and c == 0) for c in zernike_coeffs)
        zernike_arg = zernike_coeffs if has_zernike else None

        log_eta = tensor_params.get("log_regularization")
        eta = settings.apply_inverse.regularization_strength if log_eta is None else torch.exp(log_eta)
        if recon_dim == 2:
            z_positions = (z_indices + z_offset) * s.z_pixel_size
            model_kwargs = dict(
                yx_pixel_size=s.yx_pixel_size,
                wavelength_illumination=s.wavelength_illumination,
                index_of_refraction_media=s.index_of_refraction_media,
                numerical_aperture_illumination=na_ill,
                numerical_aperture_detection=na_det,
                invert_phase_contrast=s.invert_phase_contrast,
                regularization_strength=eta,
                tilt_angle_zenith=tilt_zenith,
                tilt_angle_azimuth=tilt_azimuth,
                pupil_steepness=optim_steepness,
                apodization_rolloff=settings.apply_inverse.apodization_rolloff,
                rim_taper=settings.apply_inverse.rim_taper,
                zernike_coefficients=zernike_arg,
                phase_only=True,
            )
            if alternating:
                # Index the physical positions before splitting; re-centering
                # the two stacks separately changes the defocus of one half.
                halves = [
                    isotropic_thin_3d.reconstruct(
                        data[..., parity::2, :, :], z_position_list=z_positions[parity::2], **model_kwargs
                    )[1]
                    for parity in (0, 1)
                ]
                return torch.stack(halves, dim=-3)
            return isotropic_thin_3d.reconstruct(data, z_position_list=z_positions, **model_kwargs)[1]
        else:
            return phase_thick_3d.reconstruct(
                data,
                yx_pixel_size=s.yx_pixel_size,
                z_pixel_size=s.z_pixel_size,
                wavelength_illumination=s.wavelength_illumination,
                z_padding=s.z_padding,
                index_of_refraction_media=s.index_of_refraction_media,
                numerical_aperture_illumination=na_ill,
                numerical_aperture_detection=na_det,
                invert_phase_contrast=s.invert_phase_contrast,
                regularization_strength=eta,
                tilt_angle_zenith=tilt_zenith,
                tilt_angle_azimuth=tilt_azimuth,
                pupil_steepness=optim_steepness,
                zernike_coefficients=zernike_arg,
            )

    if loss_settings is None:
        loss_settings = MidbandPowerLossSettings()
    elif isinstance(loss_settings, NormalizedTenengradLossSettings) and loss_settings.dz_um is None:
        loss_settings = loss_settings.model_copy(
            update={"dz_um": float(s.z_pixel_size) / max(float(s.index_of_refraction_media), 1.0)}
        )

    loss_fn = build_loss_fn(
        loss_settings,
        NA_det=s.numerical_aperture_detection,
        wavelength=s.wavelength_illumination,
        pixel_size=s.yx_pixel_size,
        NA_ill=s.numerical_aperture_illumination,
        mask=loss_mask,
    )

    if multiple and not alternating:
        image_loss = loss_fn

        def loss_fn(recon):
            return torch.stack([image_loss(image) for image in recon]).mean()

    def log_extras(step, lgr, param_tensors):
        if not log_images:
            return
        if use_cartesian_tilt:
            tx = param_tensors["tilt_x"]
            ty = param_tensors["tilt_y"]
            tilt_z = torch.sqrt(tx * tx + ty * ty + 1e-16)
            tilt_a = torch.atan2(ty, tx)
        else:
            tilt_z = param_tensors.get("tilt_angle_zenith", s.tilt_angle_zenith)
            tilt_a = param_tensors.get("tilt_angle_azimuth", s.tilt_angle_azimuth)
        na_ill_t = param_tensors.get("numerical_aperture_illumination", s.numerical_aperture_illumination)
        fyy, fxx = util.generate_frequencies(yx_shape, s.yx_pixel_size)
        pupil = optics.generate_tilted_pupil(
            fxx,
            fyy,
            na_ill_t,
            s.wavelength_illumination,
            s.index_of_refraction_media,
            tilt_z,
            tilt_a,
        )
        lgr.log_image("illumination_pupil", torch.fft.fftshift(pupil).detach(), step)

    optim_kwargs = dict(
        max_iterations=max_iterations,
        method=method,
        use_gradients=use_gradients,
        grid_points=grid_points,
        log_images=log_images,
        log_extras_fn=log_extras,
    )
    if convergence_tol is not None:
        optim_kwargs["convergence_tol"] = convergence_tol
    if convergence_patience is not None:
        optim_kwargs["convergence_patience"] = convergence_patience

    result = optimize_reconstruction(
        data=zyx_data,
        reconstruct_fn=reconstruct_fn,
        loss_fn=loss_fn,
        optimizable_params=opt_params,
        logger=logger,
        shared_parameters=multiple,
        parameter_bounds=parameter_bounds,
        **optim_kwargs,
    )

    if alternating and not result.loss_history:
        raise RuntimeError("No alternating-slice objective evaluation succeeded")

    # Build updated settings
    new_tf_dict = settings.transfer_function.model_dump()
    for dotted_name, value in result.optimized_values.items():
        if dotted_name in ("log_regularization", "tilt_x", "tilt_y"):
            continue
        field_name = dotted_name.split(".")[-1]
        new_tf_dict[field_name] = value

    if use_cartesian_tilt:
        tx_val = float(result.optimized_values["tilt_x"])
        ty_val = float(result.optimized_values["tilt_y"])
        zenith_val = min(math.pi / 2, math.hypot(tx_val, ty_val))
        azimuth_val = (math.atan2(ty_val, tx_val) % math.tau) if zenith_val > 1e-9 else 0.0
        new_tf_dict["tilt_angle_zenith"] = zenith_val
        new_tf_dict["tilt_angle_azimuth"] = azimuth_val

    inverse = settings.apply_inverse
    if log_regularization_lr:
        inverse = inverse.model_copy(
            update={"regularization_strength": float(np.exp(result.optimized_values["log_regularization"]))}
        )
    new_settings = Settings(
        transfer_function=TransferFunctionSettings(**new_tf_dict),
        apply_inverse=inverse,
    )

    final_recon = final_reconstruct(new_settings)
    return new_settings, final_recon
