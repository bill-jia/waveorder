# Auto-tuning reconstruction parameters

Reconstruction quality depends on optical parameters that are often known only approximately: the exact focal plane of a defocus stack, the true illumination tilt of a condenser, the effective NA of an objective. `waveorder` can estimate these directly from your data by treating the reconstruction as a differentiable function of its parameters and maximizing an image-quality metric.

This is the "auto-tuning" workflow described in the [`waveorder` paper](https://arxiv.org/abs/2412.09775). It is implemented in `waveorder/optim/`.

## When to use it

Auto-tuning is useful when:

- You have a through-focus (defocus) stack and the true focal plane is unknown or drifts between positions.
- Your illumination is tilted or asymmetric — for example, tiles at the periphery of a large field of view see oblique illumination, while central tiles see on-axis illumination.
- Nominal parameters produce blurred or contrast-inverted reconstructions.

It is *not* a replacement for calibration of well-known quantities. Pixel sizes, wavelengths, and refractive indices should be measured, not tuned.

## What can be tuned

Any tunable field accepts either a plain number (fixed) or an `init`/`lr` pair (optimized). A learning rate of `0` also means fixed.

| Reconstruction | `reconstruction_dimension: 2` | `reconstruction_dimension: 3` |
|---|---|---|
| `phase` | `z_focus_offset`, `tilt_angle_zenith`, `tilt_angle_azimuth`, `numerical_aperture_detection`, `numerical_aperture_illumination` | `tilt_angle_zenith`, `tilt_angle_azimuth`, `numerical_aperture_detection`, `numerical_aperture_illumination` |
| `fluorescence` | `z_focus_offset`, `numerical_aperture_detection` | `numerical_aperture_detection` |
| `birefringence` | not supported | not supported |

`z_focus_offset` applies only to 2D reconstructions, where it selects the plane being reconstructed from the defocus stack. A 3D reconstruction recovers the whole volume, so the parameter has no effect there — see the caveat on silently ignored parameters below.

## Workflow 1: configuration file (CLI)

There is no separate optimization command. Auto-tuning is triggered by the contents of your configuration file: if any parameter is written as an `init`/`lr` mapping, `waveorder reconstruct` runs an optimization pass before the standard reconstruction.

Start from a working configuration and replace the parameters you want tuned:

```yaml
input_channel_names: [Brightfield]
time_indices: all
reconstruction_dimension: 2
device: null
phase:
  transfer_function:
    wavelength_illumination: 0.532
    yx_pixel_size: 0.1
    z_pixel_size: 0.25
    index_of_refraction_media: 1.3
    numerical_aperture_detection: 1.2      # fixed
    numerical_aperture_illumination: 0.9   # fixed
    z_focus_offset:                        # tuned
      init: 0
      lr: 0.01
    tilt_angle_zenith:                     # tuned
      init: 0
      lr: 0.005
    tilt_angle_azimuth:                    # tuned
      init: 0
      lr: 0.001
    invert_phase_contrast: false
  apply_inverse:
    reconstruction_algorithm: Tikhonov
    regularization_strength: 0.01
optimization:
  max_iterations: 100
  method: adam
  loss:
    type: midband_power
    midband_fractions: [0.125, 0.25]
  log_dir: ./runs/phase_optim
```

Then reconstruct as usual:

```
waveorder reconstruct `
    -i ./data.zarr/*/*/* `
    -c ./config.yml `
    -o ./reconstruction.zarr
```

What happens:

1. The optimization runs on the **first position and first time index only**.
2. The tuned values are written to `config_optimized.yml`, next to your original configuration.
3. The rest of the pipeline (`compute-tf`, then `apply-inv-tf`) runs from that optimized configuration, applying one set of parameters to every position.

The `optimization:` block is optional; omitting it uses the defaults (10 iterations, Adam, midband power loss, no logging). A complete example lives in `examples/optimization/phase_2d_optimized.yml`.

Because the optimized configuration has a new filename, the intermediate transfer function is also written under a new name (`transfer_function_config_optimized.zarr`).

## Workflow 2: Python API

Use `phase.optimize` or `fluorescence.optimize` when you want to tune interactively, inspect the resulting reconstruction, or tune each position separately. Both return `(optimized_settings, reconstruction)`.

```python
from waveorder.api import phase
from waveorder.optim import OptimizableFloat
from waveorder.optim.losses import MidbandPowerLossSettings

settings = phase.Settings(
    transfer_function=phase.TransferFunctionSettings(
        wavelength_illumination=0.532,
        yx_pixel_size=0.1,
        z_pixel_size=0.25,
        z_focus_offset=OptimizableFloat(init=0, lr=0.01),
        tilt_angle_zenith=OptimizableFloat(init=0, lr=0.005),
        tilt_angle_azimuth=OptimizableFloat(init=0, lr=0.001),
    )
)

optimized_settings, recon = phase.optimize(
    czyx_data,                    # CZYX xr.DataArray, single channel
    recon_dim=2,
    settings=settings,
    max_iterations=100,
    method="adam",
    loss_settings=MidbandPowerLossSettings(midband_fractions=[0.125, 0.25]),
    log_dir="./runs/my_run",
    log_images=True,
)

print(optimized_settings.transfer_function.z_focus_offset)
```

The input is a `CZYX` `xr.DataArray` containing a single channel:

```python
import xarray as xr

data = xr.DataArray(zyx_array[None], dims=("c", "z", "y", "x"))
```

`optimized_settings` is an ordinary `Settings` object with plain floats, so it can be reused directly in `phase.reconstruct` or serialized to a configuration file.

Runnable scripts: `examples/optimization/optimize_phase_2d.py` and `examples/optimization/optimize_fluorescence_2d.py`.

## Choosing a loss

All losses measure image quality and are negated internally so the optimizer minimizes them. They are normalized to be tile-size invariant, and 3D reconstructions are scored per-slice and averaged.

| `type` | Behavior |
|---|---|
| `midband_power` | Maximizes power in an annulus of spatial frequencies, given as fractions of the cutoff `2 * NA_det / wavelength`. The default and a general-purpose starting point for fixed regularization. |
| `weighted_midband_power` | Scale- and offset-invariant rational spectral power ratio (`Hann`-windowed) with steep `t^3.8` upper-passband detail weighting, tempered ultra-low drift (`0.018×`) in the denominator, and a `1.80×` WOTF-rim noise penalty. Recommended for 2D phase when jointly tuning `regularization_strength` or paired with `rim_taper`. Set `for_focus: true` for smoother (`0.25 + 0.75 * t^1.5`) defocus sweeps. |
| `alternating_slice_correlation` | Maximizes Pearson correlation between 2D phase reconstructions from even and odd Z-planes (optionally bandpass-filtered via `band_cycles_per_um` and spatially masked via `loss_mask`). |
| `laplacian_variance` | Classic autofocus metric. Smooth landscape for defocus parameters. |
| `total_variation` | Real-space edge sharpness; complements the frequency-domain metrics. |
| `normalized_variance` | Contrast relative to brightness, `var / mean²`. |
| `spectral_flatness` | Rewards evenly distributed midband power. |

For `midband_power`, `weighted_midband_power`, and `spectral_flatness`, `midband_fractions: [inner, outer]` selects the frequency band. The default `[0.125, 0.25]` targets cellular feature sizes while avoiding low-frequency background variation and high-frequency noise. Widen the band for finer structures, narrow it if background gradients dominate.

When tuning `regularization_strength` (via `log_regularization_lr > 0` in `phase.optimize`), prefer `weighted_midband_power` over unweighted `midband_power`: because 2D phase WOTF singular values vanish as `f_r² → 0`, unweighted midband ratios can increase monotonically with regularization (crushing cell-body contrast) or decrease monotonically without scale normalization. Pair `weighted_midband_power` with `rim_taper=0.16` on `phase.ApplyInverseSettings` so the optimizer sees the same rim-apodized reconstruction produced at inference time.

## Multi-decade 2D phase regularization sweep

For a fast, initialization-independent regularization pick on 2D phase stacks, use `select_regularization_2d` (in `waveorder.optim`):

```python
from waveorder.optim import select_regularization_2d

result = select_regularization_2d(
    zyx_stack,
    yx_pixel_size=0.2089,
    z_pixel_size=1.031 * 1.333,
    wavelength_illumination=0.532,
    index_of_refraction_media=1.333,
    numerical_aperture_illumination=0.65,
    numerical_aperture_detection=0.75,
    rim_taper=0.16,
    device="auto",
)
print(result.regularization_strength, result.transfer_function_peak_squared)
```

`select_regularization_2d` selects a high-contrast central crop, builds the WOTF and 2×2 Hermitian Gram matrix once, and evaluates a 15-point log-spaced grid anchored to the analytical peak squared phase singular value `S_phase,max²` (`[2e-4 · S_max², 0.65 · S_max²]`, built by `build_regularization_grid`) using `weighted_midband_power` and `rim_taper` — typically completing in under 100 ms on GPU and converging to the same optimum regardless of starting regularization.

To also track per-FOV focal drift in real time during multi-FOV reconstruction (without running iterative optimization per FOV), use `FastPhase2DReconstructor(..., auto_z_focus_offset=True)` — see the [reconstruction guide](reconstruction-guide.md#persistent-multi-fov-and-per-fov-auto-z-reconstruction).

## Choosing an optimizer

| `method` | Notes |
|---|---|
| `adam` | Gradient-based, the default. `lr` is the per-iteration step size in the parameter's own units. |
| `nadam` | Adam with Nesterov momentum; sometimes converges faster. |
| `lbfgs` | Gradient-based with line search. |
| `nelder_mead` | Gradient-free (SciPy). `max_iterations` caps function evaluations. |
| `grid_search` | Exhaustive sweep. `max_iterations` is ignored; each parameter gets `grid_points` values centered on `init` with spacing `lr`. Cost grows as `grid_points ** n_parameters`. |

Grid search is the most reliable way to inspect a loss landscape or to recover from a bad initialization, since it cannot be trapped in a local minimum within its range. Use it with two or three parameters at most.

Optional early stopping applies to the gradient and Nelder-Mead methods: set `convergence_tol` to the smallest loss improvement that counts as progress, and `convergence_patience` to the number of iterations without progress that ends the run.

## Setting learning rates

Learning rates are in the units of each parameter, so they are not interchangeable. The values used in the paper's optical-pooled-screen reconstructions are a reasonable starting point:

| Parameter | Learning rate | Units |
|---|---|---|
| `z_focus_offset` | 0.02 | slices per iteration |
| `tilt_angle_zenith` | 0.005 | radians per iteration |
| `tilt_angle_azimuth` | 0.001 | radians per iteration |

with 100 iterations per field of view. If a parameter oscillates or the reconstruction diverges, lower its learning rate. If it drifts steadily in one direction and never settles, raise it or increase `max_iterations`.

## Monitoring

Setting `log_dir` writes TensorBoard logs of the loss, each parameter value, and each parameter's gradient per iteration:

```
tensorboard --logdir ./runs
```

`log_images=True` (API) additionally logs the reconstruction at each iteration, plus the illumination pupil for phase reconstructions — the fastest way to see whether a tilt estimate is physically sensible.

## Caveats

**Auto-tuning does not report its own failure.** A converged optimization is not necessarily a correct one. Always inspect the loss curve and the final reconstruction.

**The loss is a sharpness proxy, not a fit to the data.** Parameters that barely affect sharpness are weakly constrained, and different parameter combinations can produce nearly identical image quality. Illumination tilt is the common case: a sign-flipped zenith angle can score about as well as the true one. Treat recovered values as parameters that improve the reconstruction, not as calibrated measurements of the instrument, unless you have validated them against a known target.

**Optimization is per-dataset, not per-position, in the CLI.** Only the first position is tuned. If your positions differ optically — different focal planes, different illumination angles across a large field — tune each one through the Python API instead.

**Parameters outside a model are silently ignored.** Marking a parameter optimizable that the chosen forward model does not use produces no error and no warning — the optimization simply runs and the value stays exactly at `init`. This affects two cases:

- `z_focus_offset` with `reconstruction_dimension: 3`, for both phase and fluorescence.
- `tilt_angle_zenith` and `tilt_angle_azimuth` for fluorescence, which inherits the fields but does not model illumination tilt.

If a tuned parameter comes back exactly equal to its initial value, this is the first thing to check.

**Birefringence is not supported.** A configuration combining optimizable parameters with a `birefringence` block raises `NotImplementedError`.

**Phase optimization uses a softened pupil and exact coupled Gram gradients.** During optimization the pupil edge is smoothed (steepness 100 rather than the default 1e4) so gradients flow across the cutoff. The final reconstruction uses the sharp pupil, so it will differ slightly from the last reconstruction seen during optimization. For 2D phase, both optimization and final reconstruction use the same closed-form 2×2 Hermitian Gram inverse (`decomposition="gram"`), keeping absorption-phase coupling consistent even under oblique illumination.

**Cartesian tilt parameterization avoids the `(0, 0)` polar singularity.** When both `tilt_angle_zenith` and `tilt_angle_azimuth` are optimizable in `phase.optimize` (without explicit polar bounds), `waveorder` optimizes smoothly in Cartesian `(tilt_x, tilt_y)` with a small off-origin seed nudge when starting near zero, preventing zero azimuth gradients at `zenith = 0`, negative zenith values, and wrap-around seams at `0°/360°`. Near `zenith ≈ 0`, azimuth is geometrically ill-defined (a tiny horizontal or vertical decentering can wrap between `0°`, `180°`, and `360°`); when your illuminator is already verified centered (`≲ 1°`), leaving tilt fixed avoids fitting crop asymmetry and speeds up optimization.

## Shift-variant aberrations

The workflow above fits one set of parameters to a whole field of view. For fields with spatially varying aberrations, `waveorder.api.shift_variant_recovery.recover_zernikes` fits per-tile Zernike coefficients against a known sparse phantom, optimizing all tiles in parallel as a batch, then Wiener-deconvolves each tile and stitches the result. See `waveorder/api/shift_variant_recovery.py`.

## Reference

| Path | Contents |
|---|---|
| `waveorder/optim/_types.py` | `OptimizableFloat` and the `init`/`lr` parsing |
| `waveorder/optim/losses.py` | Loss settings classes (`WeightedMidbandPowerLossSettings`, `MidbandPowerLossSettings`, etc.) |
| `waveorder/optim/autoreg.py` | `select_regularization`, `select_regularization_2d`, and `build_regularization_grid` |
| `waveorder/optim/optimize.py` | Optimization loops for each method |
| `waveorder/models/isotropic_thin_3d.py` | `FastPhase2DReconstructor`, `FocusOffsetBank`, `OpticalWorkspace`, and 2×2 Gram inverse |
| `waveorder/sampling.py` | `rim_taper_weights` and transverse apodization utilities |
| `waveorder/api/phase.py` | `phase.optimize`, `phase.reconstruct`, and `phase.ApplyInverseSettings` |
| `waveorder/api/fluorescence.py` | `fluorescence.optimize` |
| `waveorder/cli/reconstruct.py` | CLI integration and `_optimized.yml` output |
| `waveorder/cli/settings.py` | `OptimizationSettings` schema |
| `examples/optimization/` | Runnable scripts and an example configuration |
