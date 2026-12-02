# Automating reconstructions

`waveorder` uses a configuration-file-based command-line interface (CLI) to perform all reconstructions.

## Preparing your data

`waveorder` is compatible with OME-Zarr, a chunked next generation file format with an [open specification](https://ngff.openmicroscopy.org/0.4/). All acquisitions completed with the `waveorder` plugin will be automatically converted to `.zarr` format, and existing data can be converted using `iohub`'s `convert` utility.

Inside a `waveorder` environment, convert a Micro-Manager TIFF sequence, OME-TIFF, or pycromanager NDTiff dataset with
```
iohub convert `
    -i ./dataset/ `
    -o ./dataset.zarr
```

## How can I use `waveorder`'s CLI to perform reconstructions?
`waveorder`'s CLI is summarized in the following figure:
<img src="../_static/images/cli_structure.png" align="center">

The main command `waveorder` command is composed of two subcommands: `compute-tf` and `apply-inv-tf`.

A reconstruction can be performed with a single `reconstruct` call. For example:
```
waveorder reconstruct `
    -i ./data.zarr/*/*/* `
    -c ./config.yml `
    -o ./reconstruction.zarr
```
Equivalently, a reconstruction can be performed with a `compute-tf` call followed by an `apply-inv-tf` call. For example:
```
waveorder compute-tf `
    -i ./data.zarr/0/0/0 `
    -c ./config.yml `
    -o ./tf.zarr

waveorder apply-inv-tf
    -i ./data.zarr/*/*/* `
    -t ./tf.zarr `
    -c ./config.yml `
    -o ./reconstruction.zarr
```
Computing the transfer function is typically the most expensive part of the reconstruction, so saving a transfer function then applying it to many datasets can save time.

## Tiled reconstruction

`waveorder tile-stitch` reconstructs a position in overlapping tiles and blends them back into one volume, so each tile's transfer function is the size of a tile rather than the whole field. Its config has `tile` and `blend` sections, and the usual reconstruction settings go under `recon`. [`tile_stitch_phase_3d.sh`](../examples/cli/tile_stitch_phase_3d.sh) simulates a phase dataset and reconstructs it with [`configs/tile-stitch_phase_3d.yml`](../examples/cli/configs/tile-stitch_phase_3d.yml).

A 3D reconstruction has to list `z` in `tile.tile_size`, because the transfer function takes its shape from `tile_size`. Set it to the full depth to tile only in Y and X. `tile-stitch` reconstructs one timepoint per run, and `--device` overrides `recon.device`. To spread tiles across workers, see [biahub](https://github.com/czbiohub-sf/biahub).

## Input options

The input `-i` flag always accepts a list of inputs, either explicitly e.g. `-i ./data.zarr/A/1/0 ./data.zarr/A/2/0` or through wildcards `-i ./data.zarr/*/*/*`. The positions in a high-content screening `.zarr` store are organized into `/row/col/fov` folders, so `./input.zarr/*/*/*` creates a list of all positions in a dataset.

The `waveorder compute-tf` command accepts a list of inputs, but it only computes the transfer function for the first position in the list. The `apply-inv-tf` command accepts a list of inputs and applies the same transfer function to all of the inputs, which requires that all positions contain arrays with matching TCZYX shapes.

## Transfer function precision

Transfer functions are stored as `float32` by default. Set `transfer_function_dtype: float16` to store them as `float16`, which halves the bytes before compression. Complex arrays are stored as interleaved (real, imaginary) pairs along X, and `apply-inv-tf` and `waveorder view` convert them back to `complex64` when they load them, so the reconstruction itself still runs in single precision. `compute-tf` stops with an error if a value exceeds float16's maximum of 65504.

## 2D phase reconstruction: speed, VRAM, and grid suppression

### Suppressing WOTF-rim woven and diagonal grids (`rim_taper`)

For 2D brightfield phase inversion, Tikhonov regularization `S / (S² + λ)` reaches its maximum noise amplification `1 / (2√λ)` in a thin ring near the coherent WOTF cutoff `f_WOTF = (NA_det + NA_ill) / λ`, right before dropping abruptly to zero:

- When `f_WOTF ≤ f_Nyquist`, beating of this amplified ring against the camera pixel lattice creates a ~2-pixel woven plaid pattern in empty background regions.
- When `f_WOTF > f_Nyquist`, the ring is clipped along the horizontal and vertical axes but survives in the four ±45° corners of the FFT box, producing a diagonal cross-hatch pattern.

Raising scalar `regularization_strength` blurs sub-micron biological detail long before removing this ring. Instead, set `rim_taper` under `phase.apply_inverse` (default `0.0`; `0.16` recommended for high-NA 2D phase):

```yaml
phase:
  apply_inverse:
    reconstruction_algorithm: Tikhonov
    regularization_strength: 0.002
    rim_taper: 0.16
```

`rim_taper` applies an isotropic raised-cosine roll-off over only the outermost fraction of `min(f_WOTF, f_Nyquist)` (computed by `waveorder.sampling.rim_taper_weights`), removing both woven and ±45° diagonal grid artifacts while leaving passband biological features untouched. Unlike `apodization_rolloff` (a separable Nyquist-edge window), `rim_taper` is radial and anchored to the optical WOTF cutoff when `f_WOTF < f_Nyquist`.

### Fast, low-VRAM 2D phase engine

2D Tikhonov phase reconstruction (`waveorder.api.phase.reconstruct(..., recon_dim=2)` and `waveorder.models.isotropic_thin_3d.reconstruct`) uses four optimizations that match full SVD Tikhonov to single-precision machine accuracy (`≤ 1e-6` relative L2 error):

- **3-FFT conjugate WOTF construction:** computes `H2` from `H1` via exact 2D DFT conjugate reflection (`H2[y, x] = conj(H1[-y mod M, -x mod N])`), cutting oversampled 2D FFTs by 25%.
- **Closed-form 2×2 Hermitian Gram inversion (`decomposition="gram"`, default for `"auto"`):** forms the exact Tikhonov inverse `(H H^H + λI)⁻¹ H` directly from the 2×2 Gram sums with zero `cuSOLVER` SVDs and full PyTorch autograd compatibility.
- **Pre-folded half-plane `rfft2` filter:** stores only the phase row on the half-plane `(Z, Y, X // 2 + 1)` with exact Hermitian Nyquist-row/column folding and fused `rim_taper`.
- **Z-chunked streaming:** transforms and contracts Z-planes in bounded chunks (supporting native `uint16` host-to-GPU upload), preventing cuFFT workspace blowup on large or prime-factored frames (e.g. `4168 × 4168`).

### Persistent multi-FOV and per-FOV auto-Z reconstruction

When reconstructing many fields of view with identical optics in Python, instantiate `waveorder.api.phase.FastPhase2DReconstructor` once to keep the folded phase filter resident on GPU and avoid rebuilding it per FOV:

```python
from waveorder.api import phase

# Fixed-Z mode: precomputes the folded half-plane GPU filter once
recon = phase.FastPhase2DReconstructor(
    zyx_shape=(11, 4168, 4168),
    yx_pixel_size=0.2089,
    z_pixel_size=1.031 * 1.333,
    wavelength_illumination=0.532,
    index_of_refraction_media=1.333,
    numerical_aperture_illumination=0.65,
    numerical_aperture_detection=0.75,
    regularization_strength=0.002,
    rim_taper=0.16,
    device="auto",
)

for zyx_uint16 in fov_stacks:
    phase_yx = recon.reconstruct(zyx_uint16)  # float32 (Y, X) tensor
```

If sample focus drifts between FOVs, enable `auto_z_focus_offset=True` (either on `FastPhase2DReconstructor` or via `phase.reconstruct(..., recon_dim=2, auto_z_focus_offset=True)`):

```python
auto_recon = phase.FastPhase2DReconstructor(
    zyx_shape=(11, 4168, 4168),
    yx_pixel_size=0.2089,
    z_pixel_size=1.031 * 1.333,
    wavelength_illumination=0.532,
    index_of_refraction_media=1.333,
    numerical_aperture_illumination=0.65,
    numerical_aperture_detection=0.75,
    regularization_strength=0.002,
    rim_taper=0.16,
    auto_z_focus_offset=True,
    z_focus_search_slices=3.0,
    device="auto",
)

phase_yx, info = auto_recon.reconstruct(zyx_uint16, return_focus_info=True)
print(info["z_focus_offset"], info["focus_z_index"])
```

In auto-Z mode, `FocusOffsetBank` evaluates a precomputed GPU filter bank (`±z_focus_search_slices` at 0.25-slice steps) across up to 4 central high-contrast tiles (`select_focus_rois`), masks out elevated high-phase mitotic spheres or debris (`|φ − median| > 1.2 rad`, dilated by the physical optical defocus cone), and refines the monolayer focal plane with normalized spatial Tenengrad sharpness and parabolic sub-slice interpolation. For frames larger than `768 × 768`, full-frame inversion uses streamed `768 × 768` Tukey-windowed compact-PSF dynamic-Z convolution (`reconstruct_compact_dynamic_z`), keeping resident VRAM around ~150 MB while maintaining ~0.04% relative L2 accuracy against an exact full-frame WOTF.

## What types of reconstructions are supported?
See `/waveorder/examples/` for a list of example configuration files.

WIP: This documentation will be expanded for each reconstruction type and parameter.
