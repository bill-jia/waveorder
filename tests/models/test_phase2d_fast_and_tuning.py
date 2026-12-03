"""Unit tests for fast 2D phase reconstruction, Gram inverse, rim taper, auto-Z, and weighted tuning."""

import numpy as np
import pytest
import torch
import xarray as xr

from waveorder import sampling
from waveorder.api import phase
from waveorder.models import isotropic_thin_3d as itd
from waveorder.optim import (
    OptimizableFloat,
    WeightedMidbandPowerLossSettings,
    build_loss_fn,
    build_regularization_grid,
    select_regularization_2d,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("shape", [(32, 40), (19, 23)])
@pytest.mark.parametrize("rim_taper", [0.0, 0.16])
@pytest.mark.parametrize(
    "invert,focus_offset,zenith,azimuth",
    [
        (False, 0.0, 0.0, 0.0),
        (True, -0.5, 0.0, 0.0),
        (False, 0.75, 0.05, 1.1),
    ],
)
def test_fast_phase2d_reconstructor_matches_svd_reference(
    device, shape, rim_taper, invert, focus_offset, zenith, azimuth
):
    """FastPhase2DReconstructor (3-FFT WOTF + 2x2 Gram + folded rfft2) matches exact SVD."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    nz = 7
    pixel_um = 0.65  # exercises 2x optical oversampling
    z_pixel_um = 0.5 * 1.333
    wl_um = 0.532
    na_det, na_ill, n_media = 0.4, 0.33, 1.333
    reg = 0.02

    zyx = np.random.default_rng(42).uniform(900, 1100, (nz, *shape)).astype(np.float32)

    recon = itd.FastPhase2DReconstructor(
        zyx_shape=(nz, *shape),
        yx_pixel_size=pixel_um,
        z_pixel_size=z_pixel_um,
        wavelength_illumination=wl_um,
        index_of_refraction_media=n_media,
        numerical_aperture_illumination=na_ill,
        numerical_aperture_detection=na_det,
        z_focus_offset=focus_offset,
        invert_phase_contrast=invert,
        regularization_strength=reg,
        rim_taper=rim_taper,
        tilt_angle_zenith=zenith,
        tilt_angle_azimuth=azimuth,
        device=device,
    )
    actual = recon.reconstruct(zyx).cpu().numpy()

    # Exact reference via explicit SVD
    z_positions = (nz // 2 - torch.arange(nz, dtype=torch.float32, device=device) + focus_offset) * z_pixel_um
    a_tf, p_tf = itd.calculate_transfer_function(
        shape,
        pixel_um,
        z_positions,
        wl_um,
        n_media,
        na_ill,
        na_det,
        invert_phase_contrast=invert,
        tilt_angle_zenith=zenith,
        tilt_angle_azimuth=azimuth,
    )
    ss = itd.calculate_singular_system(a_tf, p_tf, use_svd=True)
    _, ref_t = itd.apply_inverse_transfer_function(
        torch.from_numpy(zyx).to(device),
        ss,
        regularization_strength=reg,
        phase_only=False,
    )
    ref_phase = ref_t.cpu().numpy()
    if rim_taper > 0.0:
        w = sampling.rim_taper_weights(shape, pixel_um, (na_det + na_ill) / wl_um, rim_taper).numpy()
        ref_phase = np.fft.ifft2(np.fft.fft2(ref_phase) * w).real.astype(np.float32)

    np.testing.assert_allclose(actual, ref_phase, rtol=1e-4, atol=1e-5)


def test_gram_inverse_matches_svd_and_is_differentiable():
    """Differentiable 2x2 Hermitian Gram inverse matches SVD for both absorption & phase and backprops cleanly."""
    nz, shape = 7, (32, 32)
    z_pos = (nz // 2 - torch.arange(nz, dtype=torch.float32)) * 0.8
    zyx = torch.rand((nz, *shape), dtype=torch.float32) + 1.0

    # Forward equivalence vs SVD under tilt
    abs_svd, ph_svd = itd.reconstruct(
        zyx,
        yx_pixel_size=0.325,
        z_position_list=z_pos,
        wavelength_illumination=0.532,
        index_of_refraction_media=1.333,
        numerical_aperture_illumination=0.5,
        numerical_aperture_detection=0.75,
        tilt_angle_zenith=0.08,
        tilt_angle_azimuth=1.2,
        regularization_strength=1e-2,
        decomposition="svd",
    )
    abs_gram, ph_gram = itd.reconstruct(
        zyx,
        yx_pixel_size=0.325,
        z_position_list=z_pos,
        wavelength_illumination=0.532,
        index_of_refraction_media=1.333,
        numerical_aperture_illumination=0.5,
        numerical_aperture_detection=0.75,
        tilt_angle_zenith=0.08,
        tilt_angle_azimuth=1.2,
        regularization_strength=1e-2,
        decomposition="gram",
    )
    torch.testing.assert_close(abs_gram, abs_svd, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(ph_gram, ph_svd, rtol=1e-4, atol=1e-5)

    # Differentiability wrt tilt, z_offset, and regularization
    z_off = torch.tensor(0.2, requires_grad=True)
    zenith = torch.tensor(0.05, requires_grad=True)
    azimuth = torch.tensor(0.7, requires_grad=True)
    log_reg = torch.tensor(-4.0, requires_grad=True)

    _, ph = itd.reconstruct(
        zyx,
        yx_pixel_size=0.325,
        z_position_list=(nz // 2 - torch.arange(nz, dtype=torch.float32) + z_off) * 0.8,
        wavelength_illumination=0.532,
        index_of_refraction_media=1.333,
        numerical_aperture_illumination=0.5,
        numerical_aperture_detection=0.75,
        tilt_angle_zenith=zenith,
        tilt_angle_azimuth=azimuth,
        regularization_strength=torch.exp(log_reg),
        pupil_steepness=100.0,
        rim_taper=0.16,
        decomposition="gram",
        phase_only=True,
    )
    loss = (ph**2).mean()
    loss.backward()
    for p in (z_off, zenith, azimuth, log_reg):
        assert p.grad is not None and torch.isfinite(p.grad) and p.grad.abs().item() > 0.0


def test_rim_taper_suppresses_diagonal_grid_while_preserving_passband_detail():
    y, x = np.indices((128, 128))
    pixel_um = 0.208889
    wotf_cutoff = (0.75 + 0.65) / 0.532  # 2.63 cyc/um > Nyquist 2.39 cyc/um
    bio_detail = np.sin(2 * np.pi * x * 25 / 128)  # ~0.93 cyc/um biological feature
    diag_grid = np.cos(2 * np.pi * (x + y) / 2.0)  # +-45 deg corner checkerboard

    w = sampling.rim_taper_weights((128, 128), pixel_um, wotf_cutoff, rim_taper=0.16)
    assert w is not None
    assert sampling.rim_taper_weights((128, 128), pixel_um, wotf_cutoff, rim_taper=0.0) is None

    filtered = np.fft.ifft2(np.fft.fft2(bio_detail + diag_grid) * w.numpy()).real
    assert np.std(filtered - bio_detail) < 1e-4 * np.std(bio_detail)


def test_gram_s2_max_and_bf_rms_match_svd_reference():
    nz, shape = 7, (32, 32)
    zyx = np.random.default_rng(9).uniform(920, 1080, (nz, *shape)).astype(np.float32)
    reg = 0.02

    recon = itd.FastPhase2DReconstructor(
        zyx_shape=(nz, *shape),
        yx_pixel_size=0.325,
        z_pixel_size=0.5 * 1.333,
        wavelength_illumination=0.532,
        index_of_refraction_media=1.333,
        numerical_aperture_illumination=0.33,
        numerical_aperture_detection=0.4,
        regularization_strength=reg,
        keep_gram_state=True,
        device="cpu",
    )
    rms_fast = itd.compute_bf_rms_error(zyx, recon.gram_state, reg)

    settings = phase.Settings(
        transfer_function=phase.TransferFunctionSettings(
            yx_pixel_size=0.325,
            z_pixel_size=0.5 * 1.333,
            wavelength_illumination=0.532,
            index_of_refraction_media=1.333,
            numerical_aperture_illumination=0.33,
            numerical_aperture_detection=0.4,
        ),
        apply_inverse=phase.ApplyInverseSettings(regularization_strength=reg),
    )
    da = xr.DataArray(
        zyx[None],
        dims=("c", "z", "y", "x"),
        coords={"c": ["BF"], "z": np.arange(nz), "y": np.arange(shape[0]), "x": np.arange(shape[1])},
    )
    ref_tf = phase.compute_transfer_function(da, recon_dim=2, settings=settings, device="cpu")
    s2_ref = float(np.max(np.asarray(ref_tf["singular_system_S"].values)[1] ** 2))
    rms_ref = itd.compute_bf_rms_error(zyx, ref_tf, reg)

    assert recon.phase_s2_max == pytest.approx(s2_ref, rel=1e-4)
    assert rms_fast == pytest.approx(rms_ref, rel=1e-4, abs=1e-6)


def test_auto_z_focus_offset_recovers_drift_and_rejects_mitotic_outliers():
    """Verify FocusOffsetBank locks onto flat adherent cells (~0.25 rad) and ignores
    an elevated +4.5 rad mitotic sphere sitting +1.8 slices above the monolayer."""
    nz, yx = 11, 256
    pixel_um, dz_um, n_media, wl_um = 0.25, 1.0, 1.333, 0.532
    z_px = dz_um * n_media
    na_det, na_ill = 0.75, 0.65

    yy, xx = np.indices((yx, yx))
    flat_cells = (
        0.25 * (((xx - 80) ** 2 + (yy - 90) ** 2) < 9**2)
        + 0.20 * (((xx - 170) ** 2 + (yy - 160) ** 2) < 7**2)
        + 0.30 * (((xx - 120) ** 2 + (yy - 180) ** 2) < 4**2)
    ).astype(np.float32)
    mitotic_ball = (4.5 * np.exp(-((xx - 190) ** 2 + (yy - 70) ** 2) / (2.0 * 6.0**2))).astype(np.float32)

    true_flat_off = -1.20
    ball_off = true_flat_off + 1.80
    zp_flat = (nz // 2 - torch.arange(nz, dtype=torch.float32) + true_flat_off) * z_px
    zp_ball = (nz // 2 - torch.arange(nz, dtype=torch.float32) + ball_off) * z_px
    af, pf = itd.calculate_transfer_function((yx, yx), pixel_um, zp_flat, wl_um, n_media, na_ill, na_det)
    ab, pb = itd.calculate_transfer_function((yx, yx), pixel_um, zp_ball, wl_um, n_media, na_ill, na_det)
    zero = torch.zeros((yx, yx), dtype=torch.float32)
    sim = (
        (itd.apply_transfer_function(zero, torch.tensor(flat_cells), af, pf) - 10.0)
        + (itd.apply_transfer_function(zero, torch.tensor(mitotic_ball), ab, pb) - 10.0)
        + 1.0
    ).numpy()
    stack = np.clip(sim * 25000.0, 100, 65000).astype(np.uint16)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    recon = itd.FastPhase2DReconstructor(
        zyx_shape=(nz, yx, yx),
        yx_pixel_size=pixel_um,
        z_pixel_size=z_px,
        wavelength_illumination=wl_um,
        index_of_refraction_media=n_media,
        numerical_aperture_illumination=na_ill,
        numerical_aperture_detection=na_det,
        regularization_strength=0.002,
        rim_taper=0.16,
        auto_z_focus_offset=True,
        z_focus_search_slices=3.0,
        device=device,
    )
    phase_yx, info = recon.reconstruct(stack, return_focus_info=True)
    assert abs(info["z_focus_offset"] - true_flat_off) < 0.25
    assert info["post_objective"] >= info["pre_objective"]
    assert torch.isfinite(phase_yx).all()


def test_auto_z_focus_offset_handles_high_phase_cells_and_half_slice_focus_under_shot_noise():
    """Verify FocusOffsetBank recovers half-integer focus (+0.55 slices) on ~2.2 rad 532 nm
    adherent cells with realistic shot noise and dz slightly above axial Nyquist (no integer
    sawtooth lock-in or boundary runaway when z_focus_search_slices=5.0)."""
    nz, yx = 11, 256
    pixel_um, dz_um, n_media, wl_um = 0.2089, 1.031, 1.333, 0.532
    z_px = dz_um * n_media
    na_det, na_ill = 0.75, 0.65
    true_off = 0.55

    yy, xx = np.indices((yx, yx))
    cells = np.zeros((yx, yx), dtype=np.float32)
    for cy, cx, ry, rx, amp in [
        (72, 84, 18, 11, 1.8),
        (150, 110, 22, 13, 2.2),
        (175, 185, 16, 10, 1.9),
        (95, 190, 14, 9, 1.6),
    ]:
        in_body = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) < 1.0
        in_nuc = (((yy - cy) / (0.45 * ry)) ** 2 + ((xx - cx) / (0.45 * rx)) ** 2) < 1.0
        cells[in_body] = 0.45 * amp
        cells[in_nuc] = amp

    zp = (nz // 2 - torch.arange(nz, dtype=torch.float32) + true_off) * z_px
    af, pf = itd.calculate_transfer_function((yx, yx), pixel_um, zp, wl_um, n_media, na_ill, na_det)
    sim = (itd.apply_transfer_function(torch.zeros((yx, yx)), torch.tensor(cells), af, pf) - 9.0).numpy()
    rng = np.random.default_rng(2026)
    noisy = sim * 26000.0 + rng.normal(0.0, 180.0, size=sim.shape)
    stack = np.clip(noisy, 100, 65000).astype(np.uint16)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for search_slices in (3.0, 5.0):
        recon = itd.FastPhase2DReconstructor(
            zyx_shape=(nz, yx, yx),
            yx_pixel_size=pixel_um,
            z_pixel_size=z_px,
            wavelength_illumination=wl_um,
            index_of_refraction_media=n_media,
            numerical_aperture_illumination=na_ill,
            numerical_aperture_detection=na_det,
            regularization_strength=0.001,
            rim_taper=0.16,
            auto_z_focus_offset=True,
            z_focus_search_slices=search_slices,
            device=device,
        )
        _, info = recon.reconstruct(stack, return_focus_info=True)
        assert abs(info["z_focus_offset"] - true_off) < 0.20, (
            f"search_slices={search_slices}: got {info['z_focus_offset']}, expected {true_off}"
        )


def test_compact_dynamic_z_matches_full_frame_wotf():
    """768x768 Tukey-windowed compact dynamic-Z reconstruction closely matches exact full-frame WOTF."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nz, y, x = 9, 896, 896
    pixel_um = 0.208889
    z_px = 1.031 * 1.333
    wl_um = 0.532
    na_det, na_ill, n_media = 0.75, 0.65, 1.333
    offset = 0.85
    reg = 0.003

    rng = np.random.default_rng(7)
    zyx = rng.uniform(15000, 25000, size=(nz, y, x)).astype(np.uint16)

    ws_full = itd.OpticalWorkspace((y, x), pixel_um, wl_um, n_media, na_ill, na_det, device=device)
    a_f, p_f, g00_f, g11_f, g01_f, an_f, pn_f, _ = itd.calculate_wotf_and_gram(ws_full, nz, z_px, offset, False)
    wotf_cut = (na_det + na_ill) / wl_um
    taper_full = sampling.rim_taper_weights((y, x), pixel_um, wotf_cut, 0.16, rfft=True, device=device)
    f_full = itd.gram_to_phase_filter(ws_full, a_f, p_f, g00_f, g11_f, g01_f, an_f, pn_f, reg, taper_spec=taper_full)
    ref = itd.apply_phase_filter_streaming(zyx, f_full, True).cpu().numpy()

    ws_comp = itd.OpticalWorkspace((768, 768), pixel_um, wl_um, n_media, na_ill, na_det, device=device)
    actual = itd.reconstruct_compact_dynamic_z(zyx, ws_comp, z_px, offset, False, reg, taper_full).cpu().numpy()

    rel_l2 = float(np.linalg.norm(actual - ref) / max(np.linalg.norm(ref), 1e-12))
    assert rel_l2 < 5e-3


def test_weighted_midband_loss_and_select_regularization_2d():
    """WeightedMidbandPowerLossSettings is differentiable and select_regularization_2d finds an interior optimum."""
    loss_settings = WeightedMidbandPowerLossSettings(midband_fractions=[0.125, 0.25])
    loss_fn = build_loss_fn(loss_settings, NA_det=0.75, wavelength=0.532, pixel_size=0.2089, NA_ill=0.65)
    img = torch.randn(64, 64, requires_grad=True)
    val = loss_fn(img)
    assert val.ndim == 0 and torch.isfinite(val) and val.item() <= 0.0
    val.backward()
    assert img.grad is not None and torch.isfinite(img.grad).all()

    # Check multi-decade regularization grid
    grid = build_regularization_grid(0.5, s2_max=0.2)
    assert len(grid) >= 15
    assert grid[0] < 1e-4 and grid[-1] >= 0.5

    # Check select_regularization_2d on simulated stack
    settings = phase.Settings(
        transfer_function=phase.TransferFunctionSettings(
            yx_pixel_size=0.2089,
            z_pixel_size=1.031 * 1.333,
            wavelength_illumination=0.532,
            index_of_refraction_media=1.333,
            numerical_aperture_illumination=0.65,
            numerical_aperture_detection=0.75,
        )
    )
    _, sim = phase.simulate(settings, recon_dim=2, zyx_shape=(9, 128, 128), sphere_radius=2.0)
    rng = np.random.default_rng(0)
    noisy = sim.values[0] + rng.normal(0.0, 0.02, size=sim.values[0].shape).astype(np.float32)

    res = select_regularization_2d(
        noisy,
        yx_pixel_size=0.2089,
        z_pixel_size=1.031 * 1.333,
        wavelength_illumination=0.532,
        index_of_refraction_media=1.333,
        numerical_aperture_illumination=0.65,
        numerical_aperture_detection=0.75,
        regularization_init=0.5,
        rim_taper=0.16,
    )
    assert res.transfer_function_peak_squared > 0
    assert 1e-5 < res.regularization_strength < 0.5


def test_phase_optimize_cartesian_tilt_from_zero():
    """Starting tilt optimization at exact (0, 0) avoids polar singularity and produces zenith >= 0."""
    gt = phase.Settings(
        transfer_function=phase.TransferFunctionSettings(
            yx_pixel_size=0.25,
            z_pixel_size=1.0,
            wavelength_illumination=0.532,
            index_of_refraction_media=1.333,
            numerical_aperture_illumination=0.5,
            numerical_aperture_detection=0.75,
            tilt_angle_zenith=0.06,
            tilt_angle_azimuth=2.1,
        )
    )
    _, data = phase.simulate(gt, recon_dim=2, zyx_shape=(9, 96, 96))
    opt = phase.Settings(
        transfer_function=phase.TransferFunctionSettings(
            yx_pixel_size=0.25,
            z_pixel_size=1.0,
            wavelength_illumination=0.532,
            index_of_refraction_media=1.333,
            numerical_aperture_illumination=0.5,
            numerical_aperture_detection=0.75,
            tilt_angle_zenith=OptimizableFloat(init=0.0, lr=0.02),
            tilt_angle_azimuth=OptimizableFloat(init=0.0, lr=0.05),
        ),
        apply_inverse=phase.ApplyInverseSettings(regularization_strength=0.01, rim_taper=0.16),
    )
    fitted, recon = phase.optimize(
        data,
        recon_dim=2,
        settings=opt,
        max_iterations=8,
        loss_settings=WeightedMidbandPowerLossSettings(),
    )
    assert fitted.transfer_function.tilt_angle_zenith >= 0.0
    assert 0.0 <= fitted.transfer_function.tilt_angle_azimuth < 2 * np.pi
    assert np.isfinite(recon.values).all()


def test_select_focus_rois_finds_sparse_blindgap_cell_and_guards_empty_fov():
    """Verify dense ROI grid finds a single cell placed in the legacy 4x4 blind gap,
    drops empty background tiles so they cannot outvote it, and returns 0.0 on an empty FOV."""
    nz, yx = 11, 1280
    pixel_um, dz_um, n_media, wl_um = 0.2089, 1.031, 1.333, 0.532
    z_px = dz_um * n_media
    na_det, na_ill = 0.75, 0.65
    true_off = 1.15

    rng = np.random.default_rng(99)
    empty_stack = np.clip(rng.normal(26000.0, 160.0, size=(nz, yx, yx)), 100, 65000).astype(np.uint16)

    yy, xx = np.indices((256, 256))
    cell = np.zeros((256, 256), dtype=np.float32)
    cell[(((yy - 128) / 20.0) ** 2 + ((xx - 128) / 12.0) ** 2) < 1.0] = 0.8
    cell[(((yy - 128) / 8.0) ** 2 + ((xx - 128) / 6.0) ** 2) < 1.0] = 1.9
    zp = (nz // 2 - torch.arange(nz, dtype=torch.float32) + true_off) * z_px
    af, pf = itd.calculate_transfer_function((256, 256), pixel_um, zp, wl_um, n_media, na_ill, na_det)
    sim_patch = (itd.apply_transfer_function(torch.zeros((256, 256)), torch.tensor(cell), af, pf) - 9.0).numpy()
    sparse_stack = empty_stack.copy()
    c0 = (yx - 256) // 2
    sparse_stack[:, c0 : c0 + 256, c0 : c0 + 256] = np.clip(
        sim_patch * 26000.0 + rng.normal(0.0, 160.0, size=sim_patch.shape), 100, 65000
    ).astype(np.uint16)

    rois = itd.select_focus_rois(sparse_stack, crop_px=256, max_tiles=6)
    assert 1 <= len(rois) <= 2
    assert any(abs(y0 - c0) <= 128 and abs(x0 - c0) <= 128 for y0, x0 in rois)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bank = itd.FocusOffsetBank(
        256,
        nz,
        pixel_um,
        z_px,
        wl_um,
        n_media,
        na_ill,
        na_det,
        z_focus_search_slices=3.0,
        device=device,
    )
    assert abs(bank.estimate_offset(sparse_stack) - true_off) < 0.20
    assert bank.estimate_offset(empty_stack) == pytest.approx(0.0)


def test_phase2d_qc_metrics_and_focus_from_phase2d():
    """Verify compute_phase2d_qc_metrics distinguishes sharp positive phase, inverted polarity,
    blurred defocus, and high-frequency Nyquist grid artifacts, and focus_from_phase2d recovers sub-slice focus."""
    from waveorder import focus
    from waveorder.api import phase
    from waveorder.optim import OptimizableFloat
    from waveorder.optim.losses import NormalizedTenengradLossSettings

    nz, yx = 11, 256
    pixel_um, dz_um, n_media, wl_um = 0.209, 1.031, 1.333, 0.532
    z_px = dz_um * n_media
    na_det, na_ill = 0.75, 0.65
    true_off = -0.85

    yy, xx = np.indices((yx, yx))
    gt = np.zeros((yx, yx), dtype=np.float32)
    for cy, cx, ry, rx, amp in [(90, 96, 18, 12, 1.4), (164, 150, 15, 15, 1.8), (120, 180, 10, 8, 1.1)]:
        gt[(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) < 1.0] = amp

    zp = (nz // 2 - torch.arange(nz, dtype=torch.float32) + true_off) * z_px
    af, pf = itd.calculate_transfer_function((yx, yx), pixel_um, zp, wl_um, n_media, na_ill, na_det)
    zyx = (itd.apply_transfer_function(torch.zeros((yx, yx)), torch.tensor(gt), af, pf) - 9.0).numpy()

    in_focus_idx, diag = focus.focus_from_phase2d(
        zyx,
        NA_det=na_det,
        NA_ill=na_ill,
        lambda_ill=wl_um,
        pixel_size=pixel_um,
        z_pixel_size=z_px,
        index_of_refraction_media=n_media,
        return_statistics=True,
    )
    assert abs(in_focus_idx - (nz // 2 + true_off)) < 0.20
    assert diag["focus_prominence"] > 1.25
    assert not diag["empty_fov_guard"]

    recon = itd.FastPhase2DReconstructor(
        (nz, yx, yx),
        pixel_um,
        z_px,
        wl_um,
        n_media,
        na_ill,
        na_det,
        regularization_strength=1e-3,
        rim_taper=0.16,
        auto_z_focus_offset=True,
    )
    ph_good, info = recon.reconstruct(zyx, return_focus_info=True)
    qc_good = itd.compute_phase2d_qc_metrics(
        ph_good,
        yx_pixel_size=pixel_um,
        wavelength_illumination=wl_um,
        numerical_aperture_detection=na_det,
        numerical_aperture_illumination=na_ill,
        dz_um=dz_um,
        focus_info=info,
    )
    qc_inv = itd.compute_phase2d_qc_metrics(
        -ph_good,
        yx_pixel_size=pixel_um,
        wavelength_illumination=wl_um,
        numerical_aperture_detection=na_det,
        numerical_aperture_illumination=na_ill,
        dz_um=dz_um,
    )
    checker = torch.tensor(((-1.0) ** (yy + xx)) * 0.35, dtype=torch.float32, device=ph_good.device)
    qc_grid = itd.compute_phase2d_qc_metrics(
        ph_good + checker,
        yx_pixel_size=pixel_um,
        wavelength_illumination=wl_um,
        numerical_aperture_detection=na_det,
        numerical_aperture_illumination=na_ill,
        dz_um=dz_um,
    )
    assert qc_good["phase_p98_p02_rad"] > 0.5
    assert qc_good["phase_skewness"] > 0.2
    assert qc_inv["phase_skewness"] < -0.2
    assert qc_grid["rim_to_midband_ratio"] > 5.0 * qc_good["rim_to_midband_ratio"]

    # Also verify phase.optimize works with NormalizedTenengradLossSettings on z_focus_offset
    import xarray as xr

    da = xr.DataArray(zyx[None, :, 64:192, 64:192], dims=("c", "z", "y", "x"))
    opt_settings = phase.Settings(
        transfer_function=phase.TransferFunctionSettings(
            wavelength_illumination=wl_um,
            yx_pixel_size=pixel_um,
            z_pixel_size=z_px,
            z_focus_offset=OptimizableFloat(init=-0.5, lr=0.25),
            numerical_aperture_illumination=na_ill,
            numerical_aperture_detection=na_det,
            index_of_refraction_media=n_media,
        ),
        apply_inverse=phase.ApplyInverseSettings(regularization_strength=3e-3, rim_taper=0.16),
    )
    fitted, _ = phase.optimize(
        da,
        recon_dim=2,
        settings=opt_settings,
        method="grid_search",
        grid_points=5,
        loss_settings=NormalizedTenengradLossSettings(),
    )
    assert abs(float(fitted.transfer_function.z_focus_offset) - true_off) < 0.35
