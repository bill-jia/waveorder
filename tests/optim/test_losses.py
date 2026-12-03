"""Tests for pluggable loss functions."""

import torch

from waveorder.optim.losses import (
    LaplacianVarianceLossSettings,
    MidbandPowerLossSettings,
    NormalizedTenengradLossSettings,
    NormalizedVarianceLossSettings,
    SpectralFlatnessLossSettings,
    TotalVariationLossSettings,
    WeightedMidbandPowerLossSettings,
    build_loss_fn,
)

OPTICAL_PARAMS = dict(NA_det=1.2, wavelength=0.532, pixel_size=0.1)


def test_midband_power_loss_returns_scalar():
    loss_fn = build_loss_fn(MidbandPowerLossSettings(), **OPTICAL_PARAMS)
    recon = torch.randn(64, 64)
    loss = loss_fn(recon)
    assert loss.ndim == 0


def test_midband_power_loss_3d_input():
    loss_fn = build_loss_fn(MidbandPowerLossSettings(), **OPTICAL_PARAMS)
    recon = torch.randn(5, 64, 64)
    loss = loss_fn(recon)
    assert loss.ndim == 0


def test_total_variation_loss():
    loss_fn = build_loss_fn(TotalVariationLossSettings(), **OPTICAL_PARAMS)
    recon = torch.randn(64, 64)
    loss = loss_fn(recon)
    assert loss.ndim == 0
    assert loss.item() <= 0


def test_total_variation_loss_3d():
    loss_fn = build_loss_fn(TotalVariationLossSettings(), **OPTICAL_PARAMS)
    recon = torch.randn(5, 64, 64)
    loss = loss_fn(recon)
    assert loss.ndim == 0


def test_laplacian_variance_loss():
    loss_fn = build_loss_fn(LaplacianVarianceLossSettings(), **OPTICAL_PARAMS)
    recon = torch.randn(64, 64)
    loss = loss_fn(recon)
    assert loss.ndim == 0
    assert loss.item() <= 0


def test_laplacian_variance_loss_3d():
    loss_fn = build_loss_fn(LaplacianVarianceLossSettings(), **OPTICAL_PARAMS)
    recon = torch.randn(5, 64, 64)
    loss = loss_fn(recon)
    assert loss.ndim == 0


def test_normalized_variance_loss():
    loss_fn = build_loss_fn(NormalizedVarianceLossSettings(), **OPTICAL_PARAMS)
    recon = torch.randn(64, 64) + 5.0
    loss = loss_fn(recon)
    assert loss.ndim == 0
    assert loss.item() <= 0


def test_normalized_variance_loss_3d():
    loss_fn = build_loss_fn(NormalizedVarianceLossSettings(), **OPTICAL_PARAMS)
    recon = torch.randn(5, 64, 64) + 5.0
    loss = loss_fn(recon)
    assert loss.ndim == 0


def test_spectral_flatness_loss():
    loss_fn = build_loss_fn(SpectralFlatnessLossSettings(), **OPTICAL_PARAMS)
    recon = torch.randn(64, 64).abs() + 0.1
    loss = loss_fn(recon)
    assert loss.ndim == 0
    assert loss.item() <= 0


def test_spectral_flatness_loss_3d():
    loss_fn = build_loss_fn(SpectralFlatnessLossSettings(), **OPTICAL_PARAMS)
    recon = torch.randn(5, 64, 64).abs() + 0.1
    loss = loss_fn(recon)
    assert loss.ndim == 0


def test_all_losses_are_differentiable():
    """All loss functions support backward for both 2D and 3D."""
    settings_list = [
        MidbandPowerLossSettings(),
        WeightedMidbandPowerLossSettings(),
        WeightedMidbandPowerLossSettings(for_focus=True),
        NormalizedTenengradLossSettings(dz_um=1.0),
        TotalVariationLossSettings(),
        LaplacianVarianceLossSettings(),
        NormalizedVarianceLossSettings(),
        SpectralFlatnessLossSettings(),
    ]
    for settings in settings_list:
        loss_fn = build_loss_fn(settings, **OPTICAL_PARAMS)
        for ndim, shape in [(2, (64, 64)), (3, (3, 64, 64))]:
            recon = torch.randn(*shape, requires_grad=True)
            loss = loss_fn(recon)
            loss.backward()
            assert recon.grad is not None, f"{settings.type} {ndim}D is not differentiable"


def test_sharper_image_has_higher_tv():
    """Total variation is higher for sharp images."""
    loss_fn = build_loss_fn(TotalVariationLossSettings(), **OPTICAL_PARAMS)
    smooth = torch.ones(64, 64) * 5.0
    sharp = torch.zeros(64, 64)
    sharp[::2, ::2] = 10.0
    sharp[1::2, 1::2] = 10.0

    loss_smooth = loss_fn(smooth)
    loss_sharp = loss_fn(sharp)
    assert loss_sharp < loss_smooth


def test_losses_are_tile_size_invariant():
    """Loss values should be similar for the same image at different sizes."""
    torch.manual_seed(42)
    # Generate a base image pattern and tile it
    base = torch.randn(32, 32)
    small = base  # 32x32
    large = base.repeat(2, 2)  # 64x64

    settings_list = [
        TotalVariationLossSettings(),
        LaplacianVarianceLossSettings(),
        NormalizedVarianceLossSettings(),
    ]
    for settings in settings_list:
        loss_fn = build_loss_fn(settings, **OPTICAL_PARAMS)
        loss_small = loss_fn(small).item()
        loss_large = loss_fn(large).item()
        ratio = loss_small / loss_large if loss_large != 0 else float("inf")
        assert 0.5 < ratio < 2.0, (
            f"{settings.type}: loss ratio {ratio:.2f} (small={loss_small:.4f}, large={loss_large:.4f})"
        )


def test_alternating_masked_band_and_gradient():
    from waveorder.optim.losses import AlternatingSliceCorrelationLossSettings

    torch.manual_seed(2)
    maps = torch.randn(3, 2, 17, 22, requires_grad=True)
    mask = torch.rand(3, 17, 22) > 0.2
    settings = AlternatingSliceCorrelationLossSettings(band_cycles_per_um=(0.1, 0.4))
    loss = build_loss_fn(settings, 0.75, 0.625, 1.0, mask=mask)(maps)
    radius = torch.hypot(torch.fft.fftfreq(17)[:, None], torch.fft.fftfreq(22))
    band = (radius >= 0.1) & (radius < 0.4)
    images = torch.fft.ifft2(torch.fft.fft2(maps) * band).real
    expected = 1 - torch.stack([torch.corrcoef(pair[:, roi])[0, 1] for pair, roi in zip(images, mask)]).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(maps.grad).all() and maps.grad.norm() > 0


def test_normalized_tenengrad_loss_mask_scale_invariance_and_noise_penalty():
    y, x = torch.meshgrid(torch.arange(64, dtype=torch.float32), torch.arange(64, dtype=torch.float32), indexing="ij")
    sharp_cell = (((y - 32) ** 2 + (x - 32) ** 2) < 10.0**2).float() * 1.5
    blurred_cell = torch.fft.ifft2(
        torch.fft.fft2(sharp_cell) * torch.exp(-0.5 * ((torch.fft.fftfreq(64)[:, None] ** 2 + torch.fft.fftfreq(64)[None, :] ** 2) / 0.08**2))
    ).real
    checker_noise = ((-1.0) ** (y + x)) * 0.6

    roi = torch.ones((64, 64), dtype=torch.bool)
    roi[:8, :] = False
    loss_fn = build_loss_fn(
        NormalizedTenengradLossSettings(dz_um=1.0),
        NA_det=0.75,
        wavelength=0.532,
        pixel_size=0.209,
        NA_ill=0.65,
        mask=roi,
    )
    l_sharp = loss_fn(sharp_cell)
    l_scaled = loss_fn(3.2 * sharp_cell - 0.7)
    l_blur = loss_fn(blurred_cell)
    l_noisy = loss_fn(sharp_cell + checker_noise)

    # Scale- and offset-invariant when mitotic threshold doesn't change mask
    loss_unmasked = build_loss_fn(
        NormalizedTenengradLossSettings(dz_um=1.0, mitotic_outlier_mask=False),
        NA_det=0.75,
        wavelength=0.532,
        pixel_size=0.209,
        NA_ill=0.65,
        mask=roi,
    )
    torch.testing.assert_close(loss_unmasked(sharp_cell), loss_unmasked(3.2 * sharp_cell - 0.7), rtol=1e-4, atol=1e-4)
    # Sharp > blurred and clean > Nyquist-noisy (lower loss is better)
    assert l_sharp < l_blur
    assert l_sharp < l_noisy
    assert l_scaled.ndim == 0
