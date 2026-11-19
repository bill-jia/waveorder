import numpy as np
import torch

from waveorder.api import phase
from waveorder.optim import OptimizableFloat


def test_final_phase_reconstruction_keeps_fitted_zernike(make_czyx):
    data = make_czyx((7, 32, 32))
    field = "zernike_oblique_astigmatism"
    settings = phase.Settings(
        transfer_function=phase.TransferFunctionSettings(
            tilt_angle_zenith=0.1,
            zernike_oblique_astigmatism=OptimizableFloat(init=0.2, lr=0.01),
        )
    )
    fitted, output = phase.optimize(data, settings=settings, max_iterations=2, device="cpu")
    assert np.isfinite(output.values).all()
    assert not np.isclose(getattr(fitted.transfer_function, field), 0.2)
    nominal = fitted.model_copy(deep=True)
    setattr(nominal.transfer_function, field, 0.0)
    without_aberration = phase.reconstruct(data, recon_dim=2, settings=nominal, device="cpu")
    assert not torch.allclose(torch.as_tensor(output.values), torch.as_tensor(without_aberration.values))
