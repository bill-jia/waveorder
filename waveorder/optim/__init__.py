"""Automatic parameter optimization for waveorder reconstructions."""

from waveorder.optim._types import (
    CacheSpec,
    OptimizableFloat,
    OptimizableValue,
    extract_optimizable_params,
    has_optimizable_params,
)
from waveorder.optim.autoreg import (
    AutoRegResult,
    AutoRegularizationIgnoredWarning,
    AutoRegularizationSettings,
    AutoRegularizationWarning,
    build_regularization_grid,
    save_sweep_montage,
    select_crop,
    select_regularization,
    select_regularization_2d,
)
from waveorder.optim.benchmark import benchmark_optimizers
from waveorder.optim.cache import TransferFunctionCache
from waveorder.optim.logging import NullLogger, OptimLogger, PrintLogger, TensorBoardLogger
from waveorder.optim.losses import (
    LossSettings,
    NormalizedTenengradLossSettings,
    WeightedMidbandPowerLossSettings,
    build_loss_fn,
)
from waveorder.optim.optimize import OptimizationResult, optimize_reconstruction

__all__ = [
    "AutoRegResult",
    "AutoRegularizationIgnoredWarning",
    "AutoRegularizationSettings",
    "AutoRegularizationWarning",
    "CacheSpec",
    "TransferFunctionCache",
    "NormalizedTenengradLossSettings",
    "WeightedMidbandPowerLossSettings",
    "benchmark_optimizers",
    "build_loss_fn",
    "build_regularization_grid",
    "LossSettings",
    "OptimizableFloat",
    "OptimizableValue",
    "OptimizationResult",
    "NullLogger",
    "OptimLogger",
    "PrintLogger",
    "TensorBoardLogger",
    "extract_optimizable_params",
    "has_optimizable_params",
    "optimize_reconstruction",
    "save_sweep_montage",
    "select_crop",
    "select_regularization",
    "select_regularization_2d",
]
