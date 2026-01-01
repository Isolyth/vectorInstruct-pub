"""Steering vector implementations."""

from .base import SteeringVectorBase
from .shared import SharedVector
from .per_layer import PerLayerVector
from .layer_range import LayerRangeVector

# MLX vectors (optional import)
try:
    from .mlx_vectors import (
        MLXSteeringVectorBase,
        MLXSharedVector,
        MLXPerLayerVector,
        MLXLayerRangeVector,
    )
    MLX_VECTORS_AVAILABLE = True
except ImportError:
    MLX_VECTORS_AVAILABLE = False

__all__ = [
    "SteeringVectorBase",
    "SharedVector",
    "PerLayerVector",
    "LayerRangeVector",
]

if MLX_VECTORS_AVAILABLE:
    __all__.extend([
        "MLXSteeringVectorBase",
        "MLXSharedVector",
        "MLXPerLayerVector",
        "MLXLayerRangeVector",
    ])
