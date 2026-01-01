"""Layer range steering vectors - vectors for specific layer ranges and injection points."""

from typing import List, Optional
import torch
import torch.nn as nn

from ..config import VectorConfig, InjectionPoint
from .base import SteeringVectorBase


class LayerRangeVector(SteeringVectorBase):
    """Steering vectors for a specific range of layers and each injection point.

    Only layers within the specified range [start, end) have steering
    vectors. Each layer and injection point combination has its own vector.

    With R layers in range and M injection points, this creates R * M vectors.
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        config: VectorConfig,
    ):
        super().__init__(hidden_size, num_layers, config)

        # Determine layer range
        if config.layer_range is not None:
            self.start_layer, self.end_layer = config.layer_range
        else:
            # Default: middle third of layers
            self.start_layer = num_layers // 3
            self.end_layer = 2 * num_layers // 3

        # Clamp to valid range
        self.start_layer = max(0, self.start_layer)
        self.end_layer = min(num_layers, self.end_layer)

        num_range_layers = self.end_layer - self.start_layer

        # Create vectors indexed by (injection_point, layer_idx)
        self.vectors = nn.ModuleDict()

        for injection_point in config.injection_points:
            self.vectors[injection_point.value] = nn.ParameterList([
                nn.Parameter(torch.randn(hidden_size) * config.init_scale)
                for _ in range(num_range_layers)
            ])

    def get_vector(
        self,
        layer_idx: int,
        injection_point: InjectionPoint,
    ) -> Optional[torch.Tensor]:
        """Return the vector for the specified layer and injection point if in range."""
        if injection_point not in self.config.injection_points:
            return None
        if layer_idx < self.start_layer or layer_idx >= self.end_layer:
            return None

        vector_idx = layer_idx - self.start_layer
        return self.vectors[injection_point.value][vector_idx]

    def get_affected_layers(self) -> List[int]:
        """Only layers in the specified range are affected."""
        return list(range(self.start_layer, self.end_layer))

    def get_num_parameters(self) -> int:
        """Return total number of trainable parameters."""
        num_range_layers = self.end_layer - self.start_layer
        num_injection_points = len(self.config.injection_points)
        return self.hidden_size * num_range_layers * num_injection_points

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"hidden_size={self.hidden_size}, "
            f"layer_range=[{self.start_layer}, {self.end_layer}), "
            f"injection_points={len(self.config.injection_points)}, "
            f"num_params={self.get_num_parameters():,})"
        )
