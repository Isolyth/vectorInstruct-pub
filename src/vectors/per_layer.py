"""Per-layer steering vectors - one vector for each layer and injection point."""

from typing import List, Optional, Dict
import torch
import torch.nn as nn

from ..config import VectorConfig, InjectionPoint
from .base import SteeringVectorBase


class PerLayerVector(SteeringVectorBase):
    """One steering vector per layer per injection point.

    Each layer and injection point combination has its own independently
    trained steering vector, allowing for fine-grained control.

    With N layers and M injection points, this creates N * M vectors.
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        config: VectorConfig,
    ):
        super().__init__(hidden_size, num_layers, config)

        # Create vectors indexed by (layer_idx, injection_point)
        # Using a ModuleDict with string keys for proper registration
        self.vectors = nn.ModuleDict()

        for injection_point in config.injection_points:
            # Create a ParameterList for each injection point
            self.vectors[injection_point.value] = nn.ParameterList([
                nn.Parameter(torch.randn(hidden_size) * config.init_scale)
                for _ in range(num_layers)
            ])

    def get_vector(
        self,
        layer_idx: int,
        injection_point: InjectionPoint,
    ) -> Optional[torch.Tensor]:
        """Return the vector for the specified layer and injection point."""
        if injection_point not in self.config.injection_points:
            return None
        if layer_idx < 0 or layer_idx >= self.num_layers:
            return None

        return self.vectors[injection_point.value][layer_idx]

    def get_affected_layers(self) -> List[int]:
        """All layers have their own vectors."""
        return list(range(self.num_layers))

    def get_num_parameters(self) -> int:
        """Return total number of trainable parameters."""
        num_injection_points = len(self.config.injection_points)
        return self.hidden_size * self.num_layers * num_injection_points
