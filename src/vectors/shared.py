"""Shared steering vector - one vector per injection point, shared across layers."""

from typing import List, Optional
import torch
import torch.nn as nn

from ..config import VectorConfig, InjectionPoint
from .base import SteeringVectorBase


class SharedVector(SteeringVectorBase):
    """One steering vector per injection point, shared across all layers.

    Each injection point has its own independently trained vector that
    is applied to all layers. With M injection points, this creates M vectors.
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        config: VectorConfig,
    ):
        super().__init__(hidden_size, num_layers, config)

        # One vector per injection point, shared across layers
        self.vectors = nn.ParameterDict({
            injection_point.value: nn.Parameter(
                torch.randn(hidden_size) * config.init_scale
            )
            for injection_point in config.injection_points
        })

    def get_vector(
        self,
        layer_idx: int,
        injection_point: InjectionPoint,
    ) -> Optional[torch.Tensor]:
        """Return the vector for the specified injection point (shared across layers)."""
        if injection_point not in self.config.injection_points:
            return None
        return self.vectors[injection_point.value]

    def get_affected_layers(self) -> List[int]:
        """All layers are affected by the shared vectors."""
        return list(range(self.num_layers))

    def get_num_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return self.hidden_size * len(self.config.injection_points)
