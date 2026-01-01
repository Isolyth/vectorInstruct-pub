"""MLX-native steering vector implementations."""

from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod

try:
    import mlx.core as mx
    import mlx.nn as nn
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False
    mx = None
    nn = None

from ..config import VectorConfig, InjectionPoint


class MLXSteeringVectorBase(ABC):
    """Abstract base class for MLX steering vectors.

    MLX uses a different paradigm than PyTorch - we store arrays
    and use functional transformations for training.
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        config: VectorConfig,
    ):
        if not MLX_AVAILABLE:
            raise RuntimeError("MLX is not available. Install with: pip install mlx mlx-lm")

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.config = config
        self._init_vectors()

    @abstractmethod
    def _init_vectors(self) -> None:
        """Initialize the steering vectors."""
        pass

    @abstractmethod
    def get_vector(
        self,
        layer_idx: int,
        injection_point: InjectionPoint,
    ) -> Optional[Any]:
        """Get the steering vector for a given layer and injection point."""
        pass

    @abstractmethod
    def get_affected_layers(self) -> List[int]:
        """Return list of layer indices that have steering vectors."""
        pass

    @abstractmethod
    def parameters(self) -> Dict[str, Any]:
        """Return dictionary of trainable parameters."""
        pass

    @abstractmethod
    def update_parameters(self, new_params: Dict[str, Any]) -> None:
        """Update parameters from optimizer."""
        pass

    def to_safetensors_dict(self) -> Dict[str, Any]:
        """Export vectors to a dictionary for SafeTensors serialization."""
        import numpy as np
        params = self.parameters()
        return {k: np.array(v) for k, v in params.items()}

    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        total = 0
        for v in self.parameters().values():
            total += v.size
        return total

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"hidden_size={self.hidden_size}, "
            f"num_layers={self.num_layers}, "
            f"num_params={self.get_num_parameters():,})"
        )


class MLXSharedVector(MLXSteeringVectorBase):
    """One steering vector per injection point, shared across all layers (MLX version).

    Each injection point has its own independently trained vector.
    With M injection points, this creates M vectors.
    """

    def _init_vectors(self) -> None:
        # One vector per injection point
        self.vectors = {
            ip.value: mx.random.normal((self.hidden_size,)) * self.config.init_scale
            for ip in self.config.injection_points
        }

    def get_vector(
        self,
        layer_idx: int,
        injection_point: InjectionPoint,
    ) -> Optional[Any]:
        if injection_point not in self.config.injection_points:
            return None
        return self.vectors[injection_point.value]

    def get_affected_layers(self) -> List[int]:
        return list(range(self.num_layers))

    def parameters(self) -> Dict[str, Any]:
        return {f"vector_{ip}": v for ip, v in self.vectors.items()}

    def update_parameters(self, new_params: Dict[str, Any]) -> None:
        for ip in self.vectors.keys():
            key = f"vector_{ip}"
            if key in new_params:
                self.vectors[ip] = new_params[key]


class MLXPerLayerVector(MLXSteeringVectorBase):
    """One steering vector per layer per injection point (MLX version).

    Each layer and injection point combination has its own vector.
    With N layers and M injection points, this creates N * M vectors.
    """

    def _init_vectors(self) -> None:
        # Vectors indexed by (injection_point, layer_idx)
        self.vectors = {}
        for ip in self.config.injection_points:
            self.vectors[ip.value] = [
                mx.random.normal((self.hidden_size,)) * self.config.init_scale
                for _ in range(self.num_layers)
            ]

    def get_vector(
        self,
        layer_idx: int,
        injection_point: InjectionPoint,
    ) -> Optional[Any]:
        if injection_point not in self.config.injection_points:
            return None
        if layer_idx < 0 or layer_idx >= self.num_layers:
            return None
        return self.vectors[injection_point.value][layer_idx]

    def get_affected_layers(self) -> List[int]:
        return list(range(self.num_layers))

    def parameters(self) -> Dict[str, Any]:
        params = {}
        for ip, vecs in self.vectors.items():
            for i, v in enumerate(vecs):
                params[f"vector_{ip}_{i}"] = v
        return params

    def update_parameters(self, new_params: Dict[str, Any]) -> None:
        for ip in self.vectors.keys():
            for i in range(len(self.vectors[ip])):
                key = f"vector_{ip}_{i}"
                if key in new_params:
                    self.vectors[ip][i] = new_params[key]


class MLXLayerRangeVector(MLXSteeringVectorBase):
    """Steering vectors for a specific range of layers and injection points (MLX version).

    Each layer in range and injection point combination has its own vector.
    With R layers in range and M injection points, this creates R * M vectors.
    """

    def _init_vectors(self) -> None:
        if self.config.layer_range is not None:
            self.start_layer, self.end_layer = self.config.layer_range
        else:
            self.start_layer = self.num_layers // 3
            self.end_layer = 2 * self.num_layers // 3

        self.start_layer = max(0, self.start_layer)
        self.end_layer = min(self.num_layers, self.end_layer)

        num_range_layers = self.end_layer - self.start_layer

        # Vectors indexed by (injection_point, layer_idx)
        self.vectors = {}
        for ip in self.config.injection_points:
            self.vectors[ip.value] = [
                mx.random.normal((self.hidden_size,)) * self.config.init_scale
                for _ in range(num_range_layers)
            ]

    def get_vector(
        self,
        layer_idx: int,
        injection_point: InjectionPoint,
    ) -> Optional[Any]:
        if injection_point not in self.config.injection_points:
            return None
        if layer_idx < self.start_layer or layer_idx >= self.end_layer:
            return None
        vector_idx = layer_idx - self.start_layer
        return self.vectors[injection_point.value][vector_idx]

    def get_affected_layers(self) -> List[int]:
        return list(range(self.start_layer, self.end_layer))

    def parameters(self) -> Dict[str, Any]:
        params = {}
        for ip, vecs in self.vectors.items():
            for i, v in enumerate(vecs):
                params[f"vector_{ip}_{i}"] = v
        return params

    def update_parameters(self, new_params: Dict[str, Any]) -> None:
        for ip in self.vectors.keys():
            for i in range(len(self.vectors[ip])):
                key = f"vector_{ip}_{i}"
                if key in new_params:
                    self.vectors[ip][i] = new_params[key]

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"hidden_size={self.hidden_size}, "
            f"layer_range=[{self.start_layer}, {self.end_layer}), "
            f"injection_points={len(self.config.injection_points)}, "
            f"num_params={self.get_num_parameters():,})"
        )
