"""Base class for steering vectors."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
import torch
import torch.nn as nn

from ..config import VectorConfig, InjectionPoint


class SteeringVectorBase(nn.Module, ABC):
    """Abstract base class for steering vectors.

    All steering vector implementations must inherit from this class
    and implement the required abstract methods.
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        config: VectorConfig,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.config = config

    @abstractmethod
    def get_vector(
        self,
        layer_idx: int,
        injection_point: InjectionPoint,
    ) -> Optional[torch.Tensor]:
        """Get the steering vector for a given layer and injection point.

        Args:
            layer_idx: Index of the layer (0-indexed)
            injection_point: Where in the layer to inject

        Returns:
            Tensor of shape (hidden_size,) or None if no vector for this location
        """
        pass

    @abstractmethod
    def get_affected_layers(self) -> List[int]:
        """Return list of layer indices that have steering vectors."""
        pass

    def to_safetensors_dict(self) -> Dict[str, torch.Tensor]:
        """Export vectors to a dictionary for SafeTensors serialization.

        Returns:
            Dictionary mapping parameter names to tensors
        """
        return {name: param.data.clone() for name, param in self.named_parameters()}

    @classmethod
    def from_safetensors_dict(
        cls,
        tensors: Dict[str, torch.Tensor],
        hidden_size: int,
        num_layers: int,
        config: VectorConfig,
    ) -> "SteeringVectorBase":
        """Load steering vectors from a SafeTensors dictionary.

        Args:
            tensors: Dictionary of parameter name to tensor
            hidden_size: Model hidden dimension
            num_layers: Number of model layers
            config: Vector configuration

        Returns:
            Initialized steering vector module with loaded weights
        """
        instance = cls(hidden_size, num_layers, config)
        state_dict = instance.state_dict()

        for name, tensor in tensors.items():
            if name in state_dict:
                state_dict[name] = tensor

        instance.load_state_dict(state_dict)
        return instance

    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"hidden_size={self.hidden_size}, "
            f"num_layers={self.num_layers}, "
            f"num_params={self.get_num_parameters():,})"
        )
