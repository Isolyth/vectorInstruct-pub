"""Abstract backend interface."""

from abc import ABC, abstractmethod
from typing import Any, Dict


class BackendBase(ABC):
    """Abstract interface for compute backends."""

    @abstractmethod
    def load_model(self, model_path: str, **kwargs) -> Any:
        """Load a model."""
        pass

    @abstractmethod
    def load_tokenizer(self, model_path: str, **kwargs) -> Any:
        """Load a tokenizer."""
        pass

    @abstractmethod
    def create_tensor(self, shape: tuple, dtype: str, init: str = "zeros") -> Any:
        """Create a tensor (for steering vectors)."""
        pass

    @abstractmethod
    def save_tensors(self, tensors: Dict[str, Any], path: str) -> None:
        """Save tensors to SafeTensors format."""
        pass

    @abstractmethod
    def get_device(self) -> str:
        """Get the compute device string."""
        pass
