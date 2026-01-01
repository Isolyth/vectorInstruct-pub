"""MLX backend for Apple Silicon.

Note: MLX does not have PyTorch-style register_forward_hook.
This implementation uses model layer wrapping instead.
"""

from typing import Any, Dict, Optional
import numpy as np


class MLXBackend:
    """MLX backend for Apple Silicon.

    This backend wraps model layers to inject steering vectors
    since MLX doesn't support forward hooks.
    """

    def __init__(self):
        try:
            import mlx.core as mx
            import mlx.nn as nn
            self.mx = mx
            self.nn = nn
            self._available = True
        except ImportError:
            self._available = False
            print("Warning: MLX not available. Install with: pip install mlx mlx-lm")

    @property
    def available(self) -> bool:
        return self._available

    def load_model(self, model_path: str, **kwargs) -> Any:
        """Load model using mlx-lm."""
        if not self._available:
            raise RuntimeError("MLX is not available")

        from mlx_lm import load
        model, tokenizer = load(model_path)
        return model, tokenizer

    def load_tokenizer(self, model_path: str, **kwargs) -> Any:
        """Load tokenizer - included in load_model for MLX."""
        if not self._available:
            raise RuntimeError("MLX is not available")

        from mlx_lm import load
        _, tokenizer = load(model_path)
        return tokenizer

    def create_tensor(
        self,
        shape: tuple,
        dtype: str,
        init: str = "zeros",
    ) -> Any:
        """Create an MLX array."""
        if not self._available:
            raise RuntimeError("MLX is not available")

        dtype_map = {
            "float32": self.mx.float32,
            "float16": self.mx.float16,
            "bfloat16": self.mx.bfloat16,
        }
        mx_dtype = dtype_map.get(dtype, self.mx.float32)

        if init == "zeros":
            return self.mx.zeros(shape, dtype=mx_dtype)
        elif init == "normal":
            return self.mx.random.normal(shape, dtype=mx_dtype) * 0.01
        return self.mx.zeros(shape, dtype=mx_dtype)

    def save_tensors(self, tensors: Dict[str, Any], path: str) -> None:
        """Save MLX arrays to SafeTensors format."""
        if not self._available:
            raise RuntimeError("MLX is not available")

        from safetensors.numpy import save_file

        # Convert mx.array to numpy
        np_tensors = {k: np.array(v) for k, v in tensors.items()}
        save_file(np_tensors, path)

    def get_device(self) -> str:
        """Get the compute device string."""
        return "mps" if self._available else "cpu"


class SteerableLayer:
    """Wrapper around an MLX layer that adds steering.

    Since MLX doesn't have hooks, we wrap layers to inject
    steering vectors during forward pass.
    """

    def __init__(self, original_layer, steering_vector, layer_idx: int, multiplier: float = 1.0):
        self.original_layer = original_layer
        self.steering_vector = steering_vector
        self.layer_idx = layer_idx
        self.multiplier = multiplier

    def __call__(self, hidden_states, *args, **kwargs):
        """Forward pass with steering injection."""
        import mlx.core as mx

        # Run original layer
        output = self.original_layer(hidden_states, *args, **kwargs)

        # Inject steering vector with multiplier
        if self.steering_vector is not None:
            scaled_vector = self.steering_vector * self.multiplier
            if isinstance(output, tuple):
                hidden_states = output[0]
                # Add vector to all positions: (batch, seq, hidden)
                hidden_states = hidden_states + scaled_vector
                output = (hidden_states,) + output[1:]
            else:
                output = output + scaled_vector

        return output


class MLXSteeringVectorManager:
    """Manages steering vectors for MLX models.

    Since MLX lacks hooks, this class wraps model layers
    to inject steering vectors.
    """

    def __init__(
        self,
        model,
        steering_vectors: list,  # List of mx.array or None per layer
        layers_attr: str = "model.layers",
        multiplier: float = 1.0,
    ):
        self.model = model
        self.steering_vectors = steering_vectors
        self.layers_attr = layers_attr
        self._original_layers = None
        self._wrapped = False
        self.multiplier = multiplier

    def set_multiplier(self, value: float) -> None:
        """Set the vector multiplier. Re-wraps layers if already wrapped."""
        self.multiplier = value
        if self._wrapped:
            self.unwrap_layers()
            self.wrap_layers()

    def wrap_layers(self) -> None:
        """Replace model layers with steerable wrappers."""
        if self._wrapped:
            return

        # Get layers from model
        parts = self.layers_attr.split(".")
        parent = self.model
        for part in parts[:-1]:
            parent = getattr(parent, part)

        layers = getattr(parent, parts[-1])
        self._original_layers = list(layers)

        # Wrap each layer with current multiplier
        wrapped_layers = []
        for i, layer in enumerate(layers):
            vector = self.steering_vectors[i] if i < len(self.steering_vectors) else None
            wrapped = SteerableLayer(layer, vector, i, multiplier=self.multiplier)
            wrapped_layers.append(wrapped)

        # Replace layers
        setattr(parent, parts[-1], wrapped_layers)
        self._wrapped = True

    def unwrap_layers(self) -> None:
        """Restore original layers."""
        if not self._wrapped or self._original_layers is None:
            return

        parts = self.layers_attr.split(".")
        parent = self.model
        for part in parts[:-1]:
            parent = getattr(parent, part)

        setattr(parent, parts[-1], self._original_layers)
        self._wrapped = False

    def update_vectors(self, new_vectors: list) -> None:
        """Update steering vectors (for training)."""
        self.steering_vectors = new_vectors
        if self._wrapped:
            self.unwrap_layers()
            self.wrap_layers()

    def __enter__(self):
        self.wrap_layers()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unwrap_layers()
        return False
