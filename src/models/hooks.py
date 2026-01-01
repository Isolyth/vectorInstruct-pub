"""Forward hook implementations for steering vector injection."""

from typing import List, Callable, Optional, TYPE_CHECKING
import torch

from ..config import InjectionPoint
from .architecture import ArchitectureInfo, get_layers, get_layer_attention, get_layer_mlp

if TYPE_CHECKING:
    from ..vectors.base import SteeringVectorBase


class HookHandle:
    """Wrapper for managing registered hooks."""

    def __init__(self, handle):
        self.handle = handle
        self._removed = False

    def remove(self):
        """Remove the hook."""
        if not self._removed:
            self.handle.remove()
            self._removed = True


class SteeringHookManager:
    """Manages forward hooks for steering vector injection.

    This class registers hooks on model layers to add steering vectors
    to the hidden states during forward passes.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        steering_vectors: "SteeringVectorBase",
        arch_info: ArchitectureInfo,
        multiplier: float = 1.0,
    ):
        self.model = model
        self.steering_vectors = steering_vectors
        self.arch_info = arch_info
        self.handles: List[HookHandle] = []
        self._layers = get_layers(model, arch_info)
        self.multiplier = multiplier

    def set_multiplier(self, value: float) -> None:
        """Set the vector multiplier for scaling steering vectors."""
        self.multiplier = value

    def _create_residual_hook(self, layer_idx: int) -> Callable:
        """Create hook for residual stream injection (after full layer).

        This hook adds the steering vector to the hidden states after
        the entire layer computation (attention + MLP + residual connections).
        """
        def hook(module, input, output):
            vector = self.steering_vectors.get_vector(
                layer_idx, InjectionPoint.RESIDUAL_STREAM
            )
            if vector is None:
                return output

            # Get hidden states and match device/dtype
            hidden_states = output[0] if isinstance(output, tuple) else output
            vector = vector.to(device=hidden_states.device, dtype=hidden_states.dtype)

            # Apply multiplier and add vector to all positions: (batch, seq, hidden) + (hidden,)
            scaled_vector = (vector * self.multiplier).unsqueeze(0).unsqueeze(0)
            if isinstance(output, tuple):
                modified = hidden_states + scaled_vector
                return (modified,) + output[1:]
            else:
                return output + scaled_vector

        return hook

    def _create_attention_hook(self, layer_idx: int) -> Callable:
        """Create hook for post-attention injection.

        This hook adds the steering vector after the attention computation
        but before the MLP and residual connections.
        """
        def hook(module, input, output):
            vector = self.steering_vectors.get_vector(
                layer_idx, InjectionPoint.AFTER_ATTENTION
            )
            if vector is None:
                return output

            hidden_states = output[0] if isinstance(output, tuple) else output
            vector = vector.to(device=hidden_states.device, dtype=hidden_states.dtype)

            scaled_vector = (vector * self.multiplier).unsqueeze(0).unsqueeze(0)
            if isinstance(output, tuple):
                modified = hidden_states + scaled_vector
                return (modified,) + output[1:]
            return output + scaled_vector

        return hook

    def _create_mlp_hook(self, layer_idx: int) -> Callable:
        """Create hook for post-MLP injection.

        This hook adds the steering vector after the MLP computation
        but before the residual connection.
        """
        def hook(module, input, output):
            vector = self.steering_vectors.get_vector(
                layer_idx, InjectionPoint.AFTER_MLP
            )
            if vector is None:
                return output

            hidden_states = output[0] if isinstance(output, tuple) else output
            vector = vector.to(device=hidden_states.device, dtype=hidden_states.dtype)

            scaled_vector = (vector * self.multiplier).unsqueeze(0).unsqueeze(0)
            if isinstance(output, tuple):
                return (output[0] + scaled_vector,) + output[1:]
            return output + scaled_vector

        return hook

    def register_hooks(self) -> None:
        """Register all hooks based on steering vector configuration."""
        self.remove_hooks()  # Clear any existing hooks

        injection_points = self.steering_vectors.config.injection_points
        affected_layers = self.steering_vectors.get_affected_layers()

        for layer_idx in affected_layers:
            if layer_idx >= len(self._layers):
                continue

            layer = self._layers[layer_idx]

            for injection_point in injection_points:
                if injection_point == InjectionPoint.RESIDUAL_STREAM:
                    hook_fn = self._create_residual_hook(layer_idx)
                    handle = layer.register_forward_hook(hook_fn)
                    self.handles.append(HookHandle(handle))

                elif injection_point == InjectionPoint.AFTER_ATTENTION:
                    attn_module = get_layer_attention(layer, self.arch_info)
                    hook_fn = self._create_attention_hook(layer_idx)
                    handle = attn_module.register_forward_hook(hook_fn)
                    self.handles.append(HookHandle(handle))

                elif injection_point == InjectionPoint.AFTER_MLP:
                    mlp_module = get_layer_mlp(layer, self.arch_info)
                    hook_fn = self._create_mlp_hook(layer_idx)
                    handle = mlp_module.register_forward_hook(hook_fn)
                    self.handles.append(HookHandle(handle))

    def remove_hooks(self) -> None:
        """Remove all registered hooks."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def __enter__(self):
        """Context manager entry - register hooks."""
        self.register_hooks()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - remove hooks."""
        self.remove_hooks()
        return False
