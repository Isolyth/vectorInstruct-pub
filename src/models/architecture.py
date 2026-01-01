"""Model architecture detection for various HuggingFace models."""

from dataclasses import dataclass
from typing import List
from transformers import PreTrainedModel


@dataclass
class ArchitectureInfo:
    """Contains model architecture information for hook registration."""
    layers_attr: str  # Attribute path to layers list (e.g., "model.layers")
    attention_attr: str  # Attribute name for attention module within a layer
    mlp_attr: str  # Attribute name for MLP module within a layer
    hidden_size: int
    num_layers: int
    model_type: str


# Mapping of model types to their architecture details
# Format: (layers_attr, attention_attr, mlp_attr)
ARCHITECTURE_MAP = {
    # Qwen family
    "qwen3": ("model.layers", "self_attn", "mlp"),
    "qwen2": ("model.layers", "self_attn", "mlp"),
    "qwen2_moe": ("model.layers", "self_attn", "mlp"),
    # LLaMA family
    "llama": ("model.layers", "self_attn", "mlp"),
    # Mistral family
    "mistral": ("model.layers", "self_attn", "mlp"),
    "mixtral": ("model.layers", "self_attn", "block_sparse_moe"),
    # GPT-2 family
    "gpt2": ("transformer.h", "attn", "mlp"),
    # GPT-NeoX / Pythia
    "gpt_neox": ("gpt_neox.layers", "attention", "mlp"),
    # Phi family
    "phi": ("model.layers", "self_attn", "mlp"),
    "phi3": ("model.layers", "self_attn", "mlp"),
    # Falcon
    "falcon": ("transformer.h", "self_attention", "mlp"),
    # OPT
    "opt": ("model.decoder.layers", "self_attn", "fc1"),  # OPT uses fc1/fc2 not mlp
    # Gemma
    "gemma": ("model.layers", "self_attn", "mlp"),
    "gemma2": ("model.layers", "self_attn", "mlp"),
    # StableLM
    "stablelm": ("model.layers", "self_attn", "mlp"),
}


def get_nested_attr(obj, attr_path: str):
    """Get a nested attribute from an object using dot notation."""
    attrs = attr_path.split(".")
    for attr in attrs:
        obj = getattr(obj, attr)
    return obj


def detect_architecture(model: PreTrainedModel) -> ArchitectureInfo:
    """Detect architecture from a HuggingFace model.

    Args:
        model: A pretrained HuggingFace model

    Returns:
        ArchitectureInfo containing layer paths and model dimensions

    Raises:
        ValueError: If the model architecture is not supported
    """
    config = model.config
    model_type = getattr(config, "model_type", "").lower()

    if model_type not in ARCHITECTURE_MAP:
        # Try to find a matching prefix
        for known_type in ARCHITECTURE_MAP:
            if model_type.startswith(known_type):
                model_type = known_type
                break
        else:
            supported = ", ".join(sorted(ARCHITECTURE_MAP.keys()))
            raise ValueError(
                f"Unsupported model type: '{model_type}'. "
                f"Supported types: {supported}"
            )

    layers_attr, attn_attr, mlp_attr = ARCHITECTURE_MAP[model_type]

    # Get hidden size - different models use different attribute names
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(config, "n_embd", None)  # GPT-2 style
    if hidden_size is None:
        hidden_size = getattr(config, "d_model", None)  # T5 style
    if hidden_size is None:
        raise ValueError(f"Could not determine hidden_size for model type '{model_type}'")

    # Get number of layers
    num_layers = getattr(config, "num_hidden_layers", None)
    if num_layers is None:
        num_layers = getattr(config, "n_layer", None)  # GPT-2 style
    if num_layers is None:
        raise ValueError(f"Could not determine num_layers for model type '{model_type}'")

    return ArchitectureInfo(
        layers_attr=layers_attr,
        attention_attr=attn_attr,
        mlp_attr=mlp_attr,
        hidden_size=hidden_size,
        num_layers=num_layers,
        model_type=model_type,
    )


def get_layers(model: PreTrainedModel, arch_info: ArchitectureInfo) -> List:
    """Get the list of transformer layers from the model."""
    return list(get_nested_attr(model, arch_info.layers_attr))


def get_layer_attention(layer, arch_info: ArchitectureInfo):
    """Get the attention module from a layer."""
    return getattr(layer, arch_info.attention_attr)


def get_layer_mlp(layer, arch_info: ArchitectureInfo):
    """Get the MLP module from a layer."""
    return getattr(layer, arch_info.mlp_attr)
