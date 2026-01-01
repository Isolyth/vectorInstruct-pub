"""Export utilities for steering vectors."""

import json
import os
from typing import Dict, Any, Optional
from pathlib import Path

import torch
from safetensors.torch import save_file, load_file

from .config import Config, VectorConfig, VectorConfigType
from .vectors import SteeringVectorBase, SharedVector, PerLayerVector, LayerRangeVector


def export_steering_vectors(
    steering_vectors: SteeringVectorBase,
    config: Config,
    output_path: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Export trained steering vectors to SafeTensors format.

    Args:
        steering_vectors: Trained steering vector module
        config: Training configuration
        output_path: Path for output .safetensors file
        metadata: Additional metadata to include
    """
    # Get tensor dictionary
    tensors = steering_vectors.to_safetensors_dict()

    # Create metadata
    export_metadata = {
        "model_name": config.model.name_or_path,
        "vector_type": config.vectors.type.value,
        "injection_points": ",".join(p.value for p in config.vectors.injection_points),
        "hidden_size": str(steering_vectors.hidden_size),
        "num_layers": str(steering_vectors.num_layers),
        "init_scale": str(config.vectors.init_scale),
    }

    if config.vectors.layer_range is not None:
        export_metadata["layer_range"] = f"{config.vectors.layer_range[0]},{config.vectors.layer_range[1]}"

    if metadata:
        export_metadata.update({k: str(v) for k, v in metadata.items()})

    # Save with metadata
    save_file(tensors, output_path, metadata=export_metadata)

    # Save human-readable config alongside
    config_path = Path(output_path).with_suffix(".json")
    with open(config_path, "w") as f:
        json.dump(export_metadata, f, indent=2)

    print(f"Exported steering vectors to: {output_path}")
    print(f"Saved config to: {config_path}")


def load_steering_vectors(
    path: str,
    device: str = "cuda",
) -> tuple:
    """Load steering vectors from SafeTensors file.

    Args:
        path: Path to .safetensors file
        device: Device to load tensors to

    Returns:
        Tuple of (steering_vectors, metadata)
    """
    from safetensors import safe_open

    tensors = {}
    with safe_open(path, framework="pt", device=device) as f:
        metadata = f.metadata() or {}
        for key in f.keys():
            tensors[key] = f.get_tensor(key)

    # Reconstruct vector config from metadata
    hidden_size = int(metadata.get("hidden_size", 4096))
    num_layers = int(metadata.get("num_layers", 32))
    vector_type = metadata.get("vector_type", "shared")
    init_scale = float(metadata.get("init_scale", 0.01))

    layer_range = None
    if "layer_range" in metadata:
        start, end = metadata["layer_range"].split(",")
        layer_range = (int(start), int(end))

    injection_points = []
    if "injection_points" in metadata:
        from .config import InjectionPoint
        for p in metadata["injection_points"].split(","):
            injection_points.append(InjectionPoint(p))

    vector_config = VectorConfig(
        type=VectorConfigType(vector_type),
        layer_range=layer_range,
        injection_points=injection_points,
        init_scale=init_scale,
    )

    # Create appropriate vector class
    vector_classes = {
        VectorConfigType.SHARED: SharedVector,
        VectorConfigType.PER_LAYER: PerLayerVector,
        VectorConfigType.LAYER_RANGE: LayerRangeVector,
    }

    vector_cls = vector_classes[vector_config.type]
    steering_vectors = vector_cls.from_safetensors_dict(
        tensors, hidden_size, num_layers, vector_config
    )

    return steering_vectors, metadata
