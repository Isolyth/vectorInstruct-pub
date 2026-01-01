"""Configuration system using Pydantic."""

from enum import Enum
from typing import Optional, List, Tuple
from pydantic import BaseModel, Field


class Backend(str, Enum):
    """Compute backend selection."""
    TORCH_CUDA = "torch_cuda"
    MLX = "mlx"


class InjectionPoint(str, Enum):
    """Where to inject steering vectors in the forward pass."""
    RESIDUAL_STREAM = "residual_stream"  # Between layers (after full layer)
    AFTER_ATTENTION = "after_attention"  # After attention computation
    AFTER_MLP = "after_mlp"  # After MLP block


class VectorConfigType(str, Enum):
    """Type of steering vector configuration."""
    SHARED = "shared"  # Single vector across all layers
    PER_LAYER = "per_layer"  # One vector per layer
    LAYER_RANGE = "layer_range"  # Vectors for specific layer ranges


class QuantizationType(str, Enum):
    """Model quantization options."""
    NONE = "none"  # No quantization (full precision)
    INT8 = "int8"  # 8-bit quantization
    INT4 = "int4"  # 4-bit quantization (NF4)
    INT4_DQ = "int4_dq"  # 4-bit with double quantization


class VectorConfig(BaseModel):
    """Configuration for steering vectors."""
    type: VectorConfigType = VectorConfigType.SHARED
    layer_range: Optional[Tuple[int, int]] = None  # For layer_range type: [start, end)
    injection_points: List[InjectionPoint] = Field(
        default_factory=lambda: [InjectionPoint.RESIDUAL_STREAM]
    )
    init_scale: float = 0.01  # Initial vector magnitude for random init
    l2_weight: float = 0.01  # L2 regularization weight on vector magnitude
    normalize: bool = False  # Normalize vectors to unit norm after each step


class ModelConfig(BaseModel):
    """Configuration for the base model."""
    name_or_path: str = "Qwen/Qwen3-4B-Base"
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"
    trust_remote_code: bool = True
    quantization: QuantizationType = QuantizationType.NONE  # Quantization for lower VRAM


class DataConfig(BaseModel):
    """Configuration for dataset processing."""
    dataset_name: str = "allenai/tulu-3-sft-mixture"
    max_seq_length: int = 2048
    train_split: str = "train"
    num_workers: int = 4
    sliding_window_overlap: float = 0.1  # 10% overlap for sliding window
    max_samples: Optional[int] = None  # Limit dataset size (None = use all)
    shuffle: bool = False  # Shuffle dataset before selecting max_samples


class TrainingConfig(BaseModel):
    """Configuration for training."""
    backend: Backend = Backend.TORCH_CUDA
    learning_rate: float = 1e-4
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    save_steps: int = 500
    eval_steps: int = 100
    logging_steps: int = 10
    output_dir: str = "./outputs"
    seed: int = 42


class Config(BaseModel):
    """Main configuration container."""
    model: ModelConfig = Field(default_factory=ModelConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    vectors: VectorConfig = Field(default_factory=VectorConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from YAML file."""
        import yaml
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        import yaml
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)
