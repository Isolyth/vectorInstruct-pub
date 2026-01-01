"""PyTorch + CUDA backend implementation."""

from typing import Any, Dict, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from safetensors.torch import save_file

from .base import BackendBase


def _get_quantization_config(quantization: str) -> Optional[BitsAndBytesConfig]:
    """Create BitsAndBytesConfig for the specified quantization type."""
    if quantization == "none":
        return None
    elif quantization == "int8":
        return BitsAndBytesConfig(
            load_in_8bit=True,
        )
    elif quantization == "int4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False,
        )
    elif quantization == "int4_dq":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,  # Double quantization saves more memory
        )
    else:
        print(f"Warning: Unknown quantization '{quantization}', using none")
        return None


class TorchCUDABackend(BackendBase):
    """PyTorch + CUDA backend implementation."""

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
            # Print available VRAM
            total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            free_mem = (torch.cuda.get_device_properties(0).total_memory -
                       torch.cuda.memory_allocated(0)) / 1024**3
            print(f"VRAM: {free_mem:.1f}GB free / {total_mem:.1f}GB total")
        else:
            print("CUDA not available, using CPU")

    def load_model(self, model_path: str, **kwargs) -> torch.nn.Module:
        """Load a HuggingFace model with optional quantization."""
        torch_dtype_str = kwargs.get("torch_dtype", "bfloat16")
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(torch_dtype_str, torch.bfloat16)

        # Get quantization config
        quantization = kwargs.get("quantization", "none")
        quantization_config = _get_quantization_config(quantization)

        if quantization_config:
            print(f"Loading model with {quantization} quantization...")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=quantization_config,
                device_map=kwargs.get("device_map", "auto"),
                trust_remote_code=kwargs.get("trust_remote_code", True),
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
                device_map=kwargs.get("device_map", "auto"),
                trust_remote_code=kwargs.get("trust_remote_code", True),
            )

        return model

    def load_tokenizer(self, model_path: str, **kwargs) -> Any:
        """Load a HuggingFace tokenizer."""
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=kwargs.get("trust_remote_code", True),
        )
        return tokenizer

    def create_tensor(
        self,
        shape: tuple,
        dtype: str,
        init: str = "zeros",
    ) -> torch.nn.Parameter:
        """Create a tensor parameter."""
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        t_dtype = dtype_map.get(dtype, torch.float32)

        if init == "zeros":
            tensor = torch.zeros(shape, dtype=t_dtype)
        elif init == "normal":
            tensor = torch.randn(shape, dtype=t_dtype) * 0.01
        else:
            tensor = torch.zeros(shape, dtype=t_dtype)

        return torch.nn.Parameter(tensor.to(self.device))

    def save_tensors(self, tensors: Dict[str, torch.Tensor], path: str) -> None:
        """Save tensors to SafeTensors format."""
        # Ensure all tensors are on CPU for saving
        cpu_tensors = {k: v.cpu() for k, v in tensors.items()}
        save_file(cpu_tensors, path)

    def get_device(self) -> str:
        """Get the compute device string."""
        return self.device
