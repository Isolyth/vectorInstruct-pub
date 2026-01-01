"""Command-line interface for VectorInstruct."""

from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(
    name="vector-instruct",
    help="Train steering vectors on frozen language models for instruction-tuning",
    add_completion=False,
    pretty_exceptions_enable=False,  # Disable rich tracebacks
)


def _resolve_vectors_path(run_or_vectors: str) -> Path:
    """Resolve a run directory or vectors file path to the actual vectors file."""
    run_or_vectors_path = Path(run_or_vectors)
    vectors_path = None

    # Direct .safetensors file
    if run_or_vectors_path.suffix == ".safetensors" and run_or_vectors_path.exists():
        vectors_path = run_or_vectors_path
    # Run directory with outputs/steering_vectors.safetensors
    elif (run_or_vectors_path / "outputs" / "steering_vectors.safetensors").exists():
        vectors_path = run_or_vectors_path / "outputs" / "steering_vectors.safetensors"
    # Run directory with steering_vectors.safetensors directly
    elif (run_or_vectors_path / "steering_vectors.safetensors").exists():
        vectors_path = run_or_vectors_path / "steering_vectors.safetensors"
    # Check in analysis/ablations for ablated runs
    elif (Path("analysis/ablations") / run_or_vectors / "outputs" / "steering_vectors.safetensors").exists():
        vectors_path = Path("analysis/ablations") / run_or_vectors / "outputs" / "steering_vectors.safetensors"

    return vectors_path


@app.command()
def train(
    config: Path = typer.Option(
        Path("configs/default.yaml"),
        "--config", "-c",
        help="Path to configuration file",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model", "-m",
        help="Override model name/path",
    ),
    dataset: Optional[str] = typer.Option(
        None,
        "--dataset", "-d",
        help="Override dataset name",
    ),
    output_dir: Optional[str] = typer.Option(
        None,
        "--output", "-o",
        help="Override output directory",
    ),
    vector_type: Optional[str] = typer.Option(
        None,
        "--vector-type", "-v",
        help="Vector type: shared, per_layer, layer_range",
    ),
    learning_rate: Optional[float] = typer.Option(
        None,
        "--lr",
        help="Learning rate",
    ),
    epochs: Optional[int] = typer.Option(
        None,
        "--epochs", "-e",
        help="Number of training epochs",
    ),
    batch_size: Optional[int] = typer.Option(
        None,
        "--batch-size", "-b",
        help="Batch size",
    ),
    max_seq_length: Optional[int] = typer.Option(
        None,
        "--max-seq-length",
        help="Maximum sequence length",
    ),
    quantization: Optional[str] = typer.Option(
        None,
        "--quant", "-q",
        help="Quantization: none, int8, int4, int4_dq (4-bit recommended for low VRAM)",
    ),
    max_samples: Optional[int] = typer.Option(
        None,
        "--max-samples", "-n",
        help="Limit dataset to N samples (for faster testing)",
    ),
    backend: Optional[str] = typer.Option(
        None,
        "--backend",
        help="Backend: torch_cuda or mlx",
    ),
):
    """Train steering vectors on a frozen language model."""
    from .config import Config, VectorConfigType, QuantizationType, Backend
    from .train import train as run_training

    # Load or create config
    if config.exists():
        cfg = Config.from_yaml(str(config))
        typer.echo(f"Loaded config from: {config}")
    else:
        cfg = Config()
        typer.echo("Using default configuration")

    # Apply CLI overrides
    if model:
        cfg.model.name_or_path = model
    if dataset:
        cfg.data.dataset_name = dataset
    if output_dir:
        cfg.training.output_dir = output_dir
    if vector_type:
        cfg.vectors.type = VectorConfigType(vector_type)
    if learning_rate:
        cfg.training.learning_rate = learning_rate
    if epochs:
        cfg.training.num_epochs = epochs
    if batch_size:
        cfg.training.batch_size = batch_size
    if max_seq_length:
        cfg.data.max_seq_length = max_seq_length
    if quantization:
        cfg.model.quantization = QuantizationType(quantization)
    if max_samples:
        cfg.data.max_samples = max_samples
    if backend:
        cfg.training.backend = Backend(backend)

    typer.echo(f"\nTraining Configuration:")
    typer.echo(f"  Backend: {cfg.training.backend.value}")
    typer.echo(f"  Model: {cfg.model.name_or_path}")
    typer.echo(f"  Quantization: {cfg.model.quantization.value}")
    typer.echo(f"  Dataset: {cfg.data.dataset_name}")
    typer.echo(f"  Vector type: {cfg.vectors.type.value}")
    typer.echo(f"  Learning rate: {cfg.training.learning_rate}")
    typer.echo(f"  Epochs: {cfg.training.num_epochs}")
    typer.echo(f"  Output: {cfg.training.output_dir}")

    run_training(cfg)


@app.command()
def evaluate(
    run_or_vectors: str = typer.Argument(
        ...,
        help="Run directory (e.g., RUN6-ALLINJECT) or path to .safetensors file",
    ),
    model: str = typer.Option(
        "Qwen/Qwen3-4B-Base",
        "--model", "-m",
        help="Model to evaluate with",
    ),
    prompt: Optional[str] = typer.Option(
        None,
        "--prompt", "-p",
        help="Single prompt to test (otherwise interactive mode)",
    ),
    interactive: bool = typer.Option(
        False,
        "--interactive", "-i",
        help="Run in interactive mode",
    ),
    backend: str = typer.Option(
        "auto",
        "--backend", "-b",
        help="Backend: auto, torch_cuda, or mlx",
    ),
):
    """Evaluate steering vectors with text generation.

    Examples:
        # Use a run directory
        python -m vector_instruct.cli evaluate RUN6-ALLINJECT

        # Use a specific vectors file
        python -m vector_instruct.cli evaluate outputs/steering_vectors.safetensors

        # With a prompt
        python -m vector_instruct.cli evaluate RUN6-ALLINJECT -p "Hello, how are you?"
    """
    from .evaluate import evaluate as run_evaluate

    vectors_path = _resolve_vectors_path(run_or_vectors)

    if vectors_path is None or not vectors_path.exists():
        typer.echo(f"Error: Could not find vectors for: {run_or_vectors}", err=True)
        typer.echo("Checked:", err=True)
        typer.echo(f"  - {run_or_vectors} (as .safetensors file)", err=True)
        typer.echo(f"  - {run_or_vectors}/outputs/steering_vectors.safetensors", err=True)
        typer.echo(f"  - {run_or_vectors}/steering_vectors.safetensors", err=True)
        typer.echo(f"  - analysis/ablations/{run_or_vectors}/outputs/steering_vectors.safetensors", err=True)
        raise typer.Exit(1)

    typer.echo(f"Loading vectors from: {vectors_path}")
    typer.echo(f"Using model: {model}")

    # Auto-detect backend
    selected_backend = backend
    if backend == "auto":
        try:
            import mlx.core
            selected_backend = "mlx"
            typer.echo("Auto-detected backend: MLX (Apple Silicon)")
        except ImportError:
            selected_backend = "torch_cuda"
            typer.echo("Auto-detected backend: PyTorch/CUDA")
    else:
        typer.echo(f"Using backend: {selected_backend}")

    run_evaluate(
        model_name=model,
        vectors_path=str(vectors_path),
        prompt=prompt,
        interactive=interactive or prompt is None,
        backend=selected_backend,
    )


@app.command()
def compare(
    vectors_a: str = typer.Argument(
        ...,
        help="First vectors: run directory or .safetensors file",
    ),
    vectors_b: str = typer.Argument(
        ...,
        help="Second vectors: run directory or .safetensors file",
    ),
    model: str = typer.Option(
        "Qwen/Qwen3-4B-Base",
        "--model", "-m",
        help="Model to evaluate with",
    ),
    label_a: str = typer.Option(
        None,
        "--label-a", "-la",
        help="Label for first vectors (default: derived from path)",
    ),
    label_b: str = typer.Option(
        None,
        "--label-b", "-lb",
        help="Label for second vectors (default: derived from path)",
    ),
    backend: str = typer.Option(
        "auto",
        "--backend", "-B",
        help="Backend: auto, torch_cuda, or mlx",
    ),
):
    """Compare two sets of steering vectors side-by-side.

    Examples:
        # Compare two runs
        python -m vector_instruct.cli compare RUN6-ALLINJECT RUN7-RESIDUAL

        # Compare with custom labels
        python -m vector_instruct.cli compare RUN6 RUN7 -la "All Inject" -lb "Residual Only"

        # Compare specific .safetensors files
        python -m vector_instruct.cli compare run1/vectors.safetensors run2/vectors.safetensors
    """
    from .evaluate import evaluate_dual

    # Resolve paths
    path_a = _resolve_vectors_path(vectors_a)
    path_b = _resolve_vectors_path(vectors_b)

    if path_a is None or not path_a.exists():
        typer.echo(f"Error: Could not find vectors for: {vectors_a}", err=True)
        raise typer.Exit(1)
    if path_b is None or not path_b.exists():
        typer.echo(f"Error: Could not find vectors for: {vectors_b}", err=True)
        raise typer.Exit(1)

    # Derive labels from paths if not provided
    if label_a is None:
        label_a = Path(vectors_a).stem if vectors_a.endswith(".safetensors") else vectors_a
    if label_b is None:
        label_b = Path(vectors_b).stem if vectors_b.endswith(".safetensors") else vectors_b

    typer.echo(f"Loading vectors [{label_a}]: {path_a}")
    typer.echo(f"Loading vectors [{label_b}]: {path_b}")
    typer.echo(f"Using model: {model}")

    # Auto-detect backend
    selected_backend = backend
    if backend == "auto":
        try:
            import mlx.core
            selected_backend = "mlx"
            typer.echo("Auto-detected backend: MLX (Apple Silicon)")
        except ImportError:
            selected_backend = "torch_cuda"
            typer.echo("Auto-detected backend: PyTorch/CUDA")
    else:
        typer.echo(f"Using backend: {selected_backend}")

    evaluate_dual(
        model_name=model,
        vectors_path_a=str(path_a),
        vectors_path_b=str(path_b),
        label_a=label_a,
        label_b=label_b,
        backend=selected_backend,
    )


@app.command()
def export(
    checkpoint: Path = typer.Argument(
        ...,
        help="Path to checkpoint directory",
    ),
    output: Path = typer.Option(
        Path("steering_vectors.safetensors"),
        "--output", "-o",
        help="Output file path",
    ),
):
    """Export checkpoint to standalone SafeTensors file."""
    import shutil

    vectors_path = checkpoint / "steering_vectors.safetensors"
    if not vectors_path.exists():
        typer.echo(f"Error: No vectors found at: {vectors_path}", err=True)
        raise typer.Exit(1)

    # Copy vectors file
    shutil.copy(vectors_path, output)

    # Copy config if exists
    config_path = checkpoint / "steering_vectors.json"
    if config_path.exists():
        shutil.copy(config_path, output.with_suffix(".json"))

    typer.echo(f"Exported to: {output}")


@app.command()
def info(
    vectors: Path = typer.Argument(
        ...,
        help="Path to steering vectors .safetensors file",
    ),
):
    """Show information about exported steering vectors."""
    from safetensors import safe_open

    if not vectors.exists():
        typer.echo(f"Error: File not found: {vectors}", err=True)
        raise typer.Exit(1)

    with safe_open(str(vectors), framework="pt") as f:
        metadata = f.metadata() or {}
        keys = list(f.keys())

    typer.echo(f"\nSteering Vectors: {vectors}")
    typer.echo("=" * 50)

    typer.echo("\nMetadata:")
    for key, value in metadata.items():
        typer.echo(f"  {key}: {value}")

    typer.echo(f"\nParameters: {len(keys)}")
    for key in keys:
        typer.echo(f"  - {key}")


@app.command()
def init(
    output: Path = typer.Option(
        Path("configs/config.yaml"),
        "--output", "-o",
        help="Output config file path",
    ),
):
    """Create a default configuration file."""
    from .config import Config

    output.parent.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    cfg.to_yaml(str(output))

    typer.echo(f"Created default config at: {output}")


def main():
    """Entry point for CLI."""
    app()


if __name__ == "__main__":
    main()
