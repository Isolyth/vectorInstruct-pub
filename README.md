## Quick Start

### Requirements

```bash
pip install torch transformers safetensors typer pydantic
```

### Running Evaluations

Navigate to the `src/` directory and use the CLI:

```bash
cd src
```

## CLI Commands

### Evaluate a Single Vector Set

```bash
# Basic evaluation (enters interactive mode)
python -m cli evaluate ../Vectors/RUN1-L2LOSS

# With a specific prompt
python -m cli evaluate ../Vectors/RUN1-L2LOSS -p "Explain quantum computing"

# Explicitly enter interactive mode
python -m cli evaluate ../Vectors/RUN1-L2LOSS --interactive

# Specify model (default: Qwen/Qwen3-4B-Base)
python -m cli evaluate ../Vectors/RUN1-L2LOSS -m "Qwen/Qwen3-4B-Base"

# Specify backend
python -m cli evaluate ../Vectors/RUN1-L2LOSS --backend torch_cuda
```

### Compare Two Vector Sets

```bash
# Compare two runs side-by-side
python -m cli compare ../Vectors/RUN1-L2LOSS ../Vectors/RUN2-NORM

# With custom labels
python -m cli compare ../Vectors/RUN1-L2LOSS ../Vectors/RUN10-ALLINJECT-100-15E \
    --label-a "L2 Loss" --label-b "All Inject"
```

### Get Vector Info

```bash
# Show metadata and parameters
python -m cli info ../Vectors/RUN1-L2LOSS/outputs/steering_vectors.safetensors
```

## Evaluating Each Run

### Single Injection Point Runs (residual_stream only)

```bash
# RUN1-L2LOSS - Baseline with L2 regularization
python -m cli evaluate ../Vectors/RUN1-L2LOSS

# RUN2-NORM - Norm-based regularization
python -m cli evaluate ../Vectors/RUN2-NORM

# RUN3-20k+0008L2 - Larger dataset
python -m cli evaluate ../Vectors/RUN3-20k+0008L2

# RUN4-20k+norm - Larger dataset with norm reg
python -m cli evaluate ../Vectors/RUN4-20k+norm

# RUN5-1250L2 - Small dataset
python -m cli evaluate ../Vectors/RUN5-1250L2
```

### Multi-Injection Point Runs (all three points)

```bash
# RUN6-ALLINJECT - All injection points, 5K samples
python -m cli evaluate ../Vectors/RUN6-ALLINJECT

# RUN7-ALLINJECT-20K - All injection points, 20K samples
python -m cli evaluate ../Vectors/RUN7-ALLINJECT-20K

# RUN8-ALLINJECT-20K-SHUFFLE - Shuffled data
python -m cli evaluate ../Vectors/RUN8-ALLINJECT-20K-SHUFFLE

# RUN9-ALLINJECT-100 - Minimal 100 samples
python -m cli evaluate ../Vectors/RUN9-ALLINJECT-100

# RUN10-ALLINJECT-100-15E - 100 samples, 15 epochs
python -m cli evaluate ../Vectors/RUN10-ALLINJECT-100-15E

# RUN11-BIGMAG - High magnitude vectors
python -m cli evaluate ../Vectors/RUN11-BIGMAG
```

### Evaluating Checkpoints

Each run may contain intermediate checkpoints. To evaluate a specific checkpoint:

```bash
# Evaluate checkpoint at step 1000
python -m cli evaluate ../Vectors/RUN1-L2LOSS/outputs/checkpoint-1000

# Compare checkpoints
python -m cli compare \
    ../Vectors/RUN1-L2LOSS/outputs/checkpoint-500 \
    ../Vectors/RUN1-L2LOSS/outputs/checkpoint-3500 \
    --label-a "Step 500" --label-b "Step 3500"
```

## Vector File Locations

The CLI automatically resolves vector paths. It checks in order:
1. Direct `.safetensors` file path
2. `{run_dir}/outputs/steering_vectors.safetensors`
3. `{run_dir}/steering_vectors.safetensors`

Most runs store final vectors in:
- `Vectors/{RUN_NAME}/outputs/steering_vectors.safetensors`

Runs like RUN10 and RUN11 store them directly in:
- `Vectors/{RUN_NAME}/steering_vectors.safetensors`

## Notes

- All vectors were trained on `Qwen/Qwen3-4B-Base`
- Default quantization: int8 (reduces VRAM usage)
- MLX backend support exists but may be outdated
- Plots for each run are stored in `Vectors/{RUN_NAME}/plots/`
