"""MLX training loop for steering vectors."""

import os
from pathlib import Path
from typing import Dict, List, Any, Optional

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm import load as mlx_load
    from mlx_lm.utils import generate
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

from tqdm import tqdm

from .config import Config, VectorConfigType
from .vectors.mlx_vectors import (
    MLXSteeringVectorBase,
    MLXSharedVector,
    MLXPerLayerVector,
    MLXLayerRangeVector,
)
from .data.sharegpt import ShareGPTProcessor
from .export import export_steering_vectors


def get_nested_attr(obj, attr_path: str):
    """Get a nested attribute from an object using dot notation."""
    attrs = attr_path.split(".")
    for attr in attrs:
        obj = getattr(obj, attr)
    return obj


def set_nested_attr(obj, attr_path: str, value):
    """Set a nested attribute on an object using dot notation."""
    attrs = attr_path.split(".")
    for attr in attrs[:-1]:
        obj = getattr(obj, attr)
    setattr(obj, attrs[-1], value)


class MLXSteeringVectorTrainer:
    """Trainer for steering vectors using MLX."""

    def __init__(self, config: Config):
        if not MLX_AVAILABLE:
            raise RuntimeError("MLX is not available. Install with: pip install mlx mlx-lm")

        self.config = config
        self.model = None
        self.tokenizer = None
        self.steering_vectors = None
        self.optimizer = None
        self.global_step = 0
        self.train_data = None

        # MLX model architecture info
        self.layers_attr = "model.layers"
        self.hidden_size = None
        self.num_layers = None

    def setup(self) -> None:
        """Initialize model, vectors, and training components."""
        print("=" * 60)
        print("Setting up MLX Steering Vector Training")
        print("=" * 60)

        # Set random seed
        mx.random.seed(self.config.training.seed)

        # Load model
        print(f"\nLoading model: {self.config.model.name_or_path}")
        self.model, self.tokenizer = mlx_load(self.config.model.name_or_path)

        # Detect architecture
        print("Detecting model architecture...")
        self._detect_architecture()
        print(f"  Hidden size: {self.hidden_size}")
        print(f"  Num layers: {self.num_layers}")

        # Create steering vectors
        print(f"\nCreating steering vectors (type: {self.config.vectors.type.value})")
        self.steering_vectors = self._create_steering_vectors()
        print(f"  Trainable parameters: {self.steering_vectors.get_num_parameters():,}")

        # Setup optimizer
        print("\nSetting up optimizer...")
        self.optimizer = optim.Adam(learning_rate=self.config.training.learning_rate)
        self.opt_state = self.optimizer.init(self.steering_vectors.parameters())

        # Load and process data
        print(f"\nLoading dataset: {self.config.data.dataset_name}")
        self._load_data()

        # Create output directory
        os.makedirs(self.config.training.output_dir, exist_ok=True)

        print("\nSetup complete!")
        print("=" * 60)

    def _detect_architecture(self) -> None:
        """Detect model architecture from MLX model."""
        # Get layers
        layers = get_nested_attr(self.model, self.layers_attr)
        self.num_layers = len(layers)

        # Get hidden size from first layer's attention
        first_layer = layers[0]
        if hasattr(first_layer, 'self_attn'):
            attn = first_layer.self_attn
            if hasattr(attn, 'hidden_size'):
                self.hidden_size = attn.hidden_size
            elif hasattr(attn, 'q_proj'):
                # Infer from projection weight shape
                self.hidden_size = attn.q_proj.weight.shape[1]

        if self.hidden_size is None:
            # Fallback: try to get from model config
            if hasattr(self.model, 'config'):
                self.hidden_size = getattr(self.model.config, 'hidden_size', 4096)
            else:
                self.hidden_size = 4096
                print(f"  Warning: Could not detect hidden_size, using default {self.hidden_size}")

    def _create_steering_vectors(self) -> MLXSteeringVectorBase:
        """Create steering vector module based on config."""
        vector_classes = {
            VectorConfigType.SHARED: MLXSharedVector,
            VectorConfigType.PER_LAYER: MLXPerLayerVector,
            VectorConfigType.LAYER_RANGE: MLXLayerRangeVector,
        }

        vector_cls = vector_classes[self.config.vectors.type]
        return vector_cls(
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            config=self.config.vectors,
        )

    def _load_data(self) -> None:
        """Load and process training data."""
        from datasets import load_dataset

        if self.config.data.max_samples:
            print(f"  Limiting to {self.config.data.max_samples} samples")

        # Load dataset
        raw_dataset = load_dataset(
            self.config.data.dataset_name,
            split=self.config.data.train_split,
        )

        if self.config.data.max_samples:
            raw_dataset = raw_dataset.select(
                range(min(self.config.data.max_samples, len(raw_dataset)))
            )

        # Process conversations
        processor = ShareGPTProcessor(
            tokenizer=self.tokenizer,
            max_seq_length=self.config.data.max_seq_length,
            sliding_window_overlap=self.config.data.sliding_window_overlap,
        )

        print("Processing conversations...")
        self.train_data = []
        for item in tqdm(raw_dataset, desc="Processing", unit="conv"):
            messages = item.get("messages", [])
            if messages:
                examples = processor.process_conversation(messages)
                for ex in examples:
                    self.train_data.append({
                        "input_ids": mx.array(ex.input_ids),
                        "labels": mx.array(ex.labels),
                    })

        print(f"Created {len(self.train_data)} training examples")

    def _inject_vectors_into_model(self) -> None:
        """Inject steering vectors into model layers."""
        layers = list(get_nested_attr(self.model, self.layers_attr))
        affected = self.steering_vectors.get_affected_layers()

        for layer_idx in affected:
            if layer_idx < len(layers):
                layer = layers[layer_idx]
                vector = self.steering_vectors.get_vector(
                    layer_idx,
                    self.config.vectors.injection_points[0]
                )
                # Store vector on layer for use in forward pass
                layer._steering_vector = vector

    def _compute_loss(
        self,
        params: Dict[str, mx.array],
        input_ids: mx.array,
        labels: mx.array,
    ) -> mx.array:
        """Compute loss with steering vectors injected.

        This is the function we'll differentiate with respect to params.
        """
        # Update steering vectors with current params
        self.steering_vectors.update_parameters(params)

        # Get model layers
        layers = list(get_nested_attr(self.model, self.layers_attr))
        affected = self.steering_vectors.get_affected_layers()

        # We need to do a manual forward pass to inject vectors
        # Get embeddings
        if hasattr(self.model, 'model'):
            embed_tokens = self.model.model.embed_tokens
            norm = self.model.model.norm
            lm_head = self.model.lm_head
        else:
            embed_tokens = self.model.embed_tokens
            norm = self.model.norm
            lm_head = self.model.lm_head

        # Embed input
        hidden_states = embed_tokens(input_ids)

        # Pass through layers with steering injection
        for layer_idx, layer in enumerate(layers):
            hidden_states = layer(hidden_states)

            # Handle tuple output
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]

            # Inject steering vector after layer
            if layer_idx in affected:
                vector = self.steering_vectors.get_vector(
                    layer_idx,
                    self.config.vectors.injection_points[0]
                )
                if vector is not None:
                    hidden_states = hidden_states + vector

        # Final norm and output
        hidden_states = norm(hidden_states)
        logits = lm_head(hidden_states)

        # Compute cross entropy loss
        # Shift for next token prediction
        shift_logits = logits[..., :-1, :]
        shift_labels = labels[..., 1:]

        # Flatten
        vocab_size = shift_logits.shape[-1]
        shift_logits = shift_logits.reshape(-1, vocab_size)
        shift_labels = shift_labels.reshape(-1)

        # Cross entropy (ignore -100)
        mask = shift_labels != -100
        num_valid = mx.sum(mask)
        if num_valid == 0:
            zero = mx.array(0.0)
            return zero, zero, zero

        # MLX doesn't support boolean indexing, use where instead
        log_probs = nn.log_softmax(shift_logits, axis=-1)

        # Gather the log probs for the correct labels
        indices = mx.clip(shift_labels, 0, vocab_size - 1)  # Clamp -100 to valid range
        gathered = log_probs[mx.arange(shift_labels.shape[0]), indices]

        # Mask out the -100 positions and compute mean over valid only
        masked_loss = mx.where(mask, -gathered, mx.zeros_like(gathered))
        loss = mx.sum(masked_loss) / num_valid

        # L2 regularization
        l2_loss = mx.array(0.0)
        if self.config.vectors.l2_weight > 0:
            for param in params.values():
                l2_loss = l2_loss + mx.sum(param ** 2)
            l2_loss = self.config.vectors.l2_weight * l2_loss

        return loss + l2_loss, loss, l2_loss

    def get_vector_stats(self) -> dict:
        """Get statistics about steering vector magnitudes."""
        magnitudes = []
        for param in self.steering_vectors.parameters().values():
            mag = float(mx.sqrt(mx.sum(param ** 2)))
            magnitudes.append(mag)

        return {
            "min_mag": min(magnitudes) if magnitudes else 0,
            "max_mag": max(magnitudes) if magnitudes else 0,
            "mean_mag": sum(magnitudes) / len(magnitudes) if magnitudes else 0,
        }

    def normalize_vectors(self) -> None:
        """Normalize steering vectors to unit norm."""
        params = self.steering_vectors.parameters()
        new_params = {}
        for key, param in params.items():
            norm = mx.sqrt(mx.sum(param ** 2))
            if norm > 0:
                new_params[key] = param / norm
            else:
                new_params[key] = param
        self.steering_vectors.update_parameters(new_params)
        mx.eval(list(new_params.values()))

    def train_step(self, batch: Dict[str, mx.array]) -> tuple:
        """Execute single training step.

        Returns:
            Tuple of (total_loss, lm_loss, l2_loss)
        """
        input_ids = batch["input_ids"]
        labels = batch["labels"]

        # Add batch dimension if needed
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
            labels = labels[None, :]

        # Compute loss and gradients
        loss_and_grad_fn = nn.value_and_grad(self.steering_vectors, self._compute_loss)

        params = self.steering_vectors.parameters()
        losses, grads = loss_and_grad_fn(params, input_ids, labels)
        total_loss, lm_loss, l2_loss = losses

        # Clip gradients
        grad_norm = mx.sqrt(sum(mx.sum(g ** 2) for g in grads.values()))
        if grad_norm > self.config.training.max_grad_norm:
            scale = self.config.training.max_grad_norm / (grad_norm + 1e-6)
            grads = {k: v * scale for k, v in grads.items()}

        # Update parameters
        self.opt_state, new_params = self.optimizer.apply_gradients(grads, self.opt_state, params)
        self.steering_vectors.update_parameters(new_params)

        mx.eval(total_loss, lm_loss, l2_loss)
        return float(total_loss), float(lm_loss), float(l2_loss)

    def train(self) -> None:
        """Full training loop."""
        print("\nStarting MLX training...")
        print(f"L2 regularization weight: {self.config.vectors.l2_weight}")

        batch_size = self.config.training.batch_size
        accum_steps = self.config.training.gradient_accumulation_steps
        total_loss = 0.0
        step_lm_loss = 0.0
        step_l2_loss = 0.0

        for epoch in range(self.config.training.num_epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{self.config.training.num_epochs}")
            print(f"{'='*60}")

            progress = tqdm(range(0, len(self.train_data), batch_size), desc="Training")

            for step, start_idx in enumerate(progress):
                # Get batch
                end_idx = min(start_idx + batch_size, len(self.train_data))
                batch_items = self.train_data[start_idx:end_idx]

                # Process each item in batch
                batch_total = 0.0
                batch_lm = 0.0
                batch_l2 = 0.0
                for item in batch_items:
                    total, lm, l2 = self.train_step(item)
                    batch_total += total
                    batch_lm += lm
                    batch_l2 += l2

                # Normalize vectors to unit norm if enabled
                if self.config.vectors.normalize:
                    self.normalize_vectors()

                n_items = len(batch_items)
                step_lm_loss += batch_lm / n_items
                step_l2_loss += batch_l2 / n_items
                total_loss += batch_total / n_items
                self.global_step += 1

                # Logging
                if self.global_step % self.config.training.logging_steps == 0:
                    n = self.config.training.logging_steps
                    avg_lm = step_lm_loss / n
                    avg_l2 = step_l2_loss / n
                    stats = self.get_vector_stats()

                    progress.set_postfix({
                        "lm": f"{avg_lm:.4f}",
                        "l2": f"{avg_l2:.4f}",
                        "mag": f"{stats['mean_mag']:.3f}",
                    })
                    step_lm_loss = 0.0
                    step_l2_loss = 0.0

                # Periodic vector stats (every 100 steps)
                if self.global_step % 100 == 0:
                    stats = self.get_vector_stats()
                    tqdm.write(
                        f"  [Step {self.global_step}] "
                        f"Vec magnitude - min: {stats['min_mag']:.4f}, "
                        f"max: {stats['max_mag']:.4f}, "
                        f"mean: {stats['mean_mag']:.4f}"
                    )

                # Save checkpoint
                if self.global_step % self.config.training.save_steps == 0:
                    self.save_checkpoint()

            # End of epoch
            avg_epoch_loss = total_loss / (len(self.train_data) / batch_size)
            print(f"\nEpoch {epoch + 1} complete. Average loss: {avg_epoch_loss:.4f}")
            total_loss = 0.0

        # Final save
        self.save_final()
        print("\nMLX Training complete!")

    def save_checkpoint(self) -> None:
        """Save steering vectors checkpoint."""
        checkpoint_dir = Path(self.config.training.output_dir) / f"checkpoint-{self.global_step}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = checkpoint_dir / "steering_vectors.safetensors"

        # Convert to numpy for saving
        import numpy as np
        from safetensors.numpy import save_file

        tensors = self.steering_vectors.to_safetensors_dict()

        metadata = {
            "model_name": self.config.model.name_or_path,
            "vector_type": self.config.vectors.type.value,
            "hidden_size": str(self.hidden_size),
            "num_layers": str(self.num_layers),
            "step": str(self.global_step),
            "backend": "mlx",
        }

        save_file(tensors, str(checkpoint_path), metadata=metadata)

        # Save config
        config_path = checkpoint_dir / "config.yaml"
        self.config.to_yaml(str(config_path))

        print(f"\nCheckpoint saved to: {checkpoint_dir}")

    def save_final(self) -> None:
        """Save final trained vectors."""
        final_path = Path(self.config.training.output_dir) / "steering_vectors.safetensors"

        import numpy as np
        from safetensors.numpy import save_file

        tensors = self.steering_vectors.to_safetensors_dict()

        metadata = {
            "model_name": self.config.model.name_or_path,
            "vector_type": self.config.vectors.type.value,
            "hidden_size": str(self.hidden_size),
            "num_layers": str(self.num_layers),
            "step": str(self.global_step),
            "final": "true",
            "backend": "mlx",
        }

        save_file(tensors, str(final_path), metadata=metadata)

        # Save config
        config_path = Path(self.config.training.output_dir) / "config.yaml"
        self.config.to_yaml(str(config_path))

        print(f"\nFinal vectors saved to: {final_path}")


def train_mlx(config: Config) -> None:
    """Main MLX training entry point."""
    trainer = MLXSteeringVectorTrainer(config)
    trainer.setup()
    trainer.train()
