"""Training loop for steering vectors."""

import os
import math
from typing import Optional
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from .config import Config, VectorConfigType, Backend
from .models import detect_architecture, ArchitectureInfo, SteeringHookManager
from .vectors import SteeringVectorBase, SharedVector, PerLayerVector, LayerRangeVector
from .data import create_dataloader
from .export import export_steering_vectors
from .backends import TorchCUDABackend


class SteeringVectorTrainer:
    """Trainer for steering vectors with frozen base model."""

    def __init__(self, config: Config):
        self.config = config
        self.backend = None
        self.model = None
        self.tokenizer = None
        self.steering_vectors = None
        self.hook_manager = None
        self.arch_info = None
        self.optimizer = None
        self.scheduler = None
        self.dataloader = None
        self.global_step = 0

    def setup(self) -> None:
        """Initialize model, vectors, and training components."""
        print("=" * 60)
        print("Setting up Steering Vector Training")
        print("=" * 60)

        # Initialize backend
        if self.config.training.backend == Backend.TORCH_CUDA:
            self.backend = TorchCUDABackend()
        else:
            raise ValueError(f"Backend {self.config.training.backend} not yet implemented")

        # Set seed
        torch.manual_seed(self.config.training.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.training.seed)

        # Load model
        print(f"\nLoading model: {self.config.model.name_or_path}")
        if self.config.model.quantization.value != "none":
            print(f"Quantization: {self.config.model.quantization.value}")
        self.model = self.backend.load_model(
            self.config.model.name_or_path,
            torch_dtype=self.config.model.torch_dtype,
            device_map=self.config.model.device_map,
            trust_remote_code=self.config.model.trust_remote_code,
            quantization=self.config.model.quantization.value,
        )

        # Load tokenizer
        self.tokenizer = self.backend.load_tokenizer(
            self.config.model.name_or_path,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Freeze all model parameters
        print("Freezing model parameters...")
        for param in self.model.parameters():
            param.requires_grad = False

        # Detect architecture
        print("Detecting model architecture...")
        self.arch_info = detect_architecture(self.model)
        print(f"  Model type: {self.arch_info.model_type}")
        print(f"  Hidden size: {self.arch_info.hidden_size}")
        print(f"  Num layers: {self.arch_info.num_layers}")

        # Create steering vectors
        print(f"\nCreating steering vectors (type: {self.config.vectors.type.value})")
        self.steering_vectors = self._create_steering_vectors()
        print(f"  Trainable parameters: {self.steering_vectors.get_num_parameters():,}")

        # Move steering vectors to device
        device = next(self.model.parameters()).device
        self.steering_vectors = self.steering_vectors.to(device)

        # Setup hook manager
        print("Setting up forward hooks...")
        self.hook_manager = SteeringHookManager(
            self.model,
            self.steering_vectors,
            self.arch_info,
        )
        self.hook_manager.register_hooks()

        # Create dataloader
        print(f"\nLoading dataset: {self.config.data.dataset_name}")
        if self.config.data.max_samples:
            print(f"  Limiting to {self.config.data.max_samples} samples")
        if self.config.data.shuffle:
            print(f"  Shuffling dataset before selection")
        self.dataloader = create_dataloader(
            dataset_name=self.config.data.dataset_name,
            tokenizer=self.tokenizer,
            max_seq_length=self.config.data.max_seq_length,
            batch_size=self.config.training.batch_size,
            split=self.config.data.train_split,
            num_workers=self.config.data.num_workers,
            sliding_window_overlap=self.config.data.sliding_window_overlap,
            max_samples=self.config.data.max_samples,
            shuffle=self.config.data.shuffle,
            seed=self.config.training.seed,
        )

        # Setup optimizer (ONLY for steering vectors)
        print("\nSetting up optimizer...")
        self.optimizer = AdamW(
            self.steering_vectors.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay,
        )

        # Calculate total steps
        total_steps = (
            len(self.dataloader)
            // self.config.training.gradient_accumulation_steps
            * self.config.training.num_epochs
        )

        # Setup scheduler
        warmup_steps = int(total_steps * self.config.training.warmup_ratio)
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - warmup_steps,
        )

        print(f"  Total training steps: {total_steps}")
        print(f"  Warmup steps: {warmup_steps}")

        # Create output directory
        os.makedirs(self.config.training.output_dir, exist_ok=True)

        print("\nSetup complete!")
        print("=" * 60)

    def _create_steering_vectors(self) -> SteeringVectorBase:
        """Create steering vector module based on config."""
        vector_classes = {
            VectorConfigType.SHARED: SharedVector,
            VectorConfigType.PER_LAYER: PerLayerVector,
            VectorConfigType.LAYER_RANGE: LayerRangeVector,
        }

        vector_cls = vector_classes[self.config.vectors.type]
        return vector_cls(
            hidden_size=self.arch_info.hidden_size,
            num_layers=self.arch_info.num_layers,
            config=self.config.vectors,
        )

    def train_step(self, batch: dict) -> tuple:
        """Execute single training step.

        Returns:
            Tuple of (total_loss, lm_loss, l2_loss)
        """
        # Move batch to device
        device = next(self.model.parameters()).device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # Forward pass through frozen model with hook injection
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        lm_loss = outputs.loss

        # L2 regularization on steering vectors
        l2_loss = torch.tensor(0.0, device=device)
        if self.config.vectors.l2_weight > 0:
            for param in self.steering_vectors.parameters():
                l2_loss = l2_loss + torch.sum(param ** 2)
            l2_loss = self.config.vectors.l2_weight * l2_loss

        total_loss = lm_loss + l2_loss

        # Scale loss for gradient accumulation
        total_loss = total_loss / self.config.training.gradient_accumulation_steps

        # Backward pass - gradients only flow to steering vectors
        total_loss.backward()

        scale = self.config.training.gradient_accumulation_steps
        return (
            total_loss.item() * scale,
            lm_loss.item(),
            l2_loss.item(),
        )

    def get_vector_stats(self) -> dict:
        """Get statistics about steering vector magnitudes."""
        magnitudes = []
        for param in self.steering_vectors.parameters():
            mag = torch.norm(param).item()
            magnitudes.append(mag)

        return {
            "min_mag": min(magnitudes) if magnitudes else 0,
            "max_mag": max(magnitudes) if magnitudes else 0,
            "mean_mag": sum(magnitudes) / len(magnitudes) if magnitudes else 0,
        }

    def normalize_vectors(self) -> None:
        """Normalize steering vectors to unit norm."""
        with torch.no_grad():
            for param in self.steering_vectors.parameters():
                norm = torch.norm(param)
                if norm > 0:
                    param.div_(norm)

    def train(self) -> None:
        """Full training loop."""
        print("\nStarting training...")
        print(f"L2 regularization weight: {self.config.vectors.l2_weight}")

        self.model.eval()  # Model in eval mode (frozen)
        self.steering_vectors.train()  # Vectors are trained

        accumulation_steps = self.config.training.gradient_accumulation_steps
        total_loss = 0.0
        step_lm_loss = 0.0
        step_l2_loss = 0.0

        for epoch in range(self.config.training.num_epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{self.config.training.num_epochs}")
            print(f"{'='*60}")

            progress = tqdm(self.dataloader, desc="Training")

            for step, batch in enumerate(progress):
                total, lm, l2 = self.train_step(batch)
                step_lm_loss += lm
                step_l2_loss += l2
                total_loss += total

                # Gradient accumulation
                if (step + 1) % accumulation_steps == 0:
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(
                        self.steering_vectors.parameters(),
                        self.config.training.max_grad_norm,
                    )

                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

                    # Normalize vectors to unit norm if enabled
                    if self.config.vectors.normalize:
                        self.normalize_vectors()

                    self.global_step += 1

                    # Logging
                    if self.global_step % self.config.training.logging_steps == 0:
                        n = self.config.training.logging_steps * accumulation_steps
                        avg_lm = step_lm_loss / n
                        avg_l2 = step_l2_loss / n
                        stats = self.get_vector_stats()

                        progress.set_postfix({
                            "loss": f"{avg_lm + avg_l2:.4f}",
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
            avg_epoch_loss = total_loss / len(self.dataloader)
            print(f"\nEpoch {epoch + 1} complete. Average loss: {avg_epoch_loss:.4f}")
            total_loss = 0.0

        # Final save
        self.save_final()
        print("\nTraining complete!")

    def save_checkpoint(self) -> None:
        """Save steering vectors checkpoint."""
        checkpoint_dir = Path(self.config.training.output_dir) / f"checkpoint-{self.global_step}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = checkpoint_dir / "steering_vectors.safetensors"

        export_steering_vectors(
            self.steering_vectors,
            self.config,
            str(checkpoint_path),
            metadata={"step": self.global_step},
        )

        # Save config
        config_path = checkpoint_dir / "config.yaml"
        self.config.to_yaml(str(config_path))

        print(f"\nCheckpoint saved to: {checkpoint_dir}")

    def save_final(self) -> None:
        """Save final trained vectors."""
        final_path = Path(self.config.training.output_dir) / "steering_vectors.safetensors"

        export_steering_vectors(
            self.steering_vectors,
            self.config,
            str(final_path),
            metadata={"step": self.global_step, "final": True},
        )

        # Save config
        config_path = Path(self.config.training.output_dir) / "config.yaml"
        self.config.to_yaml(str(config_path))

        print(f"\nFinal vectors saved to: {final_path}")

    def cleanup(self) -> None:
        """Cleanup resources."""
        if self.hook_manager is not None:
            self.hook_manager.remove_hooks()


def train(config: Config) -> None:
    """Main training entry point.

    Dispatches to appropriate backend (PyTorch/CUDA or MLX).
    """
    if config.training.backend == Backend.MLX:
        # Use MLX backend
        from .train_mlx import train_mlx
        train_mlx(config)
    else:
        # Use PyTorch/CUDA backend
        trainer = SteeringVectorTrainer(config)
        try:
            trainer.setup()
            trainer.train()
        finally:
            trainer.cleanup()
