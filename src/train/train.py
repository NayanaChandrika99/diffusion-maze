"""
Training loop for maze diffusion model.

Implements DDPM training with:
- EMA weights for stable sampling
- Cosine noise schedule
- Classifier-free guidance training
- Comprehensive logging and checkpointing
"""

import argparse
import logging
import os
import random
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import wandb
from tqdm import tqdm

from ..data.dataset import MazeDataModule
from ..diffusion.scheduler import DiffusionScheduler
from ..models.unet import UNet
from .ema import EMA


class TrainerConfig:
    """Configuration for training."""

    def __init__(self):
        # Model
        self.model_dim = 128
        self.time_dim = 128
        self.num_levels = 3

        # Data
        self.data_dir = "data/dfs32"
        self.batch_size = 64
        self.num_workers = 4
        self.image_size = 32

        # Training
        self.epochs = 40
        self.lr = 2e-4
        self.weight_decay = 1e-2
        self.grad_clip = 1.0
        self.seed = 42

        # Diffusion
        self.num_timesteps = 1000
        self.schedule = "cosine"

        # EMA
        self.ema_decay = 0.999
        self.ema_update_after = 1000

        # CFG
        self.drop_cond_prob = 0.1

        # Logging
        self.log_every = 100
        self.save_every = 5000
        self.eval_every = 2000

        # Paths
        self.output_dir = "outputs"
        self.resume_from = None

        # Hardware
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Trainer:
    """Trainer for maze diffusion model."""

    def __init__(self, config: TrainerConfig):
        self.config = config
        self.setup_logging()
        self.setup_seed()

        # Initialize components
        self.setup_model()
        self.setup_data()
        self.setup_diffusion()
        self.setup_optimizer()
        self.setup_ema()

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_loss = float('inf')

        # Resume training if specified
        if config.resume_from:
            self.load_checkpoint(config.resume_from)

    def setup_logging(self):
        """Setup logging and wandb."""
        log_dir = Path(self.config.output_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / "training.log"),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

        # Initialize wandb
        wandb.init(
            project="maze-diffusion",
            config=self.config.__dict__,
            dir=self.config.output_dir
        )

    def setup_seed(self):
        """Set random seeds for reproducibility."""
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        torch.cuda.manual_seed_all(self.config.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def setup_model(self):
        """Initialize model."""
        self.model = UNet(
            in_channels=4,
            out_channels=1,
            model_dim=self.config.model_dim,
            time_dim=self.config.time_dim,
            num_levels=self.config.num_levels
        ).to(self.config.device)

        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def setup_data(self):
        """Initialize data loaders."""
        self.data_module = MazeDataModule(
            data_dir=self.config.data_dir,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers
        )
        self.data_module.setup()

        self.train_loader = self.data_module.train_dataloader()
        self.val_loader = self.data_module.val_dataloader()

        self.logger.info(f"Training samples: {len(self.train_loader.dataset)}")
        self.logger.info(f"Validation samples: {len(self.val_loader.dataset)}")

    def setup_diffusion(self):
        """Initialize diffusion scheduler."""
        self.scheduler = DiffusionScheduler(
            schedule_type=self.config.schedule,
            num_timesteps=self.config.num_timesteps,
            device=self.config.device
        )

    def setup_optimizer(self):
        """Initialize optimizer."""
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay
        )

    def setup_ema(self):
        """Initialize EMA."""
        self.ema = EMA(
            self.model,
            decay=self.config.ema_decay,
            min_decay=0.999,
            update_after_step=self.config.ema_update_after,
            device=self.config.device
        )

    def train_step(self, batch: dict) -> float:
        """
        Perform single training step.

        Args:
            batch: Dict with 'condition' and 'target' tensors

        Returns:
            Training loss
        """
        self.model.train()

        # Get data
        condition = batch['condition'].to(self.config.device)  # [B, 3, H, W]
        target = batch['target'].to(self.config.device)      # [B, 1, H, W] in [-1,1]

        # Sample timestep and noise
        batch_size = target.shape[0]
        t = torch.randint(0, self.config.num_timesteps, (batch_size,), device=self.config.device)
        noise = torch.randn_like(target)

        # Forward diffusion
        x_t = self.scheduler.add_noise(target, noise, t)

        # Classifier-free guidance: drop conditioning with probability p
        if random.random() < self.config.drop_cond_prob:
            condition = torch.zeros_like(condition)

        # Predict noise
        model_input = torch.cat([x_t, condition], dim=1)  # [B, 4, H, W]
        noise_pred = self.model(model_input, t)

        # Compute loss
        loss = F.mse_loss(noise_pred, noise, reduction='mean')

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)

        self.optimizer.step()

        # Update EMA
        self.ema.update()

        return loss.item()

    def validate(self) -> dict:
        """
        Validate model on validation set.

        Returns:
            Validation metrics
        """
        self.model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                condition = batch['condition'].to(self.config.device)
                target = batch['target'].to(self.config.device)

                batch_size = target.shape[0]
                t = torch.randint(0, self.config.num_timesteps, (batch_size,), device=self.config.device)
                noise = torch.randn_like(target)

                x_t = self.scheduler.add_noise(target, noise, t)
                model_input = torch.cat([x_t, condition], dim=1)
                noise_pred = self.model(model_input, t)

                loss = F.mse_loss(noise_pred, noise, reduction='mean')
                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0

        return {
            'val_loss': avg_loss,
            'num_batches': num_batches
        }

    def train_epoch(self, epoch: int):
        """Train for one epoch."""
        self.model.train()
        epoch_loss = 0
        num_batches = 0

        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch}/{self.config.epochs}",
            leave=False
        )

        for batch in progress_bar:
            loss = self.train_step(batch)
            epoch_loss += loss
            num_batches += 1
            self.global_step += 1

            # Log metrics
            if self.global_step % self.config.log_every == 0:
                avg_loss = epoch_loss / num_batches
                self.logger.info(f"Step {self.global_step}: loss = {avg_loss:.6f}")

                wandb.log({
                    'train_loss': loss,
                    'avg_train_loss': avg_loss,
                    'learning_rate': self.optimizer.param_groups[0]['lr'],
                    'global_step': self.global_step
                })

            # Validate
            if self.global_step % self.config.eval_every == 0:
                val_metrics = self.validate()
                wandb.log({
                    'val_loss': val_metrics['val_loss'],
                    'global_step': self.global_step
                })
                self.logger.info(f"Validation loss: {val_metrics['val_loss']:.6f}")

            # Save checkpoint
            if self.global_step % self.config.save_every == 0:
                self.save_checkpoint()

            progress_bar.set_postfix({'loss': f'{loss:.6f}'})

        avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0
        self.logger.info(f"Epoch {epoch} completed. Average loss: {avg_epoch_loss:.6f}")

    def save_checkpoint(self):
        """Save training checkpoint."""
        checkpoint_dir = Path(self.config.output_dir) / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'ema_state_dict': self.ema.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.__dict__,
            'global_step': self.global_step,
            'epoch': self.epoch,
            'config': self.config.__dict__,
            'best_loss': self.best_loss
        }

        checkpoint_path = checkpoint_dir / f"step_{self.global_step}.pt"
        torch.save(checkpoint, checkpoint_path)

        # Save latest
        latest_path = checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_path)

        self.logger.info(f"Checkpoint saved: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.ema.load_state_dict(checkpoint['ema_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']
        self.epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']

        self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
        self.logger.info(f"Resumed from step {self.global_step}, epoch {self.epoch}")

    def train(self):
        """Main training loop."""
        self.logger.info("Starting training...")
        self.logger.info(f"Device: {self.config.device}")
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        for epoch in range(self.epoch, self.config.epochs):
            self.epoch = epoch
            self.train_epoch(epoch)

        self.logger.info("Training completed!")
        self.save_checkpoint()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train maze diffusion model")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--data_dir", type=str, default="data/dfs32", help="Data directory")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--epochs", type=int, default=40, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()

    # Create config
    config = TrainerConfig()

    # Override with command line arguments
    if args.data_dir:
        config.data_dir = args.data_dir
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.epochs:
        config.epochs = args.epochs
    if args.lr:
        config.lr = args.lr
    if args.seed:
        config.seed = args.seed
    if args.resume:
        config.resume_from = args.resume

    # Create output directory
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    # Initialize trainer
    trainer = Trainer(config)

    # Start training
    trainer.train()


if __name__ == "__main__":
    main()