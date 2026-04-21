#!/usr/bin/env python3
# training/train_eeg_vae.py
"""
Training script for EEG VAE Anomaly Detector.

Usage:
    python training/train_eeg_vae.py \
        --data_dir data/eeg_normal \
        --checkpoint_dir models/checkpoints/eeg \
        --epochs 100 \
        --batch_size 64
"""

import argparse
import sys
from pathlib import Path
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import logging
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models import get_model
from training.utils import (
    MetricTracker,
    CheckpointManager,
    TensorBoardLogger,
    EarlyStopping,
    set_seed,
    get_device,
    print_model_summary,
    save_training_config
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EEGNormalDataset(torch.utils.data.Dataset):
    """Dataset for EEG normal (non-seizure) data for VAE training."""

    def __init__(self, data_dir: Path, split: str = 'train', window_size: int = 256):
        self.data_dir = Path(data_dir) / split
        self.window_size = window_size
        self.samples = []

        # Load normal EEG data only
        data_files = sorted(list(self.data_dir.glob('*.npy')))

        for data_file in data_files:
            if 'normal' in data_file.name or 'interictal' in data_file.name:
                self.samples.append(data_file)

        logger.info(f"Loaded {len(self.samples)} {split} normal EEG samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data_file = self.samples[idx]

        # Load EEG data (channels, time)
        eeg_data = np.load(data_file).astype(np.float32)

        # Extract random window of size window_size
        if eeg_data.shape[1] > self.window_size:
            start_idx = np.random.randint(0, eeg_data.shape[1] - self.window_size)
            eeg_data = eeg_data[:, start_idx:start_idx + self.window_size]
        else:
            # Pad if needed
            pad_width = ((0, 0), (0, self.window_size - eeg_data.shape[1]))
            eeg_data = np.pad(eeg_data, pad_width, mode='constant')

        # Normalize
        eeg_data = (eeg_data - eeg_data.mean()) / (eeg_data.std() + 1e-8)

        return torch.from_numpy(eeg_data)


class EEGVAETrainer:
    """Trainer for EEG VAE Anomaly Detector."""

    def __init__(self, config: dict):
        self.config = config
        set_seed(config.get('seed', 42))

        self.device = get_device(config.get('device'))

        # Create model
        logger.info("Creating EEG VAE Anomaly Detector...")
        self.model = get_model('eeg_vae_epilepsy', device=str(self.device))
        print_model_summary(self.model)

        # Create data loaders
        logger.info("Creating data loaders...")
        train_dataset = EEGNormalDataset(Path(config['data_dir']), 'train')
        val_dataset = EEGNormalDataset(Path(config['data_dir']), 'val')

        self.train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=config.get('num_workers', 4),
            pin_memory=True
        )

        self.val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=config.get('num_workers', 4),
            pin_memory=True
        )

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 1e-5)
        )

        # Scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            verbose=True
        )

        # Training infrastructure
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=Path(config['checkpoint_dir']),
            max_checkpoints=5
        )

        self.tb_logger = TensorBoardLogger(
            log_dir=Path(config.get('log_dir', 'logs/training')),
            experiment_name=config.get('experiment_name', 'eeg_vae')
        )

        self.early_stopping = EarlyStopping(patience=20, mode='min')

        self.train_metrics = MetricTracker()
        self.val_metrics = MetricTracker()

    def train_epoch(self, epoch: int) -> dict:
        """Train for one epoch."""
        self.model.train()
        self.train_metrics.reset()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")

        for batch_idx, data in enumerate(pbar):
            data = data.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(data)

            loss = outputs['loss']

            # Backward pass
            loss.backward()
            if self.config.get('grad_clip'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['grad_clip']
                )
            self.optimizer.step()

            # Compute reconstruction error
            recon_error = nn.functional.mse_loss(outputs['recon'], data)

            self.train_metrics.update('total_loss', loss.item(), data.size(0))
            self.train_metrics.update('recon_error', recon_error.item(), data.size(0))

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'recon': f"{recon_error.item():.4f}"
            })

            # Log to TensorBoard
            if batch_idx % self.config.get('log_interval', 10) == 0:
                global_step = epoch * len(self.train_loader) + batch_idx
                self.tb_logger.log_scalar('train/loss_step', loss.item(), global_step)

        metrics = self.train_metrics.compute()
        for name, value in metrics.items():
            self.tb_logger.log_scalar(f'train/{name}_epoch', value, epoch)

        return metrics

    @torch.no_grad()
    def validate(self, epoch: int) -> dict:
        """Validate the model."""
        self.model.eval()
        self.val_metrics.reset()

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} [Val]")

        for data in pbar:
            data = data.to(self.device)

            outputs = self.model(data)
            loss = outputs['loss']

            recon_error = nn.functional.mse_loss(outputs['recon'], data)

            self.val_metrics.update('total_loss', loss.item(), data.size(0))
            self.val_metrics.update('recon_error', recon_error.item(), data.size(0))

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'recon': f"{recon_error.item():.4f}"
            })

        metrics = self.val_metrics.compute()
        for name, value in metrics.items():
            self.tb_logger.log_scalar(f'val/{name}', value, epoch)

        return metrics

    def train(self):
        """Main training loop."""
        logger.info("Starting training...")
        best_loss = float('inf')

        for epoch in range(self.config['epochs']):
            logger.info(f"\nEpoch {epoch+1}/{self.config['epochs']}")

            train_metrics = self.train_epoch(epoch)
            logger.info(f"Train - Loss: {train_metrics['total_loss']:.4f}, "
                       f"Recon Error: {train_metrics['recon_error']:.4f}")

            val_metrics = self.validate(epoch)
            logger.info(f"Val   - Loss: {val_metrics['total_loss']:.4f}, "
                       f"Recon Error: {val_metrics['recon_error']:.4f}")

            self.scheduler.step(val_metrics['total_loss'])

            current_lr = self.optimizer.param_groups[0]['lr']
            self.tb_logger.log_scalar('train/learning_rate', current_lr, epoch)
            logger.info(f"Learning rate: {current_lr:.6f}")

            # Save checkpoint
            is_best = val_metrics['total_loss'] < best_loss
            if is_best:
                best_loss = val_metrics['total_loss']
                logger.info(f"New best model! Val loss: {best_loss:.4f}")

            self.checkpoint_manager.save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                metrics={**train_metrics, **val_metrics},
                is_best=is_best
            )

            if self.early_stopping(val_metrics['total_loss']):
                logger.info("Early stopping triggered!")
                break

        logger.info("Training completed!")
        logger.info("Model can now detect anomalies in EEG signals")
        self.tb_logger.close()


def parse_args():
    parser = argparse.ArgumentParser(description='Train EEG VAE Anomaly Detector')

    parser.add_argument('--config', type=str, help='Config YAML file')
    parser.add_argument('--data_dir', type=str, default='data/eeg_normal')
    parser.add_argument('--checkpoint_dir', type=str, default='models/checkpoints/eeg')
    parser.add_argument('--log_dir', type=str, default='logs/training')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--experiment_name', type=str, default='eeg_vae')

    return parser.parse_args()


def main():
    args = parse_args()

    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = vars(args)

    logger.info("Training Configuration:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")

    save_path = Path(config['checkpoint_dir']) / 'training_config_vae.json'
    save_training_config(config, save_path)

    trainer = EEGVAETrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
