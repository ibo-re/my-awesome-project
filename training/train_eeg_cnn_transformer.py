#!/usr/bin/env python3
# training/train_eeg_cnn_transformer.py
"""
Training script for CNN-Transformer EEG seizure detection model.

Usage:
    python training/train_eeg_cnn_transformer.py \
        --data_dir data/eeg_seizure \
        --checkpoint_dir models/checkpoints/eeg \
        --epochs 50 \
        --batch_size 32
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


class EEGSeizureDataset(torch.utils.data.Dataset):
    """Dataset for EEG seizure detection."""

    def __init__(self, data_dir: Path, split: str = 'train'):
        self.data_dir = Path(data_dir) / split
        self.samples = []

        # Load data (expects .npy files with (channels, time) format)
        data_files = sorted(list(self.data_dir.glob('*.npy')))
        label_files = sorted(list(self.data_dir.glob('*_label.npy')))

        for data_file, label_file in zip(data_files, label_files):
            if '_label' not in data_file.name:
                self.samples.append((data_file, label_file))

        logger.info(f"Loaded {len(self.samples)} {split} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data_file, label_file = self.samples[idx]

        # Load EEG data (channels, time)
        eeg_data = np.load(data_file).astype(np.float32)
        label = np.load(label_file).item()

        # Normalize
        eeg_data = (eeg_data - eeg_data.mean()) / (eeg_data.std() + 1e-8)

        return torch.from_numpy(eeg_data), torch.tensor(label, dtype=torch.long)


class EEGCNNTransformerTrainer:
    """Trainer for CNN-Transformer EEG model."""

    def __init__(self, config: dict):
        self.config = config
        set_seed(config.get('seed', 42))

        self.device = get_device(config.get('device'))

        # Create model
        logger.info("Creating CNN-Transformer EEG model...")
        self.model = get_model('eeg_ct_epilepsy', device=str(self.device))
        print_model_summary(self.model)

        # Create data loaders
        logger.info("Creating data loaders...")
        train_dataset = EEGSeizureDataset(Path(config['data_dir']), 'train')
        val_dataset = EEGSeizureDataset(Path(config['data_dir']), 'val')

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

        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 1e-5)
        )

        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['epochs'],
            eta_min=1e-6
        )

        # Training infrastructure
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=Path(config['checkpoint_dir']),
            max_checkpoints=5
        )

        self.tb_logger = TensorBoardLogger(
            log_dir=Path(config.get('log_dir', 'logs/training')),
            experiment_name=config.get('experiment_name', 'eeg_cnn_transformer')
        )

        self.early_stopping = EarlyStopping(patience=15, mode='max')  # max for accuracy

        self.train_metrics = MetricTracker()
        self.val_metrics = MetricTracker()

    def train_epoch(self, epoch: int) -> dict:
        """Train for one epoch."""
        self.model.train()
        self.train_metrics.reset()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")

        for batch_idx, (data, labels) in enumerate(pbar):
            data, labels = data.to(self.device), labels.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(data)
            loss = self.criterion(outputs, labels)

            # Backward pass
            loss.backward()
            if self.config.get('grad_clip'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['grad_clip']
                )
            self.optimizer.step()

            # Compute metrics
            _, predicted = torch.max(outputs, 1)
            accuracy = (predicted == labels).float().mean()

            self.train_metrics.update('loss', loss.item(), data.size(0))
            self.train_metrics.update('accuracy', accuracy.item(), data.size(0))

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{accuracy.item():.4f}"
            })

        metrics = self.train_metrics.compute()
        for name, value in metrics.items():
            self.tb_logger.log_scalar(f'train/{name}', value, epoch)

        return metrics

    @torch.no_grad()
    def validate(self, epoch: int) -> dict:
        """Validate the model."""
        self.model.eval()
        self.val_metrics.reset()

        all_preds = []
        all_labels = []

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} [Val]")

        for data, labels in pbar:
            data, labels = data.to(self.device), labels.to(self.device)

            outputs = self.model(data)
            loss = self.criterion(outputs, labels)

            _, predicted = torch.max(outputs, 1)
            accuracy = (predicted == labels).float().mean()

            self.val_metrics.update('loss', loss.item(), data.size(0))
            self.val_metrics.update('accuracy', accuracy.item(), data.size(0))

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{accuracy.item():.4f}"
            })

        metrics = self.val_metrics.compute()

        # Compute per-class metrics
        from sklearn.metrics import precision_recall_fscore_support
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1'] = f1

        for name, value in metrics.items():
            self.tb_logger.log_scalar(f'val/{name}', value, epoch)

        return metrics

    def train(self):
        """Main training loop."""
        logger.info("Starting training...")
        best_accuracy = 0.0

        for epoch in range(self.config['epochs']):
            logger.info(f"\nEpoch {epoch+1}/{self.config['epochs']}")

            train_metrics = self.train_epoch(epoch)
            logger.info(f"Train - Loss: {train_metrics['loss']:.4f}, "
                       f"Acc: {train_metrics['accuracy']:.4f}")

            val_metrics = self.validate(epoch)
            logger.info(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                       f"Acc: {val_metrics['accuracy']:.4f}, "
                       f"F1: {val_metrics['f1']:.4f}")

            self.scheduler.step()

            # Save checkpoint
            is_best = val_metrics['accuracy'] > best_accuracy
            if is_best:
                best_accuracy = val_metrics['accuracy']
                logger.info(f"New best model! Val accuracy: {best_accuracy:.4f}")

            self.checkpoint_manager.save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                metrics={**train_metrics, **val_metrics},
                is_best=is_best
            )

            if self.early_stopping(val_metrics['accuracy']):
                logger.info("Early stopping triggered!")
                break

        logger.info("Training completed!")
        self.tb_logger.close()


def parse_args():
    parser = argparse.ArgumentParser(description='Train EEG CNN-Transformer')

    parser.add_argument('--config', type=str, help='Config YAML file')
    parser.add_argument('--data_dir', type=str, default='data/eeg_seizure')
    parser.add_argument('--checkpoint_dir', type=str, default='models/checkpoints/eeg')
    parser.add_argument('--log_dir', type=str, default='logs/training')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--experiment_name', type=str, default='eeg_cnn_transformer')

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

    save_path = Path(config['checkpoint_dir']) / 'training_config.json'
    save_training_config(config, save_path)

    trainer = EEGCNNTransformerTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
