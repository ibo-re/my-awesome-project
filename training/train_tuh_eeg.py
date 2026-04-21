#!/usr/bin/env python3
"""
Training Script for TUH Seizure EEG Classification (EEG-Only)

This script trains a CNN-Transformer model for seizure detection using only EEG data
from the TUH Seizure Corpus (no clinical text required).

Usage:
    # Basic training
    python training/train_tuh_eeg.py \
        --manifest /path/to/tuh_seizure_processed/manifest.jsonl \
        --epochs 50 \
        --batch_size 32

    # With custom settings
    python training/train_tuh_eeg.py \
        --manifest /path/to/tuh_seizure_processed/manifest.jsonl \
        --epochs 100 \
        --batch_size 16 \
        --learning_rate 1e-4 \
        --balance_train \
        --checkpoint_dir models/checkpoints/tuh_eeg

Dataset:
    - TUH Seizure Corpus (preprocessed with prepare_tuh_seizure.py)
    - Binary classification: normal (0) vs seizure (1)
    - Uses data_preparation/tuh_seizure_dataset.py

Model:
    - CNN-Transformer architecture (models/eeg/cnn_transformer.py)
    - Model name: 'eeg_ct_epilepsy'
    - Input: (batch, channels=21, samples=1280) at 256 Hz
"""

import argparse
import sys
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import logging
from datetime import datetime
from collections import defaultdict

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

# Import TUH dataset loader
from data_preparation.tuh_seizure_dataset import create_dataloaders

# Import model registry
from models import get_model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TUHEEGTrainer:
    """
    Trainer for TUH Seizure EEG classification using CNN-Transformer.

    Features:
    - Mixed precision training (AMP)
    - Learning rate scheduling
    - Early stopping
    - Checkpoint management
    - Class-balanced training (optional)
    - Data augmentation (optional)
    """

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")

        # Create dataloaders using TUH dataset loader
        logger.info("Creating TUH Seizure dataloaders...")
        self.train_loader, self.val_loader, self.test_loader = create_dataloaders(
            manifest_path=config['manifest_path'],
            batch_size=config.get('batch_size', 32),
            num_workers=config.get('num_workers', 4),
            train_ratio=config.get('train_ratio', 0.7),
            val_ratio=config.get('val_ratio', 0.15),
            test_ratio=config.get('test_ratio', 0.15),
            patient_split=config.get('patient_split', True),
            balance_train=config.get('balance_train', False),
            augment_train=config.get('augment_train', True),
            seed=config.get('seed', 42)
        )

        logger.info(f"Train batches: {len(self.train_loader)}")
        logger.info(f"Val batches: {len(self.val_loader)}")
        logger.info(f"Test batches: {len(self.test_loader)}")

        # Create model
        logger.info("Creating CNN-Transformer EEG model...")
        self.model = get_model('eeg_ct_epilepsy').to(self.device)

        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 0.01)
        )

        # Learning rate scheduler
        scheduler_type = config.get('scheduler', 'plateau')
        if scheduler_type == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=5,
                verbose=True
            )
        elif scheduler_type == 'cosine':
            self.scheduler = CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=10,
                T_mult=2,
                eta_min=1e-6
            )
        else:
            self.scheduler = None

        # Loss function (handle class imbalance if needed)
        class_weights = config.get('class_weights', None)
        if class_weights:
            weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=weights)
            logger.info(f"Using class weights: {class_weights}")
        else:
            self.criterion = nn.CrossEntropyLoss()

        # Mixed precision training
        self.use_amp = config.get('use_amp', True) and self.device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None
        if self.use_amp:
            logger.info("Mixed precision training enabled")

        # Tracking
        self.best_val_acc = 0.0
        self.best_val_f1 = 0.0
        self.epochs_no_improve = 0
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'learning_rate': []
        }

        # Checkpoint directory
        self.checkpoint_dir = Path(config.get('checkpoint_dir', 'models/checkpoints/tuh_eeg'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Checkpoints will be saved to: {self.checkpoint_dir}")

    def train_epoch(self, epoch: int):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')
        for batch in pbar:
            eeg = batch['eeg'].to(self.device)
            labels = batch['label'].to(self.device)

            # Mixed precision training
            if self.use_amp:
                with autocast():
                    logits = self.model(eeg)
                    loss = self.criterion(logits, labels)

                self.scaler.scale(loss).backward()

                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(eeg)
                loss = self.criterion(logits, labels)
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                self.optimizer.step()

            self.optimizer.zero_grad()

            # Track metrics
            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })

            # Step scheduler (for cosine)
            if self.scheduler and isinstance(self.scheduler, CosineAnnealingWarmRestarts):
                self.scheduler.step(epoch - 1 + (pbar.n / len(self.train_loader)))

        train_loss = total_loss / len(self.train_loader)
        train_acc = 100 * correct / total

        return train_loss, train_acc

    @torch.no_grad()
    def validate(self):
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        # For computing precision, recall, F1
        all_preds = []
        all_labels = []

        pbar = tqdm(self.val_loader, desc='Validation')
        for batch in pbar:
            eeg = batch['eeg'].to(self.device)
            labels = batch['label'].to(self.device)

            if self.use_amp:
                with autocast():
                    logits = self.model(eeg)
                    loss = self.criterion(logits, labels)
            else:
                logits = self.model(eeg)
                loss = self.criterion(logits, labels)

            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Store for metrics
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })

        val_loss = total_loss / len(self.val_loader)
        val_acc = 100 * correct / total

        # Compute additional metrics
        metrics = self._compute_metrics(all_labels, all_preds)

        return val_loss, val_acc, metrics

    def _compute_metrics(self, labels, predictions):
        """Compute precision, recall, F1 score."""
        labels = np.array(labels)
        predictions = np.array(predictions)

        # For binary classification
        # Class 0: normal, Class 1: seizure
        tp = np.sum((labels == 1) & (predictions == 1))
        fp = np.sum((labels == 0) & (predictions == 1))
        fn = np.sum((labels == 1) & (predictions == 0))
        tn = np.sum((labels == 0) & (predictions == 0))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'specificity': specificity,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'tn': tn
        }

    @torch.no_grad()
    def test(self):
        """Test the model on test set."""
        logger.info("Evaluating on test set...")
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        all_preds = []
        all_labels = []

        pbar = tqdm(self.test_loader, desc='Testing')
        for batch in pbar:
            eeg = batch['eeg'].to(self.device)
            labels = batch['label'].to(self.device)

            if self.use_amp:
                with autocast():
                    logits = self.model(eeg)
                    loss = self.criterion(logits, labels)
            else:
                logits = self.model(eeg)
                loss = self.criterion(logits, labels)

            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        test_loss = total_loss / len(self.test_loader)
        test_acc = 100 * correct / total
        test_metrics = self._compute_metrics(all_labels, all_preds)

        logger.info(f"\nTest Results:")
        logger.info(f"  Loss: {test_loss:.4f}")
        logger.info(f"  Accuracy: {test_acc:.2f}%")
        logger.info(f"  Precision: {test_metrics['precision']:.4f}")
        logger.info(f"  Recall (Sensitivity): {test_metrics['recall']:.4f}")
        logger.info(f"  Specificity: {test_metrics['specificity']:.4f}")
        logger.info(f"  F1 Score: {test_metrics['f1']:.4f}")
        logger.info(f"  Confusion Matrix:")
        logger.info(f"    TP={test_metrics['tp']}, FP={test_metrics['fp']}")
        logger.info(f"    FN={test_metrics['fn']}, TN={test_metrics['tn']}")

        return test_loss, test_acc, test_metrics

    def train(self):
        """Full training loop."""
        logger.info("Starting training...")
        logger.info(f"Training for {self.config.get('epochs', 50)} epochs")

        for epoch in range(1, self.config.get('epochs', 50) + 1):
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            logger.info(f"Epoch {epoch} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")

            # Validate
            val_loss, val_acc, val_metrics = self.validate()
            logger.info(f"Epoch {epoch} - Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            logger.info(f"Epoch {epoch} - Val F1: {val_metrics['f1']:.4f}, "
                       f"Precision: {val_metrics['precision']:.4f}, "
                       f"Recall: {val_metrics['recall']:.4f}")

            # Track history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['val_f1'].append(val_metrics['f1'])

            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rate'].append(current_lr)

            # Step scheduler (for plateau)
            if self.scheduler and isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_acc)

            # Save best model (based on F1 score for imbalanced data)
            if val_metrics['f1'] > self.best_val_f1:
                self.best_val_f1 = val_metrics['f1']
                self.best_val_acc = val_acc
                self.save_checkpoint('best_model.pt', epoch, val_metrics)
                logger.info(f"✓ New best model saved (F1: {val_metrics['f1']:.4f}, Acc: {val_acc:.2f}%)")
                self.epochs_no_improve = 0
            else:
                self.epochs_no_improve += 1

            # Early stopping
            early_stop_patience = self.config.get('early_stop_patience', 15)
            if self.epochs_no_improve >= early_stop_patience:
                logger.info(f"Early stopping triggered after {epoch} epochs")
                break

            # Save checkpoint every N epochs
            if epoch % self.config.get('save_every', 10) == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt', epoch, val_metrics)

        logger.info(f"\nTraining complete!")
        logger.info(f"Best validation F1: {self.best_val_f1:.4f}")
        logger.info(f"Best validation accuracy: {self.best_val_acc:.2f}%")

        # Load best model and evaluate on test set
        self.load_checkpoint('best_model.pt')
        test_loss, test_acc, test_metrics = self.test()

        # Save final results
        self.save_results(test_loss, test_acc, test_metrics)

    def save_checkpoint(self, filename: str, epoch: int = None, metrics: dict = None):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'history': self.history,
            'best_val_f1': self.best_val_f1,
            'best_val_acc': self.best_val_acc
        }

        if epoch is not None:
            checkpoint['epoch'] = epoch
        if metrics is not None:
            checkpoint['metrics'] = metrics
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")

    def load_checkpoint(self, filename: str):
        """Load model checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename

        if not checkpoint_path.exists():
            logger.warning(f"Checkpoint not found: {checkpoint_path}")
            return

        logger.info(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.history = checkpoint.get('history', self.history)
        self.best_val_f1 = checkpoint.get('best_val_f1', 0.0)
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)

        logger.info("Checkpoint loaded successfully")

    def save_results(self, test_loss: float, test_acc: float, test_metrics: dict):
        """Save final training results."""
        results = {
            'config': self.config,
            'best_val_f1': self.best_val_f1,
            'best_val_acc': self.best_val_acc,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'test_metrics': test_metrics,
            'history': self.history,
            'timestamp': datetime.now().isoformat()
        }

        results_path = self.checkpoint_dir / 'training_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

        logger.info(f"Training results saved to: {results_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Train CNN-Transformer for TUH Seizure EEG Classification'
    )

    # Data arguments
    parser.add_argument('--manifest', '--manifest_path', type=str, required=True,
                       dest='manifest_path',
                       help='Path to TUH manifest.jsonl file')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate (default: 1e-4)')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help='Weight decay (default: 0.01)')

    # Data split arguments
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='Training data ratio (default: 0.7)')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='Validation data ratio (default: 0.15)')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                       help='Test data ratio (default: 0.15)')
    parser.add_argument('--patient_split', action='store_true', default=True,
                       help='Split by patients (avoid patient overlap)')

    # Training options
    parser.add_argument('--balance_train', action='store_true',
                       help='Balance training set (undersample majority class)')
    parser.add_argument('--augment_train', action='store_true', default=True,
                       help='Apply data augmentation to training set')
    parser.add_argument('--scheduler', type=str, default='plateau',
                       choices=['plateau', 'cosine', 'none'],
                       help='Learning rate scheduler (default: plateau)')
    parser.add_argument('--early_stop_patience', type=int, default=15,
                       help='Early stopping patience (default: 15)')

    # System arguments
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of dataloader workers (default: 4)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--checkpoint_dir', type=str, default='models/checkpoints/tuh_eeg',
                       help='Directory to save checkpoints')
    parser.add_argument('--save_every', type=int, default=10,
                       help='Save checkpoint every N epochs (default: 10)')
    parser.add_argument('--no_amp', action='store_true',
                       help='Disable mixed precision training')

    args = parser.parse_args()

    # Create config dictionary
    config = {
        'manifest_path': args.manifest_path,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'train_ratio': args.train_ratio,
        'val_ratio': args.val_ratio,
        'test_ratio': args.test_ratio,
        'patient_split': args.patient_split,
        'balance_train': args.balance_train,
        'augment_train': args.augment_train,
        'scheduler': args.scheduler,
        'early_stop_patience': args.early_stop_patience,
        'num_workers': args.num_workers,
        'seed': args.seed,
        'checkpoint_dir': args.checkpoint_dir,
        'save_every': args.save_every,
        'use_amp': not args.no_amp
    }

    # Print configuration
    logger.info("=" * 60)
    logger.info("TUH Seizure EEG Training Configuration")
    logger.info("=" * 60)
    for key, value in config.items():
        logger.info(f"  {key}: {value}")
    logger.info("=" * 60)

    # Create trainer and train
    trainer = TUHEEGTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
