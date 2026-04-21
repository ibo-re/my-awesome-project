#!/usr/bin/env python3
# training/train_unet3d.py
"""
Training script for UNet3D brain MRI segmentation model.

Usage:
    python training/train_unet3d.py --config configs/unet3d_config.yaml

    Or with CLI arguments:
    python training/train_unet3d.py \
        --data_dir data/mri_segmentation \
        --checkpoint_dir models/checkpoints/imaging \
        --epochs 100 \
        --batch_size 4 \
        --learning_rate 0.0001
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

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models import get_model
from training.data_loaders import create_mri_dataloader
try:
    from training.s3_data_loader import create_s3_dataloader
    HAS_S3 = True
except ImportError:
    HAS_S3 = False
from training.utils import (
    MetricTracker,
    CombinedLoss,
    dice_coefficient,
    compute_iou,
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


class UNet3DTrainer:
    """Trainer for UNet3D segmentation model."""

    def __init__(self, config: dict):
        """
        Initialize trainer.

        Args:
            config: Training configuration dictionary
        """
        self.config = config

        # Set random seed
        set_seed(config.get('seed', 42))

        # Setup device
        self.device = get_device(config.get('device'))

        # Create model
        logger.info("Creating UNet3D model...")
        self.model = get_model('unet3d-epilepsy', device=str(self.device))
        print_model_summary(self.model)

        # Create data loaders
        logger.info("Creating data loaders...")

        # Check if using S3 data source
        if config.get('data_source') == 's3':
            if not HAS_S3:
                raise ImportError("S3 support requires boto3. Install with: pip install boto3")
            logger.info(f"Loading data from S3: s3://{config['s3_bucket']}/{config['s3_prefix']}")

            self.train_loader = create_s3_dataloader(
                bucket=config['s3_bucket'],
                prefix=config['s3_prefix'],
                split='train',
                batch_size=config['batch_size'],
                num_workers=config.get('num_workers', 4),
                cache_locally=config.get('s3_cache_locally', True)
            )
            self.val_loader = create_s3_dataloader(
                bucket=config['s3_bucket'],
                prefix=config['s3_prefix'],
                split='val',
                batch_size=config['batch_size'],
                num_workers=config.get('num_workers', 4),
                cache_locally=config.get('s3_cache_locally', True)
            )
        else:
            # Local data
            self.train_loader = create_mri_dataloader(
                data_dir=Path(config['data_dir']),
                split='train',
                batch_size=config['batch_size'],
                num_workers=config.get('num_workers', 4),
                shuffle=True,
                augment=True
            )
            self.val_loader = create_mri_dataloader(
                data_dir=Path(config['data_dir']),
                split='val',
                batch_size=config['batch_size'],
                num_workers=config.get('num_workers', 4),
                shuffle=False,
                augment=False
            )

        logger.info(f"Train batches: {len(self.train_loader)}")
        logger.info(f"Val batches: {len(self.val_loader)}")

        # Loss function
        self.criterion = CombinedLoss(
            dice_weight=config.get('dice_weight', 0.5),
            ce_weight=config.get('ce_weight', 0.5)
        )

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 1e-5)
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )

        # Checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=Path(config['checkpoint_dir']),
            max_checkpoints=config.get('max_checkpoints', 5)
        )

        # TensorBoard logger
        self.tb_logger = TensorBoardLogger(
            log_dir=Path(config.get('log_dir', 'logs/training')),
            experiment_name=config.get('experiment_name', 'unet3d_segmentation')
        )

        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config.get('early_stopping_patience', 15),
            min_delta=config.get('early_stopping_delta', 0.001),
            mode='min'
        )

        # Metric trackers
        self.train_metrics = MetricTracker()
        self.val_metrics = MetricTracker()

        self.num_classes = config.get('num_classes', 4)
        self.start_epoch = 0

        # Resume from checkpoint if specified
        if config.get('resume_checkpoint'):
            self._resume_training(config['resume_checkpoint'])

    def _resume_training(self, checkpoint_path: str):
        """Resume training from checkpoint."""
        logger.info(f"Resuming training from: {checkpoint_path}")
        self.start_epoch = self.checkpoint_manager.load_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            checkpoint_path=Path(checkpoint_path)
        )
        self.start_epoch += 1

    def train_epoch(self, epoch: int) -> dict:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        self.train_metrics.reset()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")

        for batch_idx, (images, masks) in enumerate(pbar):
            # Move to device
            images = images.to(self.device)
            masks = masks.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)

            # Compute loss
            loss = self.criterion(outputs, masks)

            # Backward pass
            loss.backward()

            # Gradient clipping
            if self.config.get('grad_clip'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['grad_clip']
                )

            self.optimizer.step()

            # Compute metrics
            with torch.no_grad():
                dice_scores = dice_coefficient(outputs, masks, self.num_classes)
                iou_scores = compute_iou(outputs, masks, self.num_classes)

            # Update metrics
            self.train_metrics.update('loss', loss.item(), images.size(0))
            self.train_metrics.update('dice_avg', np.mean(list(dice_scores.values())), images.size(0))
            self.train_metrics.update('iou_avg', np.mean(list(iou_scores.values())), images.size(0))

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'dice': f"{np.mean(list(dice_scores.values())):.4f}"
            })

            # Log to TensorBoard (every N batches)
            if batch_idx % self.config.get('log_interval', 10) == 0:
                global_step = epoch * len(self.train_loader) + batch_idx
                self.tb_logger.log_scalar('train/loss_step', loss.item(), global_step)
                self.tb_logger.log_scalar('train/dice_step', np.mean(list(dice_scores.values())), global_step)

        # Get epoch metrics
        metrics = self.train_metrics.compute()

        # Log to TensorBoard
        for metric_name, value in metrics.items():
            self.tb_logger.log_scalar(f'train/{metric_name}_epoch', value, epoch)

        return metrics

    @torch.no_grad()
    def validate(self, epoch: int) -> dict:
        """
        Validate the model.

        Args:
            epoch: Current epoch number

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        self.val_metrics.reset()

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} [Val]")

        for images, masks in pbar:
            # Move to device
            images = images.to(self.device)
            masks = masks.to(self.device)

            # Forward pass
            outputs = self.model(images)

            # Compute loss
            loss = self.criterion(outputs, masks)

            # Compute metrics
            dice_scores = dice_coefficient(outputs, masks, self.num_classes)
            iou_scores = compute_iou(outputs, masks, self.num_classes)

            # Update metrics
            self.val_metrics.update('loss', loss.item(), images.size(0))
            self.val_metrics.update('dice_avg', np.mean(list(dice_scores.values())), images.size(0))
            self.val_metrics.update('iou_avg', np.mean(list(iou_scores.values())), images.size(0))

            # Per-class metrics
            for class_idx, dice_score in dice_scores.items():
                self.val_metrics.update(f'dice_class_{class_idx}', dice_score, images.size(0))

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'dice': f"{np.mean(list(dice_scores.values())):.4f}"
            })

        # Get epoch metrics
        metrics = self.val_metrics.compute()

        # Log to TensorBoard
        for metric_name, value in metrics.items():
            self.tb_logger.log_scalar(f'val/{metric_name}', value, epoch)

        return metrics

    def train(self):
        """Main training loop."""
        logger.info("Starting training...")
        logger.info(f"Training for {self.config['epochs']} epochs")

        best_val_loss = float('inf')

        for epoch in range(self.start_epoch, self.config['epochs']):
            logger.info(f"\nEpoch {epoch+1}/{self.config['epochs']}")

            # Train
            train_metrics = self.train_epoch(epoch)
            logger.info(f"Train - Loss: {train_metrics['loss']:.4f}, "
                       f"Dice: {train_metrics['dice_avg']:.4f}, "
                       f"IoU: {train_metrics['iou_avg']:.4f}")

            # Validate
            val_metrics = self.validate(epoch)
            logger.info(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                       f"Dice: {val_metrics['dice_avg']:.4f}, "
                       f"IoU: {val_metrics['iou_avg']:.4f}")

            # Learning rate scheduling
            self.scheduler.step(val_metrics['loss'])

            # Log learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.tb_logger.log_scalar('train/learning_rate', current_lr, epoch)
            logger.info(f"Learning rate: {current_lr:.6f}")

            # Save checkpoint
            is_best = val_metrics['loss'] < best_val_loss
            if is_best:
                best_val_loss = val_metrics['loss']
                logger.info(f"New best model! Val loss: {best_val_loss:.4f}")

            self.checkpoint_manager.save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                metrics={**train_metrics, **val_metrics},
                is_best=is_best
            )

            # Early stopping
            if self.early_stopping(val_metrics['loss']):
                logger.info("Early stopping triggered!")
                break

        logger.info("Training completed!")
        self.tb_logger.close()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train UNet3D segmentation model')

    # Config file
    parser.add_argument('--config', type=str, help='Path to config YAML file')

    # Data
    parser.add_argument('--data_dir', type=str, default='data/mri_segmentation',
                       help='Path to data directory')
    parser.add_argument('--checkpoint_dir', type=str, default='models/checkpoints/imaging',
                       help='Path to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs/training',
                       help='Path to save logs')

    # Training
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='Gradient clipping')

    # Model
    parser.add_argument('--num_classes', type=int, default=4, help='Number of segmentation classes')

    # S3 options
    parser.add_argument('--data_source', type=str, default='local', choices=['local', 's3'],
                       help='Data source: local or s3')
    parser.add_argument('--s3_bucket', type=str, help='S3 bucket name')
    parser.add_argument('--s3_prefix', type=str, default='', help='S3 prefix path')
    parser.add_argument('--s3_cache_locally', type=bool, default=True,
                       help='Cache S3 files locally during training')

    # Other
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')
    parser.add_argument('--resume_checkpoint', type=str, help='Path to checkpoint to resume from')
    parser.add_argument('--experiment_name', type=str, default='unet3d_segmentation',
                       help='Experiment name for logging')

    return parser.parse_args()


def main():
    """Main function."""
    args = parse_args()

    # Load config from file if provided
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        # Use command line arguments
        config = vars(args)

    # Print configuration
    logger.info("Training Configuration:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")

    # Save configuration
    save_path = Path(config['checkpoint_dir']) / 'training_config.json'
    save_training_config(config, save_path)

    # Create trainer and start training
    trainer = UNet3DTrainer(config)
    trainer.train()


if __name__ == '__main__':
    import numpy as np  # Import here to avoid issues
    main()
