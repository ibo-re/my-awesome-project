#!/usr/bin/env python3
# training/train_biogpt.py
"""
Training script for BioGPT diagnostic model.

Usage:
    python training/train_biogpt.py --config configs/biogpt_config.yaml

    Or with CLI arguments:
    python training/train_biogpt.py \
        --data_dir data/diagnostic_text \
        --checkpoint_dir models/checkpoints/diagnostic \
        --epochs 20 \
        --batch_size 8 \
        --learning_rate 0.00001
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
from transformers import AutoTokenizer
import math

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from models import get_model
from training.data_loaders import create_clinical_dataloader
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


class BioGPTTrainer:
    """Trainer for BioGPT diagnostic model."""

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

        # Create tokenizer
        logger.info("Loading tokenizer...")
        tokenizer_name = config.get('tokenizer', 'microsoft/biogpt')
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        except Exception as e:
            logger.warning(f"Could not load {tokenizer_name}, using GPT2 tokenizer: {e}")
            self.tokenizer = AutoTokenizer.from_pretrained('gpt2')

        # Add special tokens if needed
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info(f"Tokenizer vocab size: {len(self.tokenizer)}")

        # Create model
        logger.info("Creating BioGPT model...")
        self.model = get_model('biogpt-epilepsy-v1', device=str(self.device))
        print_model_summary(self.model)

        # Create data loaders
        logger.info("Creating data loaders...")
        self.train_loader = create_clinical_dataloader(
            data_file=Path(config['data_dir']) / 'train.jsonl',
            tokenizer=self.tokenizer,
            batch_size=config['batch_size'],
            num_workers=config.get('num_workers', 4),
            shuffle=True
        )

        self.val_loader = create_clinical_dataloader(
            data_file=Path(config['data_dir']) / 'val.jsonl',
            tokenizer=self.tokenizer,
            batch_size=config['batch_size'],
            num_workers=config.get('num_workers', 4),
            shuffle=False
        )

        logger.info(f"Train batches: {len(self.train_loader)}")
        logger.info(f"Val batches: {len(self.val_loader)}")

        # Loss function (cross entropy for language modeling)
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 0.01),
            betas=(0.9, 0.999),
            eps=1e-8
        )

        # Learning rate scheduler (cosine with warmup)
        total_steps = len(self.train_loader) * config['epochs']
        warmup_steps = int(total_steps * config.get('warmup_ratio', 0.1))

        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=config['learning_rate'],
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
            anneal_strategy='cos'
        )

        # Gradient accumulation
        self.accumulation_steps = config.get('gradient_accumulation_steps', 1)

        # Mixed precision training
        self.use_amp = config.get('use_amp', True)
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

        # Checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=Path(config['checkpoint_dir']),
            max_checkpoints=config.get('max_checkpoints', 5)
        )

        # TensorBoard logger
        self.tb_logger = TensorBoardLogger(
            log_dir=Path(config.get('log_dir', 'logs/training')),
            experiment_name=config.get('experiment_name', 'biogpt_diagnostic')
        )

        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config.get('early_stopping_patience', 5),
            min_delta=config.get('early_stopping_delta', 0.01),
            mode='min'
        )

        # Metric trackers
        self.train_metrics = MetricTracker()
        self.val_metrics = MetricTracker()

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

        for batch_idx, batch in enumerate(pbar):
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            # Forward pass with mixed precision
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                outputs = self.model(input_ids)

                # Reshape for loss computation
                # outputs: (batch, seq_len, vocab_size)
                # labels: (batch, seq_len)
                loss = self.criterion(
                    outputs.view(-1, outputs.size(-1)),
                    labels.view(-1)
                )

                # Scale loss for gradient accumulation
                loss = loss / self.accumulation_steps

            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Update weights (with gradient accumulation)
            if (batch_idx + 1) % self.accumulation_steps == 0:
                # Gradient clipping
                if self.config.get('grad_clip'):
                    if self.use_amp:
                        self.scaler.unscale_(self.optimizer)

                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['grad_clip']
                    )

                # Optimizer step
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.scheduler.step()
                self.optimizer.zero_grad()

            # Compute perplexity
            perplexity = torch.exp(loss * self.accumulation_steps)

            # Update metrics
            self.train_metrics.update('loss', loss.item() * self.accumulation_steps, input_ids.size(0))
            self.train_metrics.update('perplexity', perplexity.item(), input_ids.size(0))

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item() * self.accumulation_steps:.4f}",
                'ppl': f"{perplexity.item():.2f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
            })

            # Log to TensorBoard
            if batch_idx % self.config.get('log_interval', 10) == 0:
                global_step = epoch * len(self.train_loader) + batch_idx
                self.tb_logger.log_scalar('train/loss_step', loss.item() * self.accumulation_steps, global_step)
                self.tb_logger.log_scalar('train/perplexity_step', perplexity.item(), global_step)
                self.tb_logger.log_scalar('train/learning_rate', self.optimizer.param_groups[0]['lr'], global_step)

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

        for batch in pbar:
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            # Forward pass
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                outputs = self.model(input_ids)

                # Compute loss
                loss = self.criterion(
                    outputs.view(-1, outputs.size(-1)),
                    labels.view(-1)
                )

            # Compute perplexity
            perplexity = torch.exp(loss)

            # Update metrics
            self.val_metrics.update('loss', loss.item(), input_ids.size(0))
            self.val_metrics.update('perplexity', perplexity.item(), input_ids.size(0))

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'ppl': f"{perplexity.item():.2f}"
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
                       f"Perplexity: {train_metrics['perplexity']:.2f}")

            # Validate
            val_metrics = self.validate(epoch)
            logger.info(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                       f"Perplexity: {val_metrics['perplexity']:.2f}")

            # Log learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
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
    parser = argparse.ArgumentParser(description='Train BioGPT diagnostic model')

    # Config file
    parser.add_argument('--config', type=str, help='Path to config YAML file')

    # Data
    parser.add_argument('--data_dir', type=str, default='data/diagnostic_text',
                       help='Path to data directory')
    parser.add_argument('--checkpoint_dir', type=str, default='models/checkpoints/diagnostic',
                       help='Path to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs/training',
                       help='Path to save logs')

    # Training
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.00001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='Gradient clipping')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                       help='Gradient accumulation steps')
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                       help='Warmup ratio for learning rate')

    # Tokenizer
    parser.add_argument('--tokenizer', type=str, default='microsoft/biogpt',
                       help='Tokenizer to use')

    # Other
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')
    parser.add_argument('--use_amp', action='store_true', default=True,
                       help='Use mixed precision training')
    parser.add_argument('--resume_checkpoint', type=str, help='Path to checkpoint to resume from')
    parser.add_argument('--experiment_name', type=str, default='biogpt_diagnostic',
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
    trainer = BioGPTTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
