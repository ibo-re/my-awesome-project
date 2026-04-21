# training/utils.py
"""
Training utilities for metrics, logging, and checkpointing.
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from torch.utils.tensorboard import SummaryWriter

logger = logging.getLogger(__name__)


class MetricTracker:
    """Track and compute training metrics."""

    def __init__(self):
        self.metrics = {}
        self.history = {}

    def update(self, metric_name: str, value: float, count: int = 1):
        """Update a metric with a new value."""
        if metric_name not in self.metrics:
            self.metrics[metric_name] = {'sum': 0.0, 'count': 0}
            self.history[metric_name] = []

        self.metrics[metric_name]['sum'] += value * count
        self.metrics[metric_name]['count'] += count

    def compute(self) -> Dict[str, float]:
        """Compute average for all metrics."""
        return {
            name: data['sum'] / data['count'] if data['count'] > 0 else 0.0
            for name, data in self.metrics.items()
        }

    def reset(self):
        """Reset all metrics."""
        for metric in self.metrics.values():
            metric['sum'] = 0.0
            metric['count'] = 0

    def save_epoch(self, epoch: int):
        """Save current epoch metrics to history."""
        current_metrics = self.compute()
        for name, value in current_metrics.items():
            self.history[name].append({'epoch': epoch, 'value': value})


class DiceLoss(nn.Module):
    """Dice loss for segmentation tasks."""

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Dice loss.

        Args:
            predictions: Model predictions (B, C, D, H, W) with probabilities
            targets: Ground truth labels (B, D, H, W) with class indices

        Returns:
            Dice loss value
        """
        # Convert targets to one-hot encoding
        num_classes = predictions.shape[1]
        targets_one_hot = torch.nn.functional.one_hot(
            targets.long(), num_classes=num_classes
        ).permute(0, 4, 1, 2, 3).float()

        # Flatten tensors
        predictions_flat = predictions.contiguous().view(-1)
        targets_flat = targets_one_hot.contiguous().view(-1)

        # Compute Dice coefficient
        intersection = (predictions_flat * targets_flat).sum()
        union = predictions_flat.sum() + targets_flat.sum()

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        return 1.0 - dice


class CombinedLoss(nn.Module):
    """Combined Dice + Cross Entropy loss."""

    def __init__(self, dice_weight: float = 0.5, ce_weight: float = 0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dice_loss = DiceLoss()
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute combined loss."""
        dice = self.dice_loss(predictions, targets)
        ce = self.ce_loss(predictions, targets.long())
        return self.dice_weight * dice + self.ce_weight * ce


def dice_coefficient(predictions: torch.Tensor, targets: torch.Tensor,
                     num_classes: int, smooth: float = 1e-6) -> Dict[int, float]:
    """
    Compute Dice coefficient per class.

    Args:
        predictions: Model predictions (B, C, D, H, W)
        targets: Ground truth labels (B, D, H, W)
        num_classes: Number of segmentation classes
        smooth: Smoothing factor

    Returns:
        Dictionary mapping class index to Dice score
    """
    # Get predicted classes
    pred_classes = torch.argmax(predictions, dim=1)

    dice_scores = {}
    for c in range(num_classes):
        pred_c = (pred_classes == c).float()
        target_c = (targets == c).float()

        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()

        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_scores[c] = dice.item()

    return dice_scores


def compute_iou(predictions: torch.Tensor, targets: torch.Tensor,
                num_classes: int) -> Dict[int, float]:
    """
    Compute Intersection over Union per class.

    Args:
        predictions: Model predictions (B, C, D, H, W)
        targets: Ground truth labels (B, D, H, W)
        num_classes: Number of classes

    Returns:
        Dictionary mapping class index to IoU score
    """
    pred_classes = torch.argmax(predictions, dim=1)

    iou_scores = {}
    for c in range(num_classes):
        pred_c = (pred_classes == c)
        target_c = (targets == c)

        intersection = (pred_c & target_c).sum().float()
        union = (pred_c | target_c).sum().float()

        iou = intersection / (union + 1e-6)
        iou_scores[c] = iou.item()

    return iou_scores


class CheckpointManager:
    """Manage model checkpoints."""

    def __init__(self, checkpoint_dir: Path, max_checkpoints: int = 5):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_checkpoints = max_checkpoints
        self.best_metric = float('-inf')
        self.checkpoints = []

    def save_checkpoint(self,
                       model: nn.Module,
                       optimizer: torch.optim.Optimizer,
                       epoch: int,
                       metrics: Dict[str, float],
                       is_best: bool = False):
        """Save a training checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }

        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint: {checkpoint_path}")

        self.checkpoints.append(checkpoint_path)

        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model: {best_path}")

        # Clean up old checkpoints
        self._cleanup_checkpoints()

    def _cleanup_checkpoints(self):
        """Remove old checkpoints, keeping only the most recent."""
        if len(self.checkpoints) > self.max_checkpoints:
            old_checkpoints = sorted(self.checkpoints)[:-self.max_checkpoints]
            for ckpt in old_checkpoints:
                if ckpt.exists() and 'best_model' not in str(ckpt):
                    ckpt.unlink()
                    logger.debug(f"Removed old checkpoint: {ckpt}")
            self.checkpoints = self.checkpoints[-self.max_checkpoints:]

    def load_checkpoint(self,
                       model: nn.Module,
                       optimizer: Optional[torch.optim.Optimizer] = None,
                       checkpoint_path: Optional[Path] = None) -> int:
        """
        Load a checkpoint.

        Args:
            model: Model to load weights into
            optimizer: Optional optimizer to load state into
            checkpoint_path: Specific checkpoint to load (defaults to best_model.pt)

        Returns:
            Epoch number of loaded checkpoint
        """
        if checkpoint_path is None:
            checkpoint_path = self.checkpoint_dir / "best_model.pt"

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])

        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        epoch = checkpoint.get('epoch', 0)
        logger.info(f"Loaded checkpoint from epoch {epoch}: {checkpoint_path}")

        return epoch


class TensorBoardLogger:
    """Wrapper for TensorBoard logging."""

    def __init__(self, log_dir: Path, experiment_name: str):
        self.log_dir = Path(log_dir) / experiment_name
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        logger.info(f"TensorBoard logging to: {self.log_dir}")

    def log_scalar(self, tag: str, value: float, step: int):
        """Log a scalar value."""
        self.writer.add_scalar(tag, value, step)

    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: int):
        """Log multiple scalars."""
        self.writer.add_scalars(main_tag, tag_scalar_dict, step)

    def log_image(self, tag: str, image: np.ndarray, step: int):
        """Log an image."""
        self.writer.add_image(tag, image, step, dataformats='HW')

    def log_histogram(self, tag: str, values: torch.Tensor, step: int):
        """Log a histogram of values."""
        self.writer.add_histogram(tag, values, step)

    def log_model_graph(self, model: nn.Module, input_tensor: torch.Tensor):
        """Log model graph."""
        self.writer.add_graph(model, input_tensor)

    def close(self):
        """Close the writer."""
        self.writer.close()


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'min'):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'min' for minimizing metric, 'max' for maximizing
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, metric: float) -> bool:
        """
        Check if training should stop.

        Args:
            metric: Current metric value

        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = metric
            return False

        if self.mode == 'min':
            improved = metric < (self.best_score - self.min_delta)
        else:
            improved = metric > (self.best_score + self.min_delta)

        if improved:
            self.best_score = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                logger.info(f"Early stopping triggered after {self.counter} epochs without improvement")
                self.early_stop = True
                return True

        return False


def save_training_config(config: Dict, save_path: Path):
    """Save training configuration to JSON."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(config, f, indent=2)
    logger.info(f"Saved training config to: {save_path}")


def load_training_config(config_path: Path) -> Dict:
    """Load training configuration from JSON."""
    with open(config_path, 'r') as f:
        config = json.load(f)
    logger.info(f"Loaded training config from: {config_path}")
    return config


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    # Make cudnn deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Set random seed to: {seed}")


def get_device(device: Optional[str] = None) -> torch.device:
    """Get PyTorch device."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    logger.info(f"Using device: {device}")

    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    return device


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: nn.Module):
    """Print model summary."""
    total_params = count_parameters(model)
    logger.info(f"Model: {model.__class__.__name__}")
    logger.info(f"Total trainable parameters: {total_params:,}")
    logger.info(f"Model size: {total_params * 4 / 1024 / 1024:.2f} MB (fp32)")
