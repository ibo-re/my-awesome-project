import torch
import torch.optim as optim
import math
from typing import Dict, List, Union, Optional, Callable


class Optimizer:
    """
    Optimizer wrapper with additional features for medical models.
    Provides specialized optimization techniques for medical domain models.
    """

    def __init__(self, model_params, optimizer_type='adam', lr=0.001, weight_decay=0.0,
                 grad_clip=None, lookahead=False, **kwargs):
        self.optimizer_type = optimizer_type.lower()
        self.grad_clip = grad_clip
        self.lookahead = lookahead

        # Create optimizer based on type
        if self.optimizer_type == 'adam':
            self.optimizer = optim.Adam(model_params, lr=lr, weight_decay=weight_decay, **kwargs)
        elif self.optimizer_type == 'adamw':
            self.optimizer = optim.AdamW(model_params, lr=lr, weight_decay=weight_decay, **kwargs)
        elif self.optimizer_type == 'sgd':
            self.optimizer = optim.SGD(model_params, lr=lr, weight_decay=weight_decay, **kwargs)
        elif self.optimizer_type == 'rmsprop':
            self.optimizer = optim.RMSprop(model_params, lr=lr, weight_decay=weight_decay, **kwargs)
        elif self.optimizer_type == 'adagrad':
            self.optimizer = optim.Adagrad(model_params, lr=lr, weight_decay=weight_decay, **kwargs)
        else:
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")

        # Optionally, add lookahead mechanism
        if self.lookahead:
            from torch.optim import Optimizer
            from torch.optim.optimizer import required

            class Lookahead(Optimizer):
                def __init__(self, optimizer, k=5, alpha=0.5):
                    self.optimizer = optimizer
                    self.k = k
                    self.alpha = alpha
                    self.state = {}
                    for group in self.optimizer.param_groups:
                        for param in group['params']:
                            self.state[param] = {'slow': param.clone()}

                def step(self, closure=None):
                    loss = self.optimizer.step(closure)
                    if self.k > 0:
                        for group in self.optimizer.param_groups:
                            for param in group['params']:
                                if param.grad is not None:
                                    slow_param = self.state[param]['slow']
                                    param.data.add_(self.alpha * (param.data - slow_param))
                                    slow_param.copy_(param.data)
                    return loss

            self.optimizer = Lookahead(self.optimizer)

    def zero_grad(self):
        """Zero gradients of all parameters."""
        self.optimizer.zero_grad()

    def step(self):
        """Update parameters based on gradients."""
        # Apply gradient clipping if specified
        if self.grad_clip is not None:
            for group in self.optimizer.param_groups:
                torch.nn.utils.clip_grad_norm_(group['params'], self.grad_clip)

        self.optimizer.step()

    def get_lr(self):
        """Get current learning rate."""
        return self.optimizer.param_groups[0]['lr']

    def set_lr(self, lr):
        """Set learning rate."""
        for group in self.optimizer.param_groups:
            group['lr'] = lr


class LearningRateScheduler:
    """
    Learning rate scheduler with medical training-specific implementations.
    """

    def __init__(self, optimizer, scheduler_type='cosine',
                 max_epochs=100, warmup_epochs=5, min_lr=1e-6,
                 patience=10, factor=0.1, cyclical=False, base_lr=None):
        """
        Initialize LR scheduler.

        Args:
            optimizer: Optimizer instance
            scheduler_type: Type of scheduler ('cosine', 'linear', 'step', 'plateau', 'cyclical')
            max_epochs: Total number of epochs for training
            warmup_epochs: Number of warmup epochs
            min_lr: Minimum learning rate
            patience: Epochs to wait before reducing LR (for 'plateau')
            factor: Factor to reduce LR by (for 'step' and 'plateau')
            cyclical: Whether to use cyclical learning rate
            base_lr: Base learning rate for cyclical scheduler (optional)
        """
        self.optimizer = optimizer
        self.scheduler_type = scheduler_type.lower()
        self.max_epochs = max_epochs
        self.warmup_epochs = warmup_epochs
        self.min_lr = min_lr
        self.initial_lr = optimizer.get_lr()
        self.cyclical = cyclical
        self.base_lr = base_lr if base_lr is not None else self.initial_lr
        self.current_epoch = 0

        # Create scheduler based on type
        if scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer.optimizer,
                T_max=max_epochs - warmup_epochs,
                eta_min=min_lr
            )
        elif scheduler_type == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                optimizer.optimizer,
                step_size=max_epochs // 3,
                gamma=factor
            )
        elif scheduler_type == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer.optimizer,
                mode='min',
                factor=factor,
                patience=patience,
                min_lr=min_lr
            )
        elif scheduler_type == 'linear':
            self.scheduler = None  # Will be handled manually
        elif scheduler_type == 'cyclical':
            self.scheduler = None  # Cyclical LR handled manually
        else:
            raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

    def step(self, metrics=None):
        """
        Update learning rate based on epoch or metrics.

        Args:
            metrics: Validation metrics for plateau scheduler
        """
        self.current_epoch += 1

        # Apply warmup if in warmup phase
        if self.current_epoch <= self.warmup_epochs:
            lr = self.initial_lr * (self.current_epoch / self.warmup_epochs)
            self.optimizer.set_lr(lr)
            return lr

        # After warmup, use the selected scheduler
        if self.scheduler_type == 'linear':
            # Linear decay from initial_lr to min_lr
            progress = (self.current_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)
            progress = min(1.0, max(0.0, progress))
            lr = self.initial_lr - progress * (self.initial_lr - self.min_lr)
            self.optimizer.set_lr(lr)
            return lr
        elif self.scheduler_type == 'plateau':
            if metrics is not None:
                self.scheduler.step(metrics)
            else:
                raise ValueError("Metrics must be provided for 'plateau' scheduler")
        elif self.scheduler_type == 'cyclical':
            # Implement cyclical learning rate adjustments
            cycle_length = self.max_epochs // 2  # Or use a different strategy for cycle length
            cycle_progress = self.current_epoch % cycle_length
            lr = self.base_lr + (self.initial_lr - self.base_lr) * (
                        1 - math.cos(math.pi * cycle_progress / cycle_length)) / 2
            self.optimizer.set_lr(lr)
            return lr
        else:
            self.scheduler.step()

        return self.optimizer.get_lr()


def create_training_schedule(epochs: int, batch_size: int, data_size: int,
                             learning_rates: List[float], milestone_epochs: List[int] = None):
    """
    Create an advanced training schedule with specified learning rates at milestones.

    Args:
        epochs: Total number of training epochs
        batch_size: Batch size for training
        data_size: Size of the training dataset
        learning_rates: List of learning rates
        milestone_epochs: List of epoch indices for learning rate changes

    Returns:
        dict: Training schedule with iterations and learning rates
    """
    steps_per_epoch = math.ceil(data_size / batch_size)
    total_steps = steps_per_epoch * epochs

    # Set default milestones if not provided
    if milestone_epochs is None:
        milestone_epochs = [int(epochs * frac) for frac in [0.0, 0.3, 0.6, 0.8]]

    # Ensure we have enough learning rates
    if len(learning_rates) != len(milestone_epochs):
        raise ValueError("Number of learning rates must match number of milestones")

    # Create schedule dictionary
    schedule = {
        "total_epochs": epochs,
        "total_steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "milestones": []
    }

    # Add milestone details
    for i, (epoch, lr) in enumerate(zip(milestone_epochs, learning_rates)):
        next_epoch = milestone_epochs[i + 1] if i + 1 < len(milestone_epochs) else epochs
        steps = (next_epoch - epoch) * steps_per_epoch

        schedule["milestones"].append({
            "start_epoch": epoch,
            "end_epoch": next_epoch,
            "learning_rate": lr,
            "steps": steps
        })

    return schedule
