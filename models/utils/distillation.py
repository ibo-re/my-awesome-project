import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


class DistillationLoss(nn.Module):
    """
    Loss function for knowledge distillation.
    Combines cross-entropy loss with KL divergence between teacher and student.
    """

    def __init__(self, alpha=0.5, temperature=2.0, reduction='mean'):
        """
        Initialize distillation loss.

        Args:
            alpha: Weight for distillation loss vs. standard cross-entropy loss
            temperature: Temperature for softening probability distributions
            reduction: Specifies the reduction to apply to the output ('mean', 'sum', or 'none')
        """
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.reduction = reduction
        self.cross_entropy = nn.CrossEntropyLoss(reduction=reduction)

    def forward(self,
                student_logits: torch.Tensor,
                teacher_logits: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
        """
        Compute distillation loss.

        Args:
            student_logits: Logits from student model
            teacher_logits: Logits from teacher model
            labels: Ground truth labels

        Returns:
            Combined distillation loss
        """
        # Standard cross-entropy loss
        ce_loss = self.cross_entropy(student_logits, labels)

        # Distillation loss (KL divergence)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        log_soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        kd_loss = F.kl_div(log_soft_student, soft_teacher, reduction=self.reduction) * (self.temperature ** 2)

        # Combine losses
        return (1 - self.alpha) * ce_loss + self.alpha * kd_loss


class KnowledgeDistillation:
    """
    Knowledge distillation trainer for compressing medical models.
    Transfers knowledge from a larger teacher model to a smaller student model.
    """

    def __init__(self,
                 teacher_model: nn.Module,
                 student_model: nn.Module,
                 optimizer,
                 alpha: float = 0.5,
                 temperature: float = 2.0,
                 feature_distillation: bool = False,
                 logging_interval: int = 10):
        """
        Initialize knowledge distillation.

        Args:
            teacher_model: Teacher (larger) model
            student_model: Student (smaller) model
            optimizer: Optimizer for student model
            alpha: Weight for distillation loss vs. standard cross-entropy loss
            temperature: Temperature for softening probability distributions
            feature_distillation: Whether to also distill intermediate features
            logging_interval: Interval for logging during training
        """
        self.teacher_model = teacher_model
        self.student_model = student_model
        self.optimizer = optimizer
        self.feature_distillation = feature_distillation
        self.logging_interval = logging_interval

        # Set teacher model to evaluation mode
        self.teacher_model.eval()

        # Create distillation loss
        self.distillation_loss = DistillationLoss(alpha, temperature)

        # Feature distillation loss (if enabled)
        self.feature_loss = nn.MSELoss() if feature_distillation else None

        # Store intermediate features (if feature distillation is enabled)
        if feature_distillation:
            self.teacher_features = defaultdict(list)
            self.student_features = defaultdict(list)

            # Register hooks to capture intermediate features
            self._register_hooks()

    def _register_hooks(self):
        """Register hooks to capture intermediate features from both models."""
        for name, module in self.teacher_model.named_modules():
            if isinstance(module, nn.Conv2d):  # You can also extend this for other types of layers
                module.register_forward_hook(self._get_teacher_hook(name))

        for name, module in self.student_model.named_modules():
            if isinstance(module, nn.Conv2d):
                module.register_forward_hook(self._get_student_hook(name))

    def _get_teacher_hook(self, name):
        """Create hook function to capture teacher features."""

        def hook(module, input, output):
            self.teacher_features[name].append(output)

        return hook

    def _get_student_hook(self, name):
        """Create hook function to capture student features."""

        def hook(module, input, output):
            self.student_features[name].append(output)

        return hook

    def compute_feature_loss(self):
        """Compute loss between intermediate features of teacher and student."""
        if not self.feature_distillation:
            return 0.0

        total_loss = 0.0
        count = 0

        # Match features between teacher and student
        for t_name, t_feature in self.teacher_features.items():
            for s_name, s_feature in self.student_features.items():
                # Match layers with same spatial dimensions
                if t_feature[0].shape[2:] == s_feature[0].shape[2:]:
                    # Compute feature loss
                    loss = self.feature_loss(s_feature[0], t_feature[0].detach())  # Detach teacher's output
                    total_loss += loss
                    count += 1
                    break

        return total_loss / max(count, 1)

    def train_step(self, inputs: torch.Tensor, labels: torch.Tensor, step: int) -> Dict[str, float]:
        """
        Perform a single distillation training step.

        Args:
            inputs: Input batch
            labels: Ground truth labels
            step: Current training step (for logging purposes)

        Returns:
            Dictionary with loss values
        """
        self.teacher_model.eval()  # Teacher is fixed
        self.student_model.train()  # Student is being trained

        # Zero gradients
        self.optimizer.zero_grad()

        # Forward pass through teacher model (no grad)
        with torch.no_grad():
            teacher_logits = self.teacher_model(inputs)

        # Forward pass through student model
        student_logits = self.student_model(inputs)

        # Compute distillation loss
        loss = self.distillation_loss(student_logits, teacher_logits, labels)

        # Add feature distillation loss if enabled
        if self.feature_distillation:
            feature_loss = self.compute_feature_loss()
            loss += feature_loss
        else:
            feature_loss = 0.0

        # Backward pass and optimize
        loss.backward()
        self.optimizer.step()

        # Log training progress
        if step % self.logging_interval == 0:
            self._log_training_progress(step, loss, feature_loss)

        return {
            'total_loss': loss.item(),
            'feature_loss': feature_loss.item(),
            'distillation_loss': loss.item() - feature_loss.item()
        }

    def _log_training_progress(self, step: int, loss: float, feature_loss: float):
        """Log training progress periodically."""
        print(f"Step {step}: Total Loss = {loss:.4f}, Feature Loss = {feature_loss:.4f}")

    def validate(self, val_loader) -> Dict[str, float]:
        """
        Validate student model performance.

        Args:
            val_loader: Validation data loader

        Returns:
            Dictionary with validation metrics
        """
        self.student_model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                teacher_logits = self.teacher_model(inputs)
                student_logits = self.student_model(inputs)

                loss = self.distillation_loss(student_logits, teacher_logits, labels)
                total_loss += loss.item()

                _, predicted = torch.max(student_logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        return {
            'val_loss': total_loss / len(val_loader),
            'val_accuracy': correct / total
        }
