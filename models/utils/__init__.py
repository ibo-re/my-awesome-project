# /models/utils/__init__.py

"""
Utility module for supporting model operations such as optimization, quantization, distillation, and pruning.
This module consolidates various utilities that assist in training and improving model performance.
"""

from .optimization import Optimizer, LearningRateScheduler
from .quantization import quantize_model, QuantizationConfig
from .distillation import KnowledgeDistillation, DistillationLoss
from .pruning import prune_model, calculate_sparsity

# Expose these utilities for easy access
__all__ = [
    'Optimizer',  # Class for model optimization during training
    'LearningRateScheduler',  # Scheduler to adjust the learning rate dynamically
    'quantize_model',  # Function for quantizing a model to reduce model size
    'QuantizationConfig',  # Configuration class for model quantization parameters
    'KnowledgeDistillation',  # Class for distilling knowledge from a teacher model to a student model
    'DistillationLoss',  # Loss function for knowledge distillation
    'prune_model',  # Function for pruning model weights to reduce complexity
    'calculate_sparsity'  # Function to calculate the sparsity of the pruned model
]
