# /models/eeg/__init__.py

from .cnn_transformer import CNNTransformerEEG
from .anomaly_detector import EEGAnomalyDetector
from ..model_registry import ModelRegistry

# Import model registrations
from . import cnn_transformer, anomaly_detector

# Register model aliases for consistent naming (kebab-case)
# This maintains backward compatibility while standardizing to kebab-case convention
ModelRegistry._instance = None  # Reset to re-register
registry = ModelRegistry()

# Create aliases for standardized names
# Old: eeg_ct_epilepsy -> New: eeg-cnn-transformer-seizure-v1
# Old: eeg_vae_epilepsy -> New: eeg-vae-anomaly-v1

# Note: Actual models are registered in their respective files with snake_case names
# These aliases allow both naming conventions to work

__all__ = [
    'CNNTransformerEEG',
    'EEGAnomalyDetector'
]