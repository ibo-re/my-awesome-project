"""
EEG Inference Service

Service for loading and running inference with the trained EEG seizure detection model.
Handles EEG signal preprocessing and prediction.
"""

import logging
from pathlib import Path
from typing import Dict, Optional
import torch
import torch.nn as nn
import numpy as np
from threading import Lock
import psutil

logger = logging.getLogger(__name__)


def check_available_memory(required_gb: float) -> bool:
    """
    Check if sufficient memory is available for model loading.

    Args:
        required_gb: Required memory in GB

    Returns:
        True if sufficient memory available

    Raises:
        RuntimeError: If insufficient memory
    """
    try:
        available_gb = psutil.virtual_memory().available / (1024**3)
        if available_gb < required_gb:
            raise RuntimeError(
                f"Insufficient memory. Required: {required_gb:.1f}GB, "
                f"Available: {available_gb:.1f}GB"
            )
        logger.info(f"Memory check passed: {available_gb:.1f}GB available (need {required_gb:.1f}GB)")
        return True
    except Exception as e:
        logger.error(f"Memory check failed: {str(e)}")
        raise

# Label mapping for seizure detection
LABEL_MAP = {'normal': 0, 'seizure': 1}
LABEL_NAMES = ['normal', 'seizure']


class EEGInferenceService:
    """
    Service for EEG-based seizure detection inference.

    Loads trained CNN-Transformer EEG model and provides prediction capabilities.
    Thread-safe singleton pattern for efficient memory management.
    """

    _instance = None
    _lock = Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._initialized = False
                    cls._instance = instance
        return cls._instance

    def __init__(self):
        """Initialize the EEG inference service (singleton)."""
        # Double-check with lock to prevent race conditions
        with self._lock:
            if self._initialized:
                return

            self.model = None
            self.device = None
            self.checkpoint_path = None
            self.config = {}
            self._initialized = True

            logger.info("EEGInferenceService initialized")

    def load_model(self, checkpoint_path: str, device: str = 'auto') -> bool:
        """
        Load the trained EEG model from checkpoint.

        Args:
            checkpoint_path: Path to the trained model checkpoint
            device: Device to use ('cuda', 'cpu', or 'auto')

        Returns:
            True if model loaded successfully
        """
        with self._lock:
            try:
                # Check memory availability (EEG model ~500MB + overhead)
                check_available_memory(required_gb=1.0)

                checkpoint_file = Path(checkpoint_path)
                if not checkpoint_file.exists():
                    logger.error(f"Checkpoint not found: {checkpoint_path}")
                    return False

                # Determine device
                if device == 'auto':
                    self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                else:
                    self.device = torch.device(device)

                logger.info(f"Loading EEG model from {checkpoint_path} to {self.device}")

                # Load checkpoint
                checkpoint = torch.load(
                    checkpoint_path,
                    map_location=self.device,
                    weights_only=False  # Needed for numpy objects in checkpoint
                )

                # Extract configuration
                self.config = checkpoint.get('config', {})

                # Load model from registry
                try:
                    import sys
                    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
                    from models import get_model

                    # Get the CNN-Transformer EEG model
                    self.model = get_model('eeg_ct_epilepsy')

                except Exception as e:
                    logger.error(f"Failed to load model from registry: {e}")
                    raise

                # Load state dict
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.to(self.device)
                self.model.eval()

                self.checkpoint_path = checkpoint_path

                # Log model info
                best_f1 = checkpoint.get('best_val_f1', 'N/A')
                best_acc = checkpoint.get('best_val_acc', 'N/A')
                epoch = checkpoint.get('epoch', 'N/A')

                logger.info(f"✓ EEG model loaded successfully")
                logger.info(f"  - Epoch: {epoch}")
                logger.info(f"  - Best Val F1: {best_f1}")
                logger.info(f"  - Best Val Acc: {best_acc}")
                logger.info(f"  - Device: {self.device}")

                return True

            except Exception as e:
                logger.error(f"Failed to load EEG model: {str(e)}", exc_info=True)
                self.model = None
                return False

    def is_loaded(self) -> bool:
        """Check if model is loaded and ready."""
        return self.model is not None

    def preprocess_eeg(self, eeg_path: str) -> Optional[torch.Tensor]:
        """
        Load and preprocess EEG data from file.

        Args:
            eeg_path: Path to EEG file (.edf, .npy, or other formats)

        Returns:
            Preprocessed EEG tensor (batch, channels, time) or None if failed
        """
        try:
            file_path = Path(eeg_path)

            if not file_path.exists():
                logger.error(f"EEG file not found: {eeg_path}")
                return None

            # Handle different file formats
            if file_path.suffix == '.npy':
                # NumPy array format
                eeg_data = np.load(eeg_path)

            elif file_path.suffix == '.edf':
                # EDF format (requires mne or pyedflib)
                try:
                    import mne
                    raw = mne.io.read_raw_edf(eeg_path, preload=True, verbose=False)
                    eeg_data = raw.get_data()  # Shape: (channels, time)
                except ImportError:
                    logger.error("mne library required for EDF files. Install with: pip install mne")
                    return None

            else:
                logger.error(f"Unsupported EEG file format: {file_path.suffix}")
                return None

            # Ensure correct shape (channels, time)
            if eeg_data.ndim == 1:
                logger.error(f"Invalid EEG data shape: {eeg_data.shape}. Expected 2D (channels, time)")
                return None

            # Add batch dimension and convert to tensor
            eeg_tensor = torch.from_numpy(eeg_data).float()

            if eeg_tensor.ndim == 2:
                eeg_tensor = eeg_tensor.unsqueeze(0)  # Add batch dimension

            return eeg_tensor

        except Exception as e:
            logger.error(f"Failed to preprocess EEG data: {str(e)}", exc_info=True)
            return None

    def predict(
        self,
        eeg_path: str,
        return_probabilities: bool = True
    ) -> Dict:
        """
        Run seizure detection prediction on EEG data.

        Args:
            eeg_path: Path to EEG recording file
            return_probabilities: Whether to return class probabilities

        Returns:
            Dictionary containing prediction results

        Raises:
            RuntimeError: If model is not loaded
        """
        if not self.is_loaded():
            raise RuntimeError("EEG model not loaded. Call load_model() first.")

        try:
            # Preprocess EEG data
            eeg_tensor = self.preprocess_eeg(eeg_path)
            if eeg_tensor is None:
                raise ValueError(f"Failed to load EEG data from {eeg_path}")

            # Move to device
            eeg_tensor = eeg_tensor.to(self.device)

            # Run inference
            with torch.no_grad():
                logits = self.model(eeg_tensor)
                probabilities = torch.softmax(logits, dim=1)
                predicted_class_idx = torch.argmax(probabilities, dim=1).item()

            # Get predicted class name
            predicted_class = LABEL_NAMES[predicted_class_idx]
            confidence = probabilities[0, predicted_class_idx].item()

            # Build result
            result = {
                'prediction': predicted_class,
                'confidence': float(confidence),
                'diagnosis': predicted_class,
                'predicted_class': predicted_class,  # For compatibility
            }

            if return_probabilities:
                result['probabilities'] = {
                    label: float(probabilities[0, idx].item())
                    for idx, label in enumerate(LABEL_NAMES)
                }
                result['class_probabilities'] = result['probabilities']  # Alias

            # Add metadata
            result['model_type'] = 'eeg_seizure_detection'
            result['modality'] = 'eeg'
            result['eeg_path'] = str(eeg_path)

            logger.info(f"EEG prediction: {predicted_class} (confidence: {confidence:.3f})")

            return result

        except Exception as e:
            logger.error(f"EEG prediction failed: {str(e)}", exc_info=True)
            raise

    def unload_model(self):
        """Unload model from memory."""
        with self._lock:
            if self.model is not None:
                del self.model
                self.model = None

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                logger.info("EEG model unloaded from memory")


# Global instance
_eeg_service = EEGInferenceService()


def get_eeg_service() -> EEGInferenceService:
    """Get the global EEG inference service instance."""
    return _eeg_service
