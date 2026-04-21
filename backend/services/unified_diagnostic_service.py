"""
Unified Diagnostic Service

Manages loading and inference for multiple diagnostic models:
- Alzheimer's Disease (MRI + Clinical Notes)
- Epilepsy Detection (EEG + Clinical Notes)

Features:
- Singleton pattern for efficient memory management
- Automatic model routing based on modality
- Thread-safe loading and inference
- Unified response format
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Literal
from threading import Lock
import torch

logger = logging.getLogger(__name__)

# Model types
ModelType = Literal["alzheimers", "epilepsy"]


class UnifiedDiagnosticService:
    """
    Unified service for managing multiple diagnostic models.

    Supports:
    - Alzheimer's Disease diagnosis (MRI + Clinical Notes)
    - Epilepsy detection (EEG + Clinical Notes)

    Thread-safe singleton implementation.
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
        """Initialize the unified diagnostic service (singleton)."""
        # Double-check with lock to prevent race conditions
        with self._lock:
            if self._initialized:
                return

            self.models = {}
            self.model_configs = {}
            self.device = None
            self._model_locks = {}  # Per-model locks for concurrent operations
            self._initialized = True

            logger.info("UnifiedDiagnosticService initialized")

    def load_alzheimers_model(
        self,
        checkpoint_path: str,
        device: str = 'auto'
    ) -> bool:
        """
        Load Alzheimer's disease diagnostic model.

        Args:
            checkpoint_path: Path to trained multimodal model checkpoint
            device: Device to use ('cuda', 'cpu', or 'auto')

        Returns:
            True if loaded successfully
        """
        with self._lock:
            try:
                from services.multimodal_inference import MultimodalInferenceService

                logger.info(f"Loading Alzheimer's model from {checkpoint_path}")

                # Create and load the multimodal inference service
                ad_service = MultimodalInferenceService()
                ad_service.load_model(checkpoint_path, device)

                self.models['alzheimers'] = ad_service
                self.model_configs['alzheimers'] = {
                    'checkpoint_path': checkpoint_path,
                    'device': str(ad_service.device),
                    'type': 'multimodal',
                    'modalities': ['mri', 'clinical_text'],
                    'classes': ['CN', 'MCI', 'AD']
                }

                logger.info("✓ Alzheimer's model loaded successfully")
                return True

            except Exception as e:
                logger.error(f"Failed to load Alzheimer's model: {str(e)}")
                return False

    def load_epilepsy_model(
        self,
        checkpoint_path: str,
        device: str = 'auto'
    ) -> bool:
        """
        Load Epilepsy detection model.

        Args:
            checkpoint_path: Path to trained EEG model checkpoint
            device: Device to use ('cuda', 'cpu', or 'auto')

        Returns:
            True if loaded successfully
        """
        with self._lock:
            try:
                from services.eeg_inference import get_eeg_service

                logger.info(f"Loading Epilepsy model from {checkpoint_path}")

                # Create and load the EEG inference service
                eeg_service = get_eeg_service()
                success = eeg_service.load_model(checkpoint_path, device)

                if success:
                    self.models['epilepsy'] = eeg_service
                    self.model_configs['epilepsy'] = {
                        'checkpoint_path': checkpoint_path,
                        'device': str(eeg_service.device),
                        'type': 'eeg',
                        'modalities': ['eeg'],
                        'classes': ['normal', 'seizure']
                    }

                    logger.info("✓ Epilepsy model loaded successfully")
                    return True
                else:
                    logger.error("Failed to load Epilepsy model")
                    return False

            except Exception as e:
                logger.error(f"Failed to load Epilepsy model: {str(e)}")
                return False

    def is_model_loaded(self, model_type: ModelType) -> bool:
        """Check if a specific model is loaded and ready."""
        if model_type not in self.models:
            return False

        model = self.models[model_type]

        # Check if it's a MultimodalInferenceService
        if hasattr(model, 'is_loaded'):
            return model.is_loaded()

        return model is not None

    def get_model_status(self) -> Dict:
        """Get status of all models."""
        status = {
            'alzheimers': {
                'loaded': self.is_model_loaded('alzheimers'),
                'config': self.model_configs.get('alzheimers', {})
            },
            'epilepsy': {
                'loaded': self.is_model_loaded('epilepsy'),
                'config': self.model_configs.get('epilepsy', {})
            },
            'device': str(self.device) if self.device else 'not_set',
            'cuda_available': torch.cuda.is_available()
        }

        return status

    def predict_alzheimers(
        self,
        clinical_text: str,
        mri_path: str,
        return_embeddings: bool = False
    ) -> Dict:
        """
        Run Alzheimer's disease prediction.

        Args:
            clinical_text: Clinical notes text
            mri_path: Path to MRI DICOM folder
            return_embeddings: Whether to return embeddings

        Returns:
            Prediction results dictionary

        Raises:
            RuntimeError: If model is not loaded
        """
        if not self.is_model_loaded('alzheimers'):
            raise RuntimeError(
                "Alzheimer's model not loaded. Call load_alzheimers_model() first."
            )

        try:
            model = self.models['alzheimers']
            result = model.predict(
                text=clinical_text,
                image_path=mri_path,
                return_embeddings=return_embeddings
            )

            # Add model type to result
            result['model_type'] = 'alzheimers'
            result['modality'] = 'mri'

            return result

        except Exception as e:
            logger.error(f"Alzheimer's prediction failed: {str(e)}")
            raise

    def predict_epilepsy(
        self,
        clinical_text: str,
        eeg_path: str,
        return_embeddings: bool = False
    ) -> Dict:
        """
        Run Epilepsy detection prediction.

        Args:
            clinical_text: Clinical notes text (currently not used, for future multimodal)
            eeg_path: Path to EEG recording file
            return_embeddings: Whether to return embeddings (not yet implemented)

        Returns:
            Prediction results dictionary

        Raises:
            RuntimeError: If model is not loaded
        """
        if not self.is_model_loaded('epilepsy'):
            raise RuntimeError(
                "Epilepsy model not loaded. "
                "Call load_epilepsy_model() first."
            )

        try:
            model = self.models['epilepsy']
            result = model.predict(
                eeg_path=eeg_path,
                return_probabilities=True
            )

            # Add model type to result
            result['model_type'] = 'epilepsy'
            result['modality'] = 'eeg'

            # Note: Clinical text integration will be added in future multimodal version
            if clinical_text:
                result['clinical_text_provided'] = True

            return result

        except Exception as e:
            logger.error(f"Epilepsy prediction failed: {str(e)}")
            raise

    def predict_auto(
        self,
        clinical_text: str,
        image_path: Optional[str] = None,
        signal_path: Optional[str] = None,
        return_embeddings: bool = False
    ) -> Dict:
        """
        Automatically route prediction based on available data.

        Args:
            clinical_text: Clinical notes text
            image_path: Path to MRI DICOM folder (for Alzheimer's)
            signal_path: Path to EEG file (for Epilepsy)
            return_embeddings: Whether to return embeddings

        Returns:
            Prediction results dictionary
        """
        if image_path:
            logger.info("Routing to Alzheimer's model (MRI detected)")
            return self.predict_alzheimers(
                clinical_text=clinical_text,
                mri_path=image_path,
                return_embeddings=return_embeddings
            )
        elif signal_path:
            logger.info("Routing to Epilepsy model (EEG detected)")
            return self.predict_epilepsy(
                clinical_text=clinical_text,
                eeg_path=signal_path,
                return_embeddings=return_embeddings
            )
        else:
            raise ValueError("Either image_path (MRI) or signal_path (EEG) must be provided")

    def unload_model(self, model_type: ModelType):
        """Unload a specific model from memory."""
        with self._lock:
            if model_type in self.models:
                model = self.models[model_type]

                # Call unload if available
                if hasattr(model, 'unload_model'):
                    model.unload_model()

                del self.models[model_type]
                logger.info(f"Model '{model_type}' unloaded from memory")

            # Clear GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def unload_all_models(self):
        """Unload all models from memory."""
        with self._lock:
            for model_type in list(self.models.keys()):
                self.unload_model(model_type)

            self.models = {}
            logger.info("All models unloaded from memory")


# Global instance
_unified_service = UnifiedDiagnosticService()


def get_unified_service() -> UnifiedDiagnosticService:
    """Get the global unified diagnostic service instance."""
    return _unified_service
