# models/__init__.py

# Import core registry first to enable dynamic model loading
from .model_registry import ModelRegistry

# Export registry functionality at package level
from .model_registry import (
    register_model,
    get_model,
    load_checkpoint,
    clear_instance,
    list_available_models
)

# Import logging module
import logging

# Create logger
logger = logging.getLogger(__name__)

# Import subpackages to trigger their registrations
from . import (
    diagnostic,
    imaging,
    eeg,
    simulation,
    utils
)

# Package metadata
__version__ = "0.2.0"
__all__ = [
    "ModelRegistry",
    "register_model",
    "get_model",
    "load_checkpoint",
    "clear_instance",
    "list_available_models",
    "diagnostic",
    "imaging",
    "eeg",
    "simulation",
    "utils"
]

# Enable automatic format checking for medical AI models
_HAS_MEDICAL_SPECIALIZATION = True


# Initialize registry hooks when package is imported
def _initialize_registry():
    """Register built-in models from submodules."""
    try:
        # Dynamically import models from the submodules
        _import_models_from_submodules()
    except ImportError as e:
        raise RuntimeError(f"Failed to initialize model registry: {str(e)}")


def _import_models_from_submodules():
    """Dynamically load models from submodules into the registry."""
    try:
        # Attempt to import models from diagnostic submodule
        from .diagnostic import biogpt, clinical_bert
        # Attempt to import models from imaging submodule
        from .imaging import unet3d, segmentation, resnet3d
        # Attempt to import models from eeg submodule
        from .eeg import cnn_transformer, anomaly_detector
        # Attempt to import models from simulation submodule
        from .simulation import neural_mass

        # You can also add more models to the registry dynamically here
        # Each model is automatically registered when imported as long as the `register_model` decorator is used

    except ImportError as e:
        logger.error(f"Model import failed: {e}")
        raise e


# Automatically initialize the registry when the package is imported
_initialize_registry()