# models/model_registry.py
import importlib
import logging
import torch
import hashlib
import time
from typing import Dict, Type, Any, Optional, Callable, List
from pathlib import Path
from preprocessing.utils.caching import PreprocessingCache
from .config.model_config import ModelConfig


# Set up logging
logger = logging.getLogger(__name__)

# Global registry instance
_registry = {}


# Custom Exceptions
class ModelRegistryError(Exception):
    """Base exception for model registry errors."""
    pass


class ModelNotFoundError(ModelRegistryError):
    """Raised when a requested model is not found."""
    pass


class PreprocessingError(ModelRegistryError):
    """Raised when preprocessing fails."""
    pass


class ModelInitializationError(ModelRegistryError):
    """Raised when model initialization fails."""
    pass


class DeviceError(ModelRegistryError):
    """Raised when device operations fail."""
    pass


class ModelRegistry:
    """
    Advanced model registry with lifecycle management and safety features.
    Features:
    - Automatic device detection (GPU/CPU)
    - Configurable model initialization
    - Checkpoint verification
    - Memory cleanup
    - Preprocessing cache integration
    """

    _models: Dict[str, Dict[str, Any]] = {}  # {name: {"class": class, "config": config}}
    _active_instances: Dict[str, Any] = {}
    _preprocessing_cache = PreprocessingCache(cache_dir='.preprocessing_cache')

    @classmethod
    def register(cls, name: str, config: Optional[dict] = None):
        """
        Decorator for model registration with optional configuration.
        
        Args:
            name: Unique identifier for the model
            config: Optional default configuration parameters
            
        Returns:
            Decorator function that registers the model class
        """
        def decorator(model_class):
            # Use centralized config if available, otherwise use provided config
            try:
                model_config = ModelConfig.get_config(name)
                logger.info(f"Using centralized config for model '{name}'")
            except ValueError:
                model_config = config or {}
                if config:
                    ModelConfig.set_config(name, config)
                logger.debug(f"Using provided config for model '{name}': {config}")
            
            cls._models[name] = {
                "class": model_class,
                "config": model_config
            }
            logger.debug(f"Registered model '{name}' with config: {model_config}")
            return model_class

        return decorator

    @classmethod
    def get_model(cls, name: str, device: str = "auto", 
                  preprocess_data: Optional[Any] = None, 
                  preprocessor: Optional[Callable] = None, 
                  **kwargs) -> torch.nn.Module:
        """
        Get initialized model instance with preprocessing cache support.
        
        Args:
            name: Model name in registry
            device: Computing device ('auto', 'cuda', 'cpu')
            preprocess_data: Raw data that needs preprocessing
            preprocessor: Function to preprocess data if needed
            **kwargs: Additional arguments for model initialization
            
        Returns:
            Initialized model instance with processed data if applicable
        """
        try:
            # Import model if not already registered
            if name not in cls._models:
                cls._try_import_model(name)

            # Validate model name exists after import attempt
            if name not in cls._models:
                available_models = list(cls._models.keys())
                raise ModelNotFoundError(
                    f"Model '{name}' not found. Available models: {available_models}"
                )

            # Determine appropriate device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Validate device availability
            if device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA requested but not available, falling back to CPU")
                device = "cpu"

            # Apply preprocessing with caching if needed
            if cls._should_apply_preprocessing(preprocess_data, preprocessor):
                try:
                    processed_data = cls._get_preprocessed_data(name, preprocess_data, preprocessor)
                    kwargs['processed_data'] = processed_data
                except Exception as e:
                    raise PreprocessingError(f"Failed to preprocess data for model '{name}': {str(e)}") from e

            # Initialize model with merged configuration
            model_info = cls._models[name]
            merged_config = {**model_info["config"], **kwargs}
            
            # Validate required configuration
            try:
                instance = model_info["class"](**merged_config)
            except TypeError as e:
                raise ModelInitializationError(
                    f"Failed to initialize model '{name}' with config {merged_config}: {str(e)}"
                ) from e
            
            # Move to device with error handling
            try:
                instance = instance.to(device)
            except RuntimeError as e:
                raise DeviceError(f"Failed to move model '{name}' to device '{device}': {str(e)}") from e
                
            instance.eval()  # Default to inference mode
            cls._active_instances[name] = instance
            
            logger.info(f"Initialized model '{name}' on {device}")
            return instance
            
        except (ModelNotFoundError, PreprocessingError, ModelInitializationError, DeviceError):
            # Re-raise our custom exceptions
            raise
        except Exception as e:
            # Catch any unexpected errors
            logger.error(f"Unexpected error initializing model '{name}': {str(e)}")
            raise ModelRegistryError(f"Failed to initialize model '{name}': {str(e)}") from e

    @classmethod
    def _should_apply_preprocessing(cls, data: Any, preprocessor: Callable) -> bool:
        """
        Check if preprocessing should be applied.
        
        Args:
            data: Input data
            preprocessor: Preprocessing function
            
        Returns:
            True if both data and preprocessor are provided
        """
        return data is not None and preprocessor is not None

    @classmethod
    def _get_preprocessed_data(cls, model_name: str, data: Any, preprocessor: Callable) -> Any:
        """
        Get preprocessed data, either from cache or by applying preprocessor.
        
        Args:
            model_name: Name of the model
            data: Raw input data
            preprocessor: Function to process data
            
        Returns:
            Processed data
        """
        # Create cache key from model name, data hash, and preprocessor name
        data_hash = cls._get_data_hash(data)
        preprocessor_name = preprocessor.__name__
        cache_key = f"{model_name}::{preprocessor_name}::{data_hash}"
        
        # Try to get processed data from cache
        processed_data = cls._preprocessing_cache.get(cache_key)
        
        # If not in cache, process and cache the data
        if processed_data is None:
            logger.info(f"Cache miss for {cache_key}, preprocessing data")
            processed_data = preprocessor(data)
            cls._preprocessing_cache.set(cache_key, processed_data)
            logger.info(f"Cached preprocessed data with key {cache_key}")
        else:
            logger.info(f"Cache hit for {cache_key}, using cached preprocessed data")
            
        return processed_data

    @classmethod
    def load_checkpoint(cls, name: str, checkpoint_path: Path, 
                        preprocess_data: Optional[Any] = None,
                        preprocessor: Optional[Callable] = None, 
                        map_device: bool = True, 
                        strict: bool = True):
        """
        Load model checkpoint with preprocessing support.
        
        Args:
            name: Model name
            checkpoint_path: Path to checkpoint file
            preprocess_data: Raw data that needs preprocessing
            preprocessor: Function to preprocess data if needed
            map_device: Whether to map tensors to model's device
            strict: Whether to enforce strict state_dict matching
            
        Returns:
            Model with loaded weights and preprocessed data
            
        Raises:
            FileNotFoundError: If checkpoint file doesn't exist
            RuntimeError: If checkpoint loading fails
        """
        # Verify checkpoint exists
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint {checkpoint_path} not found")

        # Initialize model with preprocessing if needed
        model = cls.get_model(
            name, 
            preprocess_data=preprocess_data, 
            preprocessor=preprocessor
        )
        device = next(model.parameters()).device if map_device else "cpu"

        # Load checkpoint safely
        try:
            state_dict = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(state_dict, strict=strict)
        except Exception as e:
            cls.clear_instance(name)
            raise RuntimeError(f"Error loading {name} checkpoint: {str(e)}")

        logger.info(f"Successfully loaded checkpoint for model {name} from {checkpoint_path}")
        return model

    @classmethod
    def _try_import_model(cls, name: str):
        """
        Attempt to dynamically import model module.
        
        Args:
            name: Model name to import
            
        Raises:
            ValueError: If model can't be imported
        """
        try:
            module_path = f"models.{name.replace('-', '/')}"
            importlib.import_module(module_path)
            logger.info(f"Successfully imported model {name}")
        except ImportError:
            raise ValueError(f"Model {name} not found and cannot be imported")

    @classmethod
    def clear_instance(cls, name: str):
        """
        Release model from memory and clear GPU cache.
        
        Args:
            name: Model name to clear
        """
        if name in cls._active_instances:
            del cls._active_instances[name]
            logger.info(f"Cleared model {name} from memory")
        torch.cuda.empty_cache()

    @classmethod
    def list_available(cls) -> Dict[str, Dict[str, Any]]:
        """
        Return detailed model inventory.
        
        Returns:
            Dictionary of model names and their configurations
        """
        return {name: info["config"] for name, info in cls._models.items()}

    @classmethod
    def validate_model_config(cls, name: str, required_keys: List[str]):
        """
        Validate model configuration has required keys.
        
        Args:
            name: Model name
            required_keys: List of required configuration keys
            
        Raises:
            ValueError: If model doesn't exist or missing required keys
        """
        if name not in cls._models:
            raise ValueError(f"Model {name} not found in the registry.")

        model_config = cls._models[name]["config"]

        missing_keys = [key for key in required_keys if key not in model_config]
        if missing_keys:
            raise ValueError(f"Missing configuration keys for model {name}: {', '.join(missing_keys)}")

        logger.info(f"Model configuration for {name} is valid.")

    @classmethod
    def get_device(cls, name: str) -> str:
        """
        Return the device where the model is loaded.
        
        Args:
            name: Model name
            
        Returns:
            Device string ('cuda', 'cpu', etc.)
            
        Raises:
            ValueError: If model is not active
        """
        if name not in cls._active_instances:
            raise ValueError(f"Model {name} is not active or loaded.")
        return next(cls._active_instances[name].parameters()).device

    @classmethod
    def reset_device(cls, name: str, device: str = "auto"):
        """
        Move model to a different device.
        
        Args:
            name: Model name
            device: Target device
            
        Raises:
            ValueError: If model is not active
        """
        if name not in cls._active_instances:
            raise ValueError(f"Model {name} is not active or loaded.")

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        instance = cls._active_instances[name]
        instance.to(device)
        logger.info(f"Model {name} has been moved to {device}")
    
    @classmethod
    def _get_data_hash(cls, data: Any) -> str:
        """
        Generate a hash for input data to use as part of cache key.
        
        Args:
            data: Input data to hash
            
        Returns:
            MD5 hash string of data representation
        """
        try:
            # For numpy arrays and pandas dataframes
            if hasattr(data, 'shape') and hasattr(data, 'dtype'):
                # Include shape and a sample of data in the hash
                data_sample = str(data.flatten()[:100]) if hasattr(data, 'flatten') else str(data)
                hash_input = f"{data.shape}:{data.dtype}:{data_sample}"
            # For dictionaries
            elif isinstance(data, dict):
                hash_input = str(sorted(data.items()))
            # For lists and other iterables
            elif hasattr(data, '__iter__') and not isinstance(data, str):
                hash_input = str(list(data)[:100] if hasattr(data, '__len__') and len(data) > 100 else list(data))
            # For other types
            else:
                hash_input = str(data)
                
            return hashlib.md5(hash_input.encode()).hexdigest()
        except Exception as e:
            # If hashing fails, use a timestamp as fallback
            logger.warning(f"Failed to hash data: {e}, using fallback hash")
            return f"fallback-hash-{time.time()}"
    
    @classmethod
    def clear_preprocessing_cache(cls) -> int:
        """
        Clear all preprocessed data from cache.
        
        Returns:
            Number of cache entries cleared
        """
        count = cls._preprocessing_cache.clear()
        logger.info(f"Cleared {count} entries from preprocessing cache")
        return count
    
    @classmethod
    def set_preprocessing_cache_dir(cls, cache_dir: str):
        """
        Set a custom directory for the preprocessing cache.
        
        Args:
            cache_dir: Directory path for cache files
        """
        cls._preprocessing_cache = PreprocessingCache(cache_dir=cache_dir)
        logger.info(f"Set preprocessing cache directory to {cache_dir}")
    
    @classmethod
    def update_model_config(cls, model_name: str, config_updates: Dict[str, Any]):
        """
        Update configuration for a registered model.
        
        Args:
            model_name: Name of the model to update
            config_updates: Dictionary of configuration updates
            
        Raises:
            ValueError: If model is not registered
        """
        if model_name not in cls._models:
            raise ValueError(f"Model '{model_name}' is not registered")
        
        # Update both centralized config and registry
        ModelConfig.update_config(model_name, config_updates)
        cls._models[model_name]["config"].update(config_updates)
        
        # Clear active instance to force reinitialization with new config
        if model_name in cls._active_instances:
            cls.clear_instance(model_name)
        
        logger.info(f"Updated configuration for model '{model_name}': {config_updates}")
    
    @classmethod
    def get_model_config(cls, model_name: str) -> Dict[str, Any]:
        """
        Get current configuration for a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary containing model configuration
            
        Raises:
            ValueError: If model is not registered
        """
        if model_name not in cls._models:
            try:
                return ModelConfig.get_config(model_name)
            except ValueError:
                raise ValueError(f"Model '{model_name}' configuration not found")
        
        return cls._models[model_name]["config"].copy()
    
    @classmethod
    def load_config_from_file(cls, config_file: Path):
        """
        Load model configurations from a JSON file.
        
        Args:
            config_file: Path to configuration file
        """
        ModelConfig.load_from_file(config_file)
        
        # Update existing registered models with new configs
        for model_name in cls._models.keys():
            try:
                new_config = ModelConfig.get_config(model_name)
                cls._models[model_name]["config"] = new_config
                
                # Clear active instances to force reinitialization
                if model_name in cls._active_instances:
                    cls.clear_instance(model_name)
                    
                logger.info(f"Updated config for registered model '{model_name}' from file")
            except ValueError:
                continue  # Skip if no config found for this model
    
    @classmethod
    def save_config_to_file(cls, config_file: Path):
        """
        Save current model configurations to a JSON file.
        
        Args:
            config_file: Path where to save configuration file
        """
        # Sync current registry configs to centralized config
        for model_name, model_info in cls._models.items():
            ModelConfig.set_config(model_name, model_info["config"])
        
        ModelConfig.save_to_file(config_file)


# Module-level convenience functions
def register_model(name: str, config: Optional[Dict] = None):
    """
    Decorator to register a model class with the registry.

    Args:
        name: Name to register the model under
        config: Optional configuration dictionary

    Returns:
        The decorated model class
    """
    return ModelRegistry.register(name, config)


def get_model(name: str, device: str = "auto", **kwargs):
    """
    Get a model instance from the registry.
    
    Args:
        name: Name of the model
        device: Device to load model on
        **kwargs: Additional arguments for model initialization
    
    Returns:
        Model instance
    """
    return ModelRegistry.get_model(name, device, **kwargs)


def load_checkpoint(name: str, checkpoint_path: Path, device: str = "auto", **kwargs):
    """
    Load a model with a checkpoint.
    
    Args:
        name: Name of the model
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
        **kwargs: Additional arguments
    
    Returns:
        Model instance with loaded checkpoint
    """
    return ModelRegistry.load_checkpoint(name, checkpoint_path, device, **kwargs)


def clear_instance(model_name: str = None):
    """
    Clear active model instance(s).
    
    Args:
        model_name: Optional specific model to clear
    """
    ModelRegistry.clear_instance(model_name)


def list_available_models():
    """
    List all available models in the registry.
    
    Returns:
        List of model names
    """
    return ModelRegistry.list_available_models()