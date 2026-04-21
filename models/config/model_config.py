# models/config/model_config.py
from typing import Dict, Any, Optional
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)


class ModelConfig:
    """Centralized configuration management for neural models"""
    
    _configs: Dict[str, Dict[str, Any]] = {
        # Medical imaging models
        "unet3d-epilepsy": {
            "in_channels": 1,
            "out_channels": 4,
            "feature_maps": [32, 64, 128, 256],
            "dropout": 0.5,
            "batch_norm": True,
            "activation": "softmax",
            "temperature": 2.0,
            "alpha": 0.5
        },
        
        # EEG analysis models
        "eeg_vae_epilepsy": {
            "input_channels": 21,
            "latent_size": 32,
            "recon_loss_weight": 0.7,
            "beta": 0.1,
            "input_length": 256,
            "temperature": 1.5,
            "threshold": 3.0
        },
        
        "eeg_ct_epilepsy": {
            "in_channels": 21,
            "num_classes": 3,
            "embed_dim": 128,
            "num_heads": 4,
            "num_blocks": 3,
            "sampling_rate": 256,
            "dropout": 0.2,
            "temperature": 1.8,
            "learning_rate": 0.001
        },
        
        # Clinical text models
        "biogpt-epilepsy-v1": {
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "max_seq_length": 2048,
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 0.9,
            "max_generation_length": 512
        },
        
        # Clinical decision support
        "clinical_bert_epilepsy": {
            "pretrained_name": "emilyalsentzer/Bio_ClinicalBERT",
            "num_labels": 15,
            "dropout_prob": 0.2,
            "max_length": 512
        },
        
        # 3D ResNet for MRI classification
        "resnet3d-classification": {
            "in_channels": 1,
            "num_classes": 3,
            "layers": [2, 2, 2, 2],
            "block_type": "basic",
            "dropout": 0.5
        },

        # Cross-modal models
        "multimodal_fusion_epilepsy": {
            "eeg_dim": 128,
            "imaging_dim": 256,
            "text_dim": 768,
            "fusion_dim": 512,
            "num_classes": 3,
            "dropout": 0.3,
            "temperature": 1.5,
            "weight_eeg": 0.4,
            "weight_imaging": 0.4,
            "weight_text": 0.2
        }
    }
    
    @classmethod
    def get_config(cls, model_name: str) -> Dict[str, Any]:
        """Get configuration for a specific model"""
        if model_name not in cls._configs:
            raise ValueError(f"Configuration not found for model: {model_name}")
        return cls._configs[model_name].copy()
    
    @classmethod
    def update_config(cls, model_name: str, updates: Dict[str, Any]):
        """Update configuration for a model"""
        if model_name not in cls._configs:
            cls._configs[model_name] = {}
        cls._configs[model_name].update(updates)
        logger.info(f"Updated config for {model_name}: {updates}")
    
    @classmethod
    def set_config(cls, model_name: str, config: Dict[str, Any]):
        """Set complete configuration for a model"""
        cls._configs[model_name] = config
        logger.info(f"Set complete config for {model_name}")
    
    @classmethod
    def load_from_file(cls, config_path: Path):
        """Load configurations from JSON file"""
        try:
            with open(config_path, 'r') as f:
                file_configs = json.load(f)
            cls._configs.update(file_configs)
            logger.info(f"Loaded configurations from {config_path}")
        except FileNotFoundError:
            logger.warning(f"Config file not found: {config_path}")
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in config file {config_path}: {e}")
    
    @classmethod
    def save_to_file(cls, config_path: Path):
        """Save current configurations to JSON file"""
        try:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            with open(config_path, 'w') as f:
                json.dump(cls._configs, f, indent=2)
            logger.info(f"Saved configurations to {config_path}")
        except Exception as e:
            logger.error(f"Failed to save config to {config_path}: {e}")
    
    @classmethod
    def list_models(cls) -> list:
        """List all available model configurations"""
        return list(cls._configs.keys())
    
    @classmethod
    def validate_config(cls, model_name: str, required_keys: Optional[list] = None) -> bool:
        """Validate model configuration has required keys"""
        if model_name not in cls._configs:
            return False
        
        if required_keys:
            config = cls._configs[model_name]
            return all(key in config for key in required_keys)
        
        return True
    
    @classmethod
    def get_hyperparameters(cls, model_name: str) -> Dict[str, Any]:
        """Get only hyperparameters (temperature, learning_rate, etc.)"""
        config = cls.get_config(model_name)
        hyperparams = {}
        
        hyperparam_keys = [
            'temperature', 'learning_rate', 'dropout', 'alpha', 'beta',
            'threshold', 'top_k', 'top_p', 'weight_eeg', 'weight_imaging', 
            'weight_text', 'classification_threshold', 'recon_loss_weight'
        ]
        
        for key in hyperparam_keys:
            if key in config:
                hyperparams[key] = config[key]
        
        return hyperparams
    
    @classmethod
    def get_architecture_params(cls, model_name: str) -> Dict[str, Any]:
        """Get only architecture parameters (sizes, layers, etc.)"""
        config = cls.get_config(model_name)
        arch_params = {}
        
        arch_keys = [
            'in_channels', 'out_channels', 'hidden_size', 'num_layers',
            'num_heads', 'embed_dim', 'vocab_size', 'max_seq_length',
            'feature_maps', 'latent_size', 'num_classes', 'input_channels',
            'num_hidden_layers', 'num_attention_heads', 'intermediate_size',
            'max_position_embeddings', 'sampling_rate', 'input_length',
            'num_blocks', 'eeg_dim', 'imaging_dim', 'text_dim', 'fusion_dim'
        ]
        
        for key in arch_keys:
            if key in config:
                arch_params[key] = config[key]
        
        return arch_params