"""
Model inference code for the diagnostic agent.
This module handles the interaction with the BioGPT model.
"""

import logging
import asyncio
import time
from typing import Dict, Any, Optional, List, Union
import os
import numpy as np
import json

# Assuming a TensorFlow or PyTorch backend for the model
try:
    import tensorflow as tf
    BACKEND = "tensorflow"
except ImportError:
    try:
        import torch
        BACKEND = "pytorch"
    except ImportError:
        BACKEND = "none"
        logging.warning("Neither TensorFlow nor PyTorch found. Using dummy backend.")

logger = logging.getLogger(__name__)

from pathlib import Path
from models import load_checkpoint


class BioGPTInferer:
    """Inference class for BioGPT model used in diagnostic report generation."""

    def __init__(self):
        self.model = load_checkpoint(
            "biogpt-epilepsy-v1",
            Path("models/checkpoints/diagnostic/biogpt/epilepsy_v1.pt"),
            map_device=True
        )

    def generate_report(self, clinical_notes):
        """Generate a diagnostic report from clinical notes."""
        return self.model.generate(
            clinical_notes,
            max_length=512,
            temperature=0.7
        )


class DiagnosticInferenceEngine:
    """
    Handles model inference for biomedical language models used in diagnostics.
    Supports both synchronous and asynchronous inference.
    """

    def __init__(self, model_path: str, 
                 cache_dir: Optional[str] = None,
                 max_retries: int = 3,
                 timeout: int = 30,
                 use_gpu: bool = True):
        """
        Initialize the inference engine.
        
        Args:
            model_path: Path to the model weights
            cache_dir: Directory to cache model outputs
            max_retries: Maximum number of retry attempts
            timeout: Timeout in seconds for inference
            use_gpu: Whether to use GPU acceleration
        """
        self.model_path = model_path
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.timeout = timeout
        self.use_gpu = use_gpu
        self.model = None
        self.tokenizer = None
        self.inference_lock = asyncio.Lock()
        
        # Initialize model and tokenizer
        self._initialize_model()
        
        # Set up caching
        if cache_dir and not os.path.exists(cache_dir):
            os.makedirs(cache_dir, exist_ok=True)
            
        logger.info(f"Initialized DiagnosticInferenceEngine with model: {model_path}")
    
    def _initialize_model(self):
        """
        Initialize the model and tokenizer.
        This method will be specific to the model architecture used.
        """
        try:
            if BACKEND == "tensorflow":
                self._initialize_tf_model()
            elif BACKEND == "pytorch":
                self._initialize_torch_model()
            else:
                self._initialize_dummy_model()
                
            logger.info("Successfully loaded diagnostic model and tokenizer")
        except Exception as e:
            logger.error(f"Failed to initialize model: {str(e)}", exc_info=True)
            self._initialize_dummy_model()  # Fallback to dummy model
    
    def _initialize_tf_model(self):
        """Initialize TensorFlow model."""
        # Placeholder for TF implementation
        # In a real implementation, this would load a saved model
        logger.info("Loading TensorFlow model")
        self.model = "tf_model_placeholder"
        self.tokenizer = "tf_tokenizer_placeholder"
        
    def _initialize_torch_model(self):
        """Initialize PyTorch model."""
        # Placeholder for PyTorch implementation
        # In a real implementation, this would load a saved model
        import torch
        logger.info("Loading PyTorch model")
        self.model = "torch_model_placeholder"
        self.tokenizer = "torch_tokenizer_placeholder"
        
        if self.use_gpu and torch.cuda.is_available():
            logger.info("CUDA is available, using GPU")
            self.device = torch.device("cuda")
        else:
            logger.info("Using CPU for inference")
            self.device = torch.device("cpu")
    
    def _initialize_dummy_model(self):
        """Initialize a dummy model for testing."""
        logger.warning("Using dummy model for testing purposes")
        self.model = "dummy_model"
        self.tokenizer = "dummy_tokenizer"
    
    async def run_inference(self, prompt: str, 
                           temperature: float = 0.7, 
                           max_tokens: int = 512,
                           stop_sequences: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Run asynchronous inference on the model.
        
        Args:
            prompt: The input prompt for the model
            temperature: Sampling temperature (higher = more random)
            max_tokens: Maximum number of tokens to generate
            stop_sequences: List of sequences that stop generation
            
        Returns:
            Dictionary containing generated text and metadata
        """
        # First check cache
        if self.cache_dir:
            cache_key = self._generate_cache_key(prompt, temperature, max_tokens)
            cached_result = self._check_cache(cache_key)
            if cached_result:
                logger.debug("Using cached inference result")
                return cached_result
        
        # Acquire lock to prevent concurrent inference (if the model doesn't support it)
        async with self.inference_lock:
            start_time = time.time()
            attempt = 0
            
            while attempt < self.max_retries:
                try:
                    logger.debug(f"Running inference attempt {attempt+1}/{self.max_retries}")
                    
                    # Run the actual inference
                    if BACKEND == "tensorflow":
                        result = await self._run_tf_inference(prompt, temperature, max_tokens, stop_sequences)
                    elif BACKEND == "pytorch":
                        result = await self._run_torch_inference(prompt, temperature, max_tokens, stop_sequences)
                    else:
                        result = await self._run_dummy_inference(prompt, temperature, max_tokens, stop_sequences)
                    
                    # Add metadata
                    result["metadata"] = {
                        "inference_time": time.time() - start_time,
                        "model": self.model_path,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "timestamp": time.time()
                    }
                    
                    # Cache result
                    if self.cache_dir:
                        self._cache_result(cache_key, result)
                    
                    return result
                    
                except asyncio.TimeoutError:
                    logger.warning(f"Inference timed out after {self.timeout}s. Attempt {attempt+1}/{self.max_retries}")
                    attempt += 1
                except Exception as e:
                    logger.error(f"Inference error: {str(e)}. Attempt {attempt+1}/{self.max_retries}", exc_info=True)
                    attempt += 1
            
            # If we get here, all attempts failed
            logger.error(f"All {self.max_retries} inference attempts failed")
            return {
                "status": "error",
                "message": f"Inference failed after {self.max_retries} attempts",
                "generated_text": "",
                "metadata": {
                    "inference_time": time.time() - start_time,
                    "model": self.model_path,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "timestamp": time.time()
                }
            }
    
    async def _run_tf_inference(self, prompt: str, temperature: float, 
                               max_tokens: int, stop_sequences: Optional[List[str]]) -> Dict:
        """Run inference using TensorFlow model."""
        # This would contain the actual TensorFlow code
        # For now, we'll use a placeholder 
        await asyncio.sleep(0.1)  # Simulate processing time
        
        return {
            "status": "success",
            "generated_text": self._generate_sample_diagnostic_output(),
            "prompt": prompt,
            "finish_reason": "stop"
        }
    
    async def _run_torch_inference(self, prompt: str, temperature: float, 
                                  max_tokens: int, stop_sequences: Optional[List[str]]) -> Dict:
        """Run inference using PyTorch model."""
        # This would contain the actual PyTorch code
        # For now, we'll use a placeholder 
        await asyncio.sleep(0.1)  # Simulate processing time
        
        return {
            "status": "success",
            "generated_text": self._generate_sample_diagnostic_output(),
            "prompt": prompt,
            "finish_reason": "stop"
        }
    
    async def _run_dummy_inference(self, prompt: str, temperature: float, 
                                  max_tokens: int, stop_sequences: Optional[List[str]]) -> Dict:
        """Run dummy inference for testing."""
        await asyncio.sleep(0.5)  # Simulate processing time
        
        # Generate dummy output
        return {
            "status": "success",
            "generated_text": self._generate_sample_diagnostic_output(),
            "prompt": prompt,
            "finish_reason": "stop"
        }
    
    def _generate_sample_diagnostic_output(self) -> str:
        """Generate sample diagnostic output for testing."""
        return """
PRIMARY DIAGNOSIS:
Acute Bronchitis (95%)

DIFFERENTIAL DIAGNOSIS:
Pneumonia (45%)
Allergic Rhinitis (30%)
Asthma Exacerbation (25%)

SUPPORTING EVIDENCE:
- Productive cough with yellow sputum
- Low-grade fever (100.4°F)
- Normal breath sounds in most lung fields
- Duration of symptoms (3 days)
- No significant chest pain

RECOMMENDED TESTS:
- Chest X-ray if symptoms persist beyond 1 week
- Sputum culture if fever increases
- Pulmonary function tests if history of asthma
"""
    
    def _generate_cache_key(self, prompt: str, temperature: float, max_tokens: int) -> str:
        """Generate a cache key for the inference parameters."""
        key_components = [
            prompt.strip(),
            f"temp_{temperature}",
            f"max_{max_tokens}"
        ]
        
        # Create a deterministic string representation
        key_str = "_".join(key_components)
        
        # Use a hash function for a shorter key
        import hashlib
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _check_cache(self, cache_key: str) -> Optional[Dict]:
        """Check if a result exists in the cache."""
        if not self.cache_dir:
            return None
            
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.json")
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cache: {str(e)}")
                return None
        return None
    
    def _cache_result(self, cache_key: str, result: Dict) -> None:
        """Cache an inference result."""
        if not self.cache_dir:
            return
            
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.json")
        try:
            with open(cache_path, 'w') as f:
                json.dump(result, f)
        except Exception as e:
            logger.warning(f"Failed to write cache: {str(e)}")
    
    def synchronous_inference(self, prompt: str, 
                             temperature: float = 0.7, 
                             max_tokens: int = 512,
                             stop_sequences: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Run synchronous inference (blocking version).
        
        Args:
            prompt: The input prompt for the model
            temperature: Sampling temperature
            max_tokens: Maximum number of tokens to generate
            stop_sequences: List of sequences that stop generation
            
        Returns:
            Dictionary containing generated text and metadata
        """
        # Create an event loop if there isn't one
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        
        # Run the async function and return the result
        return loop.run_until_complete(
            self.run_inference(prompt, temperature, max_tokens, stop_sequences)
        )
    
    async def batch_inference(self, prompts: List[str], 
                             temperature: float = 0.7, 
                             max_tokens: int = 512) -> List[Dict]:
        """
        Run inference on a batch of prompts.
        
        Args:
            prompts: List of input prompts
            temperature: Sampling temperature
            max_tokens: Maximum tokens per generation
            
        Returns:
            List of inference results
        """
        # Create tasks for each prompt
        tasks = [
            self.run_inference(prompt, temperature, max_tokens)
            for prompt in prompts
        ]
        
        # Run them concurrently and return results
        return await asyncio.gather(*tasks)
    
    def clear_cache(self) -> None:
        """Clear the inference cache."""
        if not self.cache_dir or not os.path.exists(self.cache_dir):
            return
            
        for filename in os.listdir(self.cache_dir):
            if filename.endswith('.json'):
                try:
                    os.remove(os.path.join(self.cache_dir, filename))
                except Exception as e:
                    logger.warning(f"Failed to delete cache file {filename}: {str(e)}")