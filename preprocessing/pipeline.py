# /preprocessing/pipeline.py
"""
TFX pipeline definition for neuroimaging preprocessing.
"""
import os
import logging
from typing import Dict, Optional, Any

class PreprocessingPipeline:
    """
    A flexible preprocessing pipeline for neuroimaging data including MRI, EEG, and text.
    
    This pipeline orchestrates the preprocessing steps for different modalities
    and ensures proper data flow between components.
    """
    
    def __init__(self, config: Dict[str, Any], cache_dir: Optional[str] = None):
        """
        Initialize the preprocessing pipeline.
        
        Args:
            config: Dictionary containing configuration parameters for preprocessing
            cache_dir: Directory to store cached preprocessing results
        """
        self.config = config
        self.cache_dir = cache_dir
        self.steps = []
        self.logger = logging.getLogger(__name__)
        
        # Initialize cache if provided
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            self.logger.info(f"Caching enabled. Using cache directory: {cache_dir}")
    
    def add_step(self, step_fn, modality: str, name: Optional[str] = None):
        """
        Add a preprocessing step to the pipeline.
        
        Args:
            step_fn: Function that implements the preprocessing step
            modality: The data modality this step applies to ('mri', 'eeg', or 'text')
            name: Optional name for the step
        """
        step_name = name or f"{modality}_{len(self.steps)}"
        self.steps.append({
            "function": step_fn,
            "modality": modality,
            "name": step_name
        })
        self.logger.debug(f"Added preprocessing step: {step_name}")
        return self
    
    def run(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the preprocessing pipeline on the input data.
        
        Args:
            data: Dictionary containing input data for different modalities
            
        Returns:
            Dictionary containing preprocessed data
        """
        self.logger.info("Starting preprocessing pipeline")
        
        # Create a copy of the data to avoid modifying the input
        processed_data = {key: value.copy() if hasattr(value, "copy") else value 
                          for key, value in data.items()}
        
        # Execute each step in sequence
        for i, step in enumerate(self.steps):
            step_name = step["name"]
            modality = step["modality"]
            
            self.logger.info(f"Executing step {i+1}/{len(self.steps)}: {step_name}")
            
            # Execute the step function
            if modality in processed_data:
                try:
                    processed_data[modality] = step["function"](processed_data[modality])
                    self.logger.debug(f"Step {step_name} completed successfully")
                except Exception as e:
                    self.logger.error(f"Error in step {step_name}: {str(e)}")
                    raise
            else:
                self.logger.warning(f"Modality '{modality}' not found in data, skipping step {step_name}")
        
        self.logger.info("Preprocessing pipeline completed")
        return processed_data