# /preprocessing/mri/normalization.py
"""
Intensity normalization methods for MRI preprocessing.
"""
import logging
from typing import Dict, Union, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

def normalize_intensity(mri_data: Dict[str, Union[np.ndarray, Dict]],
                        method: str = "z-score",
                        mask: Optional[np.ndarray] = None,
                        percentiles: Tuple[float, float] = (1.0, 99.0)) -> Dict[str, Union[np.ndarray, Dict]]:
    """
    Normalize intensity values in MRI images.
    
    Args:
        mri_data: Dictionary containing MRI data and metadata
        method: Normalization method ('z-score', 'min-max', or 'percentile')
        mask: Optional binary mask to restrict normalization to brain regions
        percentiles: Tuple of lower and upper percentiles for percentile normalization
        
    Returns:
        Dictionary with intensity-normalized MRI data
    """
    logger.info(f"Performing intensity normalization using {method} method")
    
    # Create a new dictionary to avoid modifying the input
    result = {key: value.copy() if hasattr(value, "copy") else value 
              for key, value in mri_data.items()}
    
    data = result['data']
    
    # Apply mask if provided
    if mask is not None:
        # Ensure mask is boolean
        mask = mask.astype(bool)
        # Get data within mask for normalization parameter calculation
        masked_data = data[mask]
    else:
        # Create a simple mask by excluding zero-valued voxels (background)
        mask = data > 0
        if np.any(mask):
            masked_data = data[mask]
        else:
            masked_data = data.flatten()
    
    # Perform normalization based on selected method
    if method == "z-score":
        # Z-score normalization: (x - mean) / std
        mean = np.mean(masked_data)
        std = np.std(masked_data)
        
        if std == 0:
            logger.warning("Standard deviation is zero. Using min-max normalization instead.")
            return normalize_intensity(mri_data, method="min-max", mask=mask)
        
        # Apply normalization to entire volume
        normalized_data = (data - mean) / std
        
        # Update metadata
        result['metadata']['normalization'] = {
            'method': 'z-score',
            'mean': float(mean),
            'std': float(std)
        }
        
    elif method == "min-max":
        # Min-max normalization: (x - min) / (max - min)
        min_val = np.min(masked_data)
        max_val = np.max(masked_data)
        
        if min_val == max_val:
            logger.warning("Min and max values are equal. Cannot perform min-max normalization.")
            normalized_data = data
        else:
            normalized_data = (data - min_val) / (max_val - min_val)
        
        # Update metadata
        result['metadata']['normalization'] = {
            'method': 'min-max',
            'min': float(min_val),
            'max': float(max_val)
        }
        
    elif method == "percentile":
        # Percentile normalization: Clip and normalize based on percentiles
        lower = np.percentile(masked_data, percentiles[0])
        upper = np.percentile(masked_data, percentiles[1])
        
        # Clip data
        clipped_data = np.clip(data, lower, upper)
        
        # Normalize to 0-1 range
        if lower == upper:
            logger.warning("Lower and upper percentiles are equal. Cannot perform percentile normalization.")
            normalized_data = data
        else:
            normalized_data = (clipped_data - lower) / (upper - lower)
        
        # Update metadata
        result['metadata']['normalization'] = {
            'method': 'percentile',
            'lower_percentile': percentiles[0],
            'upper_percentile': percentiles[1],
            'lower_value': float(lower),
            'upper_value': float(upper)
        }
        
    else:
        logger.error(f"Unknown normalization method: {method}")
        raise ValueError(f"Unknown normalization method: {method}")
    
    # Update the data with normalized values
    result['data'] = normalized_data
    logger.debug("Intensity normalization completed")
    
    return result