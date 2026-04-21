# /preprocessing/mri/skull_strip.py
"""
Skull stripping functionality for MRI preprocessing.
"""
import logging
from typing import Dict, Union

import numpy as np

logger = logging.getLogger(__name__)

def save_temp_nifti(data, affine):
    """
    Utility function to save a temporary NIfTI file.
    
    Args:
        data: The MRI data array
        affine: The affine transformation matrix
        
    Returns:
        Path to the saved temporary NIfTI file
    """
    import tempfile
    import nibabel as nib
    
    temp_file = tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False)
    img = nib.Nifti1Image(data, affine)
    img.to_filename(temp_file.name)
    return temp_file.name

def skull_strip(mri_data: Dict[str, Union[np.ndarray, Dict]], 
                method: str = "bet", 
                intensity_threshold: float = 0.1,
                remove_small_objects: bool = True, 
                largest_component_only: bool = True) -> Dict[str, Union[np.ndarray, Dict]]:
    """
    Remove skull and non-brain tissue from MRI images.
    
    Args:
        mri_data: Dictionary containing MRI data and metadata
        method: Skull stripping method ('bet', 'watershed', or 'simple')
        intensity_threshold: Threshold value for simple method
        remove_small_objects: Remove small objects from the mask
        largest_component_only: Keep only the largest connected component
        
    Returns:
        Dictionary with skull-stripped MRI data
    """
    logger.info(f"Starting skull stripping process using {method} method")
    logger.debug(f"Input data shape: {mri_data['data'].shape}")
    logger.debug(f"Input metadata: {mri_data.get('metadata', {})}")
    logger.debug(f"Skull stripping method: {method}")
    logger.debug(f"Intensity threshold: {intensity_threshold}")
    
    # Create a new dictionary to avoid modifying the input
    result = {key: value.copy() if hasattr(value, "copy") else value 
              for key, value in mri_data.items()}
    
    # Ensure metadata exists
    if 'metadata' not in result:
        result['metadata'] = {}
    
    data = result['data']
    
    if method == "bet":
        # Brain Extraction Tool (requires FSL)
        try:
            from nipype.interfaces import fsl
            import nibabel as nib
            
            # Set up BET
            bet = fsl.BET()
            bet.inputs.in_file = save_temp_nifti(data, result.get('affine', np.eye(4)))
            bet.inputs.out_file = "bet_output.nii.gz"
            bet.inputs.mask = True
            
            # Run BET
            bet_result = bet.run()
            
            # Load the resulting mask
            mask_img = nib.load(bet_result.outputs.mask_file)
            mask = mask_img.get_fdata().astype(bool)
            
            # Apply mask to original data
            result['data'] = data * mask
            result['metadata']['skull_stripped'] = True
            result['metadata']['skull_strip_method'] = 'bet'
            
            logger.debug(f"Mask shape: {mask.shape}")
            logger.debug(f"Mask dtype: {mask.dtype}")
            
        except ImportError as e:
            logger.error(f"Error importing required library for BET: {e}")
            logger.warning("Falling back to simple method.")
            return skull_strip(mri_data, method="simple", intensity_threshold=intensity_threshold,
                              remove_small_objects=remove_small_objects, 
                              largest_component_only=largest_component_only)
    
    elif method == "watershed":
        try:
            from skimage.segmentation import watershed
            from scipy import ndimage
            from skimage.filters import threshold_otsu
            from skimage.feature import peak_local_max
            
            # Simple Otsu thresholding for initial mask
            thresh = threshold_otsu(data)
            binary = data > thresh
            
            # Distance transform for watershed
            distance = ndimage.distance_transform_edt(binary)
            
            # Find local maxima (markers)
            coords = peak_local_max(distance, min_distance=20)
            mask = np.zeros(distance.shape, dtype=bool)
            mask[tuple(coords.T)] = True
            markers, _ = ndimage.label(mask)
            
            # Apply watershed
            labels = watershed(-distance, markers, mask=binary)
            
            # Assume the largest connected component is the brain
            sizes = ndimage.sum(binary, labels, range(1, labels.max() + 1))
            brain_label = np.argmax(sizes) + 1
            brain_mask = labels == brain_label
            
            # Apply mask to original data
            result['data'] = data * brain_mask
            result['metadata']['skull_stripped'] = True
            result['metadata']['skull_strip_method'] = 'watershed'
            
            logger.debug(f"Mask shape: {brain_mask.shape}")
            logger.debug(f"Mask dtype: {brain_mask.dtype}")
            
        except ImportError as e:
            logger.error(f"Error importing required library for watershed: {e}")
            logger.warning("Falling back to simple method.")
            return skull_strip(mri_data, method="simple", intensity_threshold=intensity_threshold,
                              remove_small_objects=remove_small_objects, 
                              largest_component_only=largest_component_only)
    
    else:  # "simple" method
        # Simple intensity-based thresholding
        # Normalize data to 0-1 range for thresholding
        norm_data = (data - data.min()) / (data.max() - data.min())
        
        # Create binary mask
        mask = norm_data > intensity_threshold
        
        if remove_small_objects:
            try:
                from scipy import ndimage
                mask = ndimage.binary_opening(mask, iterations=2)
            except ImportError as e:
                logger.warning(f"SciPy not installed for morphological operations: {e}")
                logger.warning("Using simple thresholding without morphological operations.")
        
        if largest_component_only:
            try:
                from scipy import ndimage
                labeled, num_features = ndimage.label(mask)
                sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
                
                if len(sizes) > 0:
                    largest_label = np.argmax(sizes) + 1
                    mask = labeled == largest_label
            except ImportError as e:
                logger.warning(f"SciPy not installed for component labeling: {e}")
                logger.warning("Using simple thresholding without largest component selection.")
        
        # Apply mask to original data
        result['data'] = data * mask
        result['metadata']['skull_stripped'] = True
        result['metadata']['skull_strip_method'] = 'simple'
        
        logger.debug(f"Mask shape: {mask.shape}")
        logger.debug(f"Mask dtype: {mask.dtype}")
    
    logger.info("Skull stripping completed successfully")
    logger.debug(f"Output data shape: {result['data'].shape}")
    logger.debug(f"Output metadata: {result['metadata']}")
    
    return result