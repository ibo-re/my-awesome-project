"""
Input validation utilities.

Provides functions for validating input data before preprocessing.
"""

import os
import numpy as np
from typing import Any, List, Union, Tuple


class InputValidator:
    """
    Validator for preprocessing input data.
    
    Provides methods for validating and checking various input types
    before processing to prevent errors during preprocessing.
    """
    
    @staticmethod
    def validate_file_exists(filepath: str) -> bool:
        """
        Check if a file exists.
        
        Args:
            filepath: Path to the file
            
        Returns:
            True if file exists, False otherwise
        """
        return os.path.isfile(filepath)
    
    @staticmethod
    def validate_extensions(filepath: str, valid_extensions: List[str]) -> bool:
        """
        Check if a file has a valid extension.
        
        Args:
            filepath: Path to the file
            valid_extensions: List of valid extensions (e.g., ['.txt', '.csv'])
            
        Returns:
            True if extension is valid, False otherwise
        """
        _, ext = os.path.splitext(filepath)
        return ext.lower() in [e.lower() for e in valid_extensions]
    
    @staticmethod
    def validate_non_empty(data: Any) -> bool:
        """
        Check if data is not empty.
        
        Args:
            data: Input data to check
            
        Returns:
            True if not empty, False otherwise
        """
        if data is None:
            return False
        
        if isinstance(data, (str, list, dict, tuple, set)):
            return len(data) > 0
        
        if isinstance(data, (np.ndarray)):
            return data.size > 0
        
        # For other types, assume non-empty
        return True
    
    @staticmethod
    def validate_shape(data: np.ndarray, expected_shape: Tuple, allow_flexible: bool = False) -> bool:
        """
        Validate the shape of numpy array data.
        
        Args:
            data: Input numpy array
            expected_shape: Expected shape (can contain None for flexible dimensions)
            allow_flexible: If True, only check dimensions that are not None
            
        Returns:
            True if shape matches expectations, False otherwise
        """
        if not isinstance(data, np.ndarray):
            return False
        
        if len(data.shape) != len(expected_shape):
            return False
        
        for i, (dim, expected) in enumerate(zip(data.shape, expected_shape)):
            if expected is not None and dim != expected:
                return False
        
        return True
    
    @staticmethod
    def validate_range(data: Union[int, float, np.ndarray], min_val: float, max_val: float) -> bool:
        """
        Check if numeric data is within a specified range.
        
        Args:
            data: Input numeric data
            min_val: Minimum allowed value
            max_val: Maximum allowed value
            
        Returns:
            True if all values are within range, False otherwise
        """
        if isinstance(data, (int, float)):
            return min_val <= data <= max_val
        
        if isinstance(data, np.ndarray):
            return np.all((data >= min_val) & (data <= max_val))
        
        return False
    
    @staticmethod
    def validate_text_input(text: str, min_length: int = 1) -> bool:
        """
        Validate text input for preprocessing.
        
        Args:
            text: Input text to validate
            min_length: Minimum text length
            
        Returns:
            True if valid, False otherwise
        """
        if not isinstance(text, str):
            return False
        
        if len(text.strip()) < min_length:
            return False
        
        return True
    
    @staticmethod
    def validate_batch_texts(texts: List[str], min_length: int = 1) -> List[bool]:
        """
        Validate a batch of text inputs.
        
        Args:
            texts: List of text inputs
            min_length: Minimum text length
            
        Returns:
            List of boolean validation results for each text
        """
        if not isinstance(texts, list):
            return [False]
        
        return [InputValidator.validate_text_input(text, min_length) for text in texts]