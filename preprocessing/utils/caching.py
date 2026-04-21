"""
Preprocessing caching utilities.

Provides functions for caching intermediate preprocessing results
to avoid redundant computations.
"""

import os
import json
import pickle
import hashlib
from typing import Any, Callable


class PreprocessingCache:
    """
    Cache for storing preprocessing results.
    
    Implements a simple disk-based cache for storing intermediate
    preprocessing results to avoid redundant computations.
    """
    
    def __init__(self, cache_dir: str = '.cache', use_hash: bool = True):
        """
        Initialize the cache.
        
        Args:
            cache_dir: Directory to store cache files
            use_hash: If True, use hash of input as cache key
        """
        self.cache_dir = cache_dir
        self.use_hash = use_hash
        
        # Create cache directory if it doesn't exist
        os.makedirs(cache_dir, exist_ok=True)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a value from cache.
        
        Args:
            key: Cache key
            default: Default value if key not found
            
        Returns:
            Cached value or default if not found
        """
        cache_path = self._get_cache_path(key)
        
        if not os.path.exists(cache_path):
            return default
        
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except Exception:
            # If loading fails, return default
            return default
    
    def set(self, key: str, value: Any) -> bool:
        """
        Store a value in cache.
        
        Args:
            key: Cache key
            value: Value to store
            
        Returns:
            True if successful, False otherwise
        """
        cache_path = self._get_cache_path(key)
        
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(value, f)
            return True
        except Exception:
            return False
    
    def delete(self, key: str) -> bool:
        """
        Delete a value from cache.
        
        Args:
            key: Cache key
            
        Returns:
            True if deleted, False if not found or error
        """
        cache_path = self._get_cache_path(key)
        
        if not os.path.exists(cache_path):
            return False
        
        try:
            os.remove(cache_path)
            return True
        except Exception:
            return False
    
    def clear(self) -> int:
        """
        Clear all cache entries.
        
        Returns:
            Number of entries cleared
        """
        count = 0
        
        if not os.path.exists(self.cache_dir):
            return 0
        
        for filename in os.listdir(self.cache_dir):
            file_path = os.path.join(self.cache_dir, filename)
            if os.path.isfile(file_path):
                try:
                    os.remove(file_path)
                    count += 1
                except Exception:
                    pass
        
        return count
    
    def _get_cache_path(self, key: str) -> str:
        """Get the file path for a cache key."""
        if self.use_hash:
            # Hash the key to ensure valid filename
            hashed_key = hashlib.md5(key.encode()).hexdigest()
            return os.path.join(self.cache_dir, f"{hashed_key}.pickle")
        else:
            # Ensure key is a valid filename
            safe_key = "".join(c for c in key if c.isalnum() or c in "._-")
            return os.path.join(self.cache_dir, f"{safe_key}.pickle")
    
    def cached_function(self, func: Callable) -> Callable:
        """
        Decorator for caching function results.
        
        Args:
            func: Function to cache
            
        Returns:
            Decorated function with caching
        """
        def wrapper(*args, **kwargs):
            # Create a cache key from function name and arguments
            key_parts = [func.__name__]
            key_parts.extend(str(arg) for arg in args)
            key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
            key = "::".join(key_parts)
            
            # Try to get from cache
            cached_result = self.get(key)
            
            if cached_result is not None:
                return cached_result
            
            # Compute and cache result
            result = func(*args, **kwargs)
            self.set(key, result)
            
            return result
        
        return wrapper