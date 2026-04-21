"""
Text preprocessing module.

Provides functions for cleaning and preprocessing text data
for machine learning and NLP tasks.
"""

import re
import unicodedata
import string
from typing import List, Dict, Optional


class TextPreprocessor:
    """
    Text preprocessing for NLP and machine learning tasks.
    
    Provides methods for cleaning, normalizing, and preparing
    text data for further analysis.
    """
    
    def __init__(self, 
                lowercase: bool = True,
                normalize_unicode: bool = True,
                remove_html: bool = True,
                remove_numbers: bool = False,
                remove_urls: bool = True,
                remove_email: bool = True):
        """
        Initialize the text preprocessor.
        
        Args:
            lowercase: Whether to convert text to lowercase
            normalize_unicode: Whether to normalize unicode characters
            remove_html: Whether to remove HTML tags
            remove_numbers: Whether to remove numbers
            remove_urls: Whether to remove URLs
            remove_email: Whether to remove email addresses
        """
        self.lowercase = lowercase
        self.normalize_unicode = normalize_unicode
        self.remove_html = remove_html
        self.remove_numbers = remove_numbers
        self.remove_urls = remove_urls
        self.remove_email = remove_email
        
        # Common patterns
        self.html_pattern = re.compile(r'<.*?>')
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.number_pattern = re.compile(r'\d+')
        
    def preprocess(self, text: str, custom_patterns: Optional[Dict[str, str]] = None) -> str:
        """
        Preprocess text applying all configured cleaners.
        
        Args:
            text: Input text to preprocess
            custom_patterns: Optional dictionary of {pattern: replacement} for custom regex replacements
            
        Returns:
            Preprocessed text
        """
        if not text:
            return ""
        
        # Apply all configured preprocessing steps
        if self.remove_html:
            text = self.html_pattern.sub(' ', text)
            
        if self.remove_urls:
            text = self.url_pattern.sub(' ', text)
            
        if self.remove_email:
            text = self.email_pattern.sub(' ', text)
            
        if self.remove_numbers:
            text = self.number_pattern.sub(' ', text)
            
        if self.normalize_unicode:
            text = self._normalize_unicode(text)
            
        if self.lowercase:
            text = text.lower()
            
        # Apply custom patterns if provided
        if custom_patterns:
            for pattern, replacement in custom_patterns.items():
                text = re.sub(pattern, replacement, text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _normalize_unicode(self, text: str) -> str:
        """Normalize unicode characters to ASCII."""
        return unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')
    
    def batch_preprocess(self, texts: List[str], custom_patterns: Optional[Dict[str, str]] = None) -> List[str]:
        """
        Preprocess a batch of texts.
        
        Args:
            texts: List of input texts to preprocess
            custom_patterns: Optional dictionary of {pattern: replacement} for custom regex replacements
            
        Returns:
            List of preprocessed texts
        """
        return [self.preprocess(text, custom_patterns) for text in texts]
    
    def remove_stopwords(self, text: str, stopwords: List[str]) -> str:
        """
        Remove stopwords from text.
        
        Args:
            text: Input text
            stopwords: List of stopwords to remove
            
        Returns:
            Text with stopwords removed
        """
        words = text.split()
        filtered_words = [word for word in words if word.lower() not in stopwords]
        return ' '.join(filtered_words)
    
    def replace_words(self, text: str, replacements: Dict[str, str]) -> str:
        """
        Replace words according to a replacement dictionary.
        
        Args:
            text: Input text
            replacements: Dictionary mapping words to their replacements
            
        Returns:
            Text with words replaced
        """
        words = text.split()
        replaced_words = [replacements.get(word.lower(), word) for word in words]
        return ' '.join(replaced_words)