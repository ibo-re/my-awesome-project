"""
Text tokenization module.

Provides utilities for tokenizing text data for NLP processing.
"""

import re
import nltk
from typing import List, Dict, Optional, Union, Callable
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Try to download necessary NLTK resources, fail gracefully if offline
try:
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    pass


class Tokenizer:
    """
    Text tokenization for NLP preprocessing.
    
    Provides methods for splitting text into tokens with options for
    stemming, lemmatization, and custom token processing.
    """
    
    def __init__(self, lowercase: bool = True, remove_punctuation: bool = True):
        """
        Initialize the tokenizer.
        
        Args:
            lowercase: Whether to convert text to lowercase
            remove_punctuation: Whether to remove punctuation from text
        """
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
    
    def tokenize(self, 
                text: str, 
                by_sentence: bool = False,
                stem: bool = False,
                lemmatize: bool = False,
                min_length: int = 1,
                custom_filter: Optional[Callable[[str], bool]] = None) -> Union[List[str], List[List[str]]]:
        """
        Tokenize the input text.
        
        Args:
            text: Input text to tokenize
            by_sentence: If True, tokenize by sentence then by word
            stem: If True, apply stemming to tokens
            lemmatize: If True, apply lemmatization to tokens
            min_length: Minimum token length to keep
            custom_filter: Optional custom filter function for tokens
            
        Returns:
            Tokenized text as list of tokens or list of lists (for by_sentence)
        """
        if not text:
            return [] if not by_sentence else [[]]
        
        # Preprocess text
        processed_text = self._preprocess(text)
        
        # Tokenize by sentence first if required
        if by_sentence:
            sentences = sent_tokenize(processed_text)
            result = []
            
            for sentence in sentences:
                tokens = self._tokenize_text(sentence, stem, lemmatize, min_length, custom_filter)
                if tokens:  # Only add non-empty token lists
                    result.append(tokens)
            
            return result
        
        # Otherwise tokenize the entire text
        return self._tokenize_text(processed_text, stem, lemmatize, min_length, custom_filter)
    
    def _preprocess(self, text: str) -> str:
        """Preprocess text before tokenization."""
        # Convert to lowercase if required
        if self.lowercase:
            text = text.lower()
        
        # Remove punctuation if required
        if self.remove_punctuation:
            text = re.sub(r'[^\w\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _tokenize_text(self, 
                      text: str, 
                      stem: bool = False,
                      lemmatize: bool = False,
                      min_length: int = 1,
                      custom_filter: Optional[Callable[[str], bool]] = None) -> List[str]:
        """Internal method to tokenize text into words."""
        # Tokenize to words
        tokens = word_tokenize(text)
        
        # Filter by length
        tokens = [t for t in tokens if len(t) >= min_length]
        
        # Apply stemming if required
        if stem:
            tokens = [self.stemmer.stem(t) for t in tokens]
        
        # Apply lemmatization if required
        if lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        
        # Apply custom filter if provided
        if custom_filter:
            tokens = [t for t in tokens if custom_filter(t)]
        
        return tokens
    
    def create_vocabulary(self, texts: List[str], min_freq: int = 1) -> Dict[str, int]:
        """
        Create a vocabulary from a list of texts.
        
        Args:
            texts: List of text documents
            min_freq: Minimum frequency for a token to be included
            
        Returns:
            Dictionary mapping tokens to their frequencies
        """
        word_freq = {}
        
        for text in texts:
            tokens = self.tokenize(text)
            for token in tokens:
                word_freq[token] = word_freq.get(token, 0) + 1
        
        # Filter by minimum frequency
        vocabulary = {word: freq for word, freq in word_freq.items() if freq >= min_freq}
        
        return vocabulary