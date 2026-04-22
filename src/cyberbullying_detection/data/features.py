"""Feature extraction utilities for cyberbullying detection."""

import re
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Feature extraction for cyberbullying detection."""
    
    def __init__(self, 
                 max_features: int = 10000,
                 ngram_range: tuple = (1, 2),
                 min_df: int = 2,
                 max_df: float = 0.95):
        """Initialize the feature extractor.
        
        Args:
            max_features: Maximum number of features for TF-IDF
            ngram_range: N-gram range for text features
            min_df: Minimum document frequency
            max_df: Maximum document frequency
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        
        # Initialize vectorizers
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            stop_words='english',
            lowercase=True,
            strip_accents='unicode'
        )
        
        self.count_vectorizer = CountVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            stop_words='english',
            lowercase=True,
            strip_accents='unicode'
        )
        
        # Initialize scaler for numerical features
        self.scaler = StandardScaler()
        
        # Feature names for interpretability
        self.feature_names_ = None
        
    def extract_linguistic_features(self, texts: List[str]) -> pd.DataFrame:
        """Extract linguistic features from text.
        
        Args:
            texts: List of text strings
            
        Returns:
            DataFrame with linguistic features
        """
        features = []
        
        for text in texts:
            feature_dict = {}
            
            # Basic text statistics
            feature_dict['char_count'] = len(text)
            feature_dict['word_count'] = len(text.split())
            feature_dict['sentence_count'] = len(re.split(r'[.!?]+', text))
            feature_dict['avg_word_length'] = np.mean([len(word) for word in text.split()]) if text.split() else 0
            
            # Punctuation and special characters
            feature_dict['exclamation_count'] = text.count('!')
            feature_dict['question_count'] = text.count('?')
            feature_dict['period_count'] = text.count('.')
            feature_dict['comma_count'] = text.count(',')
            feature_dict['caps_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if text else 0
            
            # Character type ratios
            feature_dict['digit_ratio'] = sum(1 for c in text if c.isdigit()) / len(text) if text else 0
            feature_dict['alpha_ratio'] = sum(1 for c in text if c.isalpha()) / len(text) if text else 0
            feature_dict['space_ratio'] = sum(1 for c in text if c.isspace()) / len(text) if text else 0
            
            # Repetition patterns
            feature_dict['repeated_chars'] = len(re.findall(r'(.)\1{2,}', text))
            feature_dict['repeated_words'] = len([word for word in text.split() if len(word) > 2 and text.count(word) > 1])
            
            # Emotional indicators
            feature_dict['caps_words'] = len([word for word in text.split() if word.isupper() and len(word) > 1])
            feature_dict['repeated_punctuation'] = len(re.findall(r'[!?]{2,}', text))
            
            # URL and mention patterns
            feature_dict['url_count'] = len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text))
            feature_dict['mention_count'] = len(re.findall(r'@\w+', text))
            feature_dict['hashtag_count'] = len(re.findall(r'#\w+', text))
            
            features.append(feature_dict)
        
        return pd.DataFrame(features)
    
    def extract_lexical_features(self, texts: List[str]) -> np.ndarray:
        """Extract lexical features using TF-IDF.
        
        Args:
            texts: List of text strings
            
        Returns:
            TF-IDF feature matrix
        """
        return self.tfidf_vectorizer.fit_transform(texts).toarray()
    
    def extract_count_features(self, texts: List[str]) -> np.ndarray:
        """Extract count-based features.
        
        Args:
            texts: List of text strings
            
        Returns:
            Count feature matrix
        """
        return self.count_vectorizer.fit_transform(texts).toarray()
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit feature extractors and transform texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            Combined feature matrix
        """
        logger.info(f"Extracting features from {len(texts)} texts")
        
        # Extract linguistic features
        linguistic_df = self.extract_linguistic_features(texts)
        linguistic_features = linguistic_df.values
        
        # Extract TF-IDF features
        tfidf_features = self.extract_lexical_features(texts)
        
        # Combine features
        combined_features = np.hstack([linguistic_features, tfidf_features])
        
        # Store feature names for interpretability
        linguistic_names = linguistic_df.columns.tolist()
        tfidf_names = [f"tfidf_{i}" for i in range(tfidf_features.shape[1])]
        self.feature_names_ = linguistic_names + tfidf_names
        
        logger.info(f"Extracted {combined_features.shape[1]} features total")
        logger.info(f"  - Linguistic features: {linguistic_features.shape[1]}")
        logger.info(f"  - TF-IDF features: {tfidf_features.shape[1]}")
        
        return combined_features
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform new texts using fitted extractors.
        
        Args:
            texts: List of text strings
            
        Returns:
            Feature matrix
        """
        if self.feature_names_ is None:
            raise ValueError("Feature extractor must be fitted first")
        
        # Extract linguistic features
        linguistic_df = self.extract_linguistic_features(texts)
        linguistic_features = linguistic_df.values
        
        # Transform TF-IDF features
        tfidf_features = self.tfidf_vectorizer.transform(texts).toarray()
        
        # Combine features
        combined_features = np.hstack([linguistic_features, tfidf_features])
        
        return combined_features
    
    def get_feature_names(self) -> List[str]:
        """Get feature names for interpretability.
        
        Returns:
            List of feature names
        """
        if self.feature_names_ is None:
            raise ValueError("Feature extractor must be fitted first")
        return self.feature_names_
    
    def get_top_features(self, model, n_features: int = 20) -> List[tuple]:
        """Get top features from a trained model.
        
        Args:
            model: Trained model with feature_importances_ or coef_ attribute
            n_features: Number of top features to return
            
        Returns:
            List of (feature_name, importance) tuples
        """
        if self.feature_names_ is None:
            raise ValueError("Feature extractor must be fitted first")
        
        # Get feature importances
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
        else:
            raise ValueError("Model must have feature_importances_ or coef_ attribute")
        
        # Get top features
        top_indices = np.argsort(importances)[-n_features:][::-1]
        top_features = [(self.feature_names_[i], importances[i]) for i in top_indices]
        
        return top_features
