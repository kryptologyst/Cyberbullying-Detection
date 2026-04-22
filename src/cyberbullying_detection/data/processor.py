"""Data processing utilities for cyberbullying detection."""

import re
import string
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import logging

from ..utils.safety import sanitize_text, validate_input

logger = logging.getLogger(__name__)


class DataProcessor:
    """Data processing pipeline for cyberbullying detection."""
    
    def __init__(self, 
                 min_length: int = 3,
                 max_length: int = 500,
                 remove_urls: bool = True,
                 remove_mentions: bool = True,
                 remove_hashtags: bool = False,
                 lowercase: bool = True):
        """Initialize the data processor.
        
        Args:
            min_length: Minimum message length to keep
            max_length: Maximum message length to keep
            remove_urls: Whether to remove URLs
            remove_mentions: Whether to remove @mentions
            remove_hashtags: Whether to remove #hashtags
            lowercase: Whether to convert to lowercase
        """
        self.min_length = min_length
        self.max_length = max_length
        self.remove_urls = remove_urls
        self.remove_mentions = remove_mentions
        self.remove_hashtags = remove_hashtags
        self.lowercase = lowercase
        
        # Compile regex patterns
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.mention_pattern = re.compile(r'@\w+')
        self.hashtag_pattern = re.compile(r'#\w+')
        self.extra_whitespace = re.compile(r'\s+')
        
    def clean_text(self, text: str) -> str:
        """Clean and preprocess text.
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        if not validate_input(text):
            return ""
        
        # Sanitize text
        text = sanitize_text(text, max_length=self.max_length * 2)
        
        # Remove URLs
        if self.remove_urls:
            text = self.url_pattern.sub('[URL]', text)
        
        # Remove mentions
        if self.remove_mentions:
            text = self.mention_pattern.sub('[MENTION]', text)
        
        # Remove hashtags
        if self.remove_hashtags:
            text = self.hashtag_pattern.sub('[HASHTAG]', text)
        
        # Convert to lowercase
        if self.lowercase:
            text = text.lower()
        
        # Remove extra whitespace
        text = self.extra_whitespace.sub(' ', text).strip()
        
        return text
    
    def process_dataframe(self, df: pd.DataFrame, 
                         text_column: str = 'message',
                         label_column: str = 'label') -> pd.DataFrame:
        """Process a DataFrame of messages.
        
        Args:
            df: Input DataFrame
            text_column: Name of the text column
            label_column: Name of the label column
            
        Returns:
            Processed DataFrame
        """
        logger.info(f"Processing {len(df)} messages")
        
        # Create a copy to avoid modifying original
        processed_df = df.copy()
        
        # Clean text
        processed_df['cleaned_text'] = processed_df[text_column].apply(self.clean_text)
        
        # Filter by length
        initial_count = len(processed_df)
        processed_df = processed_df[
            (processed_df['cleaned_text'].str.len() >= self.min_length) &
            (processed_df['cleaned_text'].str.len() <= self.max_length)
        ]
        
        filtered_count = initial_count - len(processed_df)
        if filtered_count > 0:
            logger.info(f"Filtered out {filtered_count} messages due to length constraints")
        
        # Add text statistics
        processed_df['text_length'] = processed_df['cleaned_text'].str.len()
        processed_df['word_count'] = processed_df['cleaned_text'].str.split().str.len()
        
        logger.info(f"Processed {len(processed_df)} messages successfully")
        
        return processed_df
    
    def split_data(self, 
                   df: pd.DataFrame,
                   test_size: float = 0.2,
                   val_size: float = 0.1,
                   stratify_column: str = 'label',
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train, validation, and test sets.
        
        Args:
            df: Input DataFrame
            test_size: Proportion for test set
            val_size: Proportion for validation set (from remaining data)
            stratify_column: Column to stratify on
            random_state: Random seed
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        # First split: separate test set
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df[stratify_column] if stratify_column in df.columns else None,
            random_state=random_state
        )
        
        # Second split: separate validation set from train
        val_size_adjusted = val_size / (1 - test_size)  # Adjust for remaining data
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_size_adjusted,
            stratify=train_val_df[stratify_column] if stratify_column in train_val_df.columns else None,
            random_state=random_state
        )
        
        logger.info(f"Data split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        
        return train_df, val_df, test_df
    
    def get_class_distribution(self, df: pd.DataFrame, label_column: str = 'label') -> Dict[str, int]:
        """Get class distribution in the dataset.
        
        Args:
            df: Input DataFrame
            label_column: Name of the label column
            
        Returns:
            Dictionary with class counts
        """
        if label_column not in df.columns:
            raise ValueError(f"Label column '{label_column}' not found in DataFrame")
        
        distribution = df[label_column].value_counts().to_dict()
        total = len(df)
        
        logger.info("Class distribution:")
        for label, count in distribution.items():
            percentage = (count / total) * 100
            logger.info(f"  Class {label}: {count} ({percentage:.1f}%)")
        
        return distribution
    
    def create_balanced_sample(self, 
                              df: pd.DataFrame,
                              n_samples_per_class: int,
                              label_column: str = 'label',
                              random_state: int = 42) -> pd.DataFrame:
        """Create a balanced sample from the dataset.
        
        Args:
            df: Input DataFrame
            n_samples_per_class: Number of samples per class
            label_column: Name of the label column
            random_state: Random seed
            
        Returns:
            Balanced DataFrame
        """
        balanced_samples = []
        
        for label in df[label_column].unique():
            class_data = df[df[label_column] == label]
            if len(class_data) >= n_samples_per_class:
                sample = class_data.sample(n=n_samples_per_class, random_state=random_state)
            else:
                # If not enough samples, take all available
                sample = class_data
                logger.warning(f"Class {label} has only {len(class_data)} samples, taking all")
            
            balanced_samples.append(sample)
        
        balanced_df = pd.concat(balanced_samples, ignore_index=True)
        balanced_df = balanced_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        
        logger.info(f"Created balanced sample: {len(balanced_df)} samples")
        self.get_class_distribution(balanced_df, label_column)
        
        return balanced_df
