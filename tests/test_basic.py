"""Basic tests for cyberbullying detection."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from cyberbullying_detection import CyberbullyingDetector, DataProcessor, SyntheticDataGenerator
from cyberbullying_detection.eval import Evaluator
from cyberbullying_detection.utils import set_seed


class TestBasicFunctionality:
    """Test basic functionality of the cyberbullying detection system."""
    
    def setup_method(self):
        """Set up test fixtures."""
        set_seed(42)
        self.generator = SyntheticDataGenerator(seed=42)
        self.processor = DataProcessor()
        self.evaluator = Evaluator()
    
    def test_synthetic_data_generation(self):
        """Test synthetic data generation."""
        df = self.generator.generate_dataset(n_samples=100, bullying_ratio=0.3)
        
        assert len(df) == 100
        assert 'message' in df.columns
        assert 'label' in df.columns
        assert df['label'].isin([0, 1]).all()
        assert df['message'].dtype == 'object'
        
        # Check class distribution
        bullying_count = (df['label'] == 1).sum()
        assert bullying_count > 0
        assert bullying_count < 100
    
    def test_data_processing(self):
        """Test data processing pipeline."""
        df = self.generator.generate_dataset(n_samples=50, bullying_ratio=0.4)
        processed_df = self.processor.process_dataframe(df)
        
        assert 'cleaned_text' in processed_df.columns
        assert 'text_length' in processed_df.columns
        assert 'word_count' in processed_df.columns
        assert len(processed_df) <= len(df)  # Some texts might be filtered out
        
        # Check that all texts are strings
        assert processed_df['cleaned_text'].dtype == 'object'
        assert all(isinstance(text, str) for text in processed_df['cleaned_text'])
    
    def test_baseline_detector(self):
        """Test baseline detector."""
        # Generate small dataset
        df = self.generator.generate_dataset(n_samples=200, bullying_ratio=0.3)
        train_df, val_df, test_df = self.processor.split_data(df, test_size=0.3)
        
        # Train model
        detector = CyberbullyingDetector(model_type="baseline")
        detector.fit(train_df)
        
        # Make predictions
        predictions = detector.predict(test_df)
        probabilities = detector.predict_proba(test_df)
        
        assert len(predictions) == len(test_df)
        assert len(probabilities) == len(test_df)
        assert all(pred in [0, 1] for pred in predictions)
        assert all(0 <= prob <= 1 for prob in probabilities)
        
        # Evaluate
        results = detector.evaluate(test_df)
        assert 'accuracy' in results
        assert 'precision' in results
        assert 'recall' in results
        assert 'f1_score' in results
        assert 0 <= results['accuracy'] <= 1
    
    def test_transformer_detector(self):
        """Test transformer detector."""
        # Generate small dataset
        df = self.generator.generate_dataset(n_samples=100, bullying_ratio=0.3)
        train_df, val_df, test_df = self.processor.split_data(df, test_size=0.3)
        
        # Train model
        detector = CyberbullyingDetector(model_type="transformer")
        detector.fit(train_df)
        
        # Make predictions
        predictions = detector.predict(test_df)
        probabilities = detector.predict_proba(test_df)
        
        assert len(predictions) == len(test_df)
        assert len(probabilities) == len(test_df)
        assert all(pred in [0, 1] for pred in predictions)
        assert all(0 <= prob <= 1 for prob in probabilities)
    
    def test_ensemble_detector(self):
        """Test ensemble detector."""
        # Generate small dataset
        df = self.generator.generate_dataset(n_samples=150, bullying_ratio=0.3)
        train_df, val_df, test_df = self.processor.split_data(df, test_size=0.3)
        
        # Train model
        detector = CyberbullyingDetector(model_type="ensemble")
        detector.fit(train_df)
        
        # Make predictions
        predictions = detector.predict(test_df)
        probabilities = detector.predict_proba(test_df)
        
        assert len(predictions) == len(test_df)
        assert len(probabilities) == len(test_df)
        assert all(pred in [0, 1] for pred in predictions)
        assert all(0 <= prob <= 1 for prob in probabilities)
    
    def test_evaluation(self):
        """Test evaluation system."""
        # Generate dataset
        df = self.generator.generate_dataset(n_samples=200, bullying_ratio=0.3)
        train_df, val_df, test_df = self.processor.split_data(df, test_size=0.3)
        
        # Train and evaluate model
        detector = CyberbullyingDetector(model_type="baseline")
        detector.fit(train_df)
        
        results = self.evaluator.evaluate_model(detector, test_df, test_df['label'].values, "test_model")
        
        assert 'accuracy' in results
        assert 'precision' in results
        assert 'recall' in results
        assert 'f1_score' in results
        assert 'confusion_matrix' in results
        assert 'model_name' in results
        
        # Test model comparison
        comparison_df = self.evaluator.compare_models()
        assert len(comparison_df) > 0
        assert 'model_name' in comparison_df.columns
        assert 'accuracy' in comparison_df.columns
        assert 'f1_score' in comparison_df.columns
    
    def test_single_text_prediction(self):
        """Test single text prediction."""
        # Generate dataset and train model
        df = self.generator.generate_dataset(n_samples=100, bullying_ratio=0.3)
        detector = CyberbullyingDetector(model_type="baseline")
        detector.fit(df)
        
        # Test single text
        test_text = "You're so ugly and useless."
        prediction = detector.predict(test_text)
        probability = detector.predict_proba(test_text)
        
        assert isinstance(prediction, int)
        assert prediction in [0, 1]
        assert isinstance(probability, float)
        assert 0 <= probability <= 1
    
    def test_model_saving_loading(self):
        """Test model saving and loading."""
        # Generate dataset and train model
        df = self.generator.generate_dataset(n_samples=100, bullying_ratio=0.3)
        detector = CyberbullyingDetector(model_type="baseline")
        detector.fit(df)
        
        # Save model
        model_path = "test_model.joblib"
        detector.save(model_path)
        
        # Load model
        new_detector = CyberbullyingDetector(model_type="baseline")
        new_detector.load(model_path)
        
        # Test that loaded model works
        test_text = "You're so ugly and useless."
        pred1 = detector.predict(test_text)
        pred2 = new_detector.predict(test_text)
        
        assert pred1 == pred2
        
        # Clean up
        Path(model_path).unlink(missing_ok=True)


if __name__ == "__main__":
    pytest.main([__file__])
