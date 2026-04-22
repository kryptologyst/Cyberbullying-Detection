#!/usr/bin/env python3
"""Quick test of the cyberbullying detection system."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all imports work."""
    try:
        from cyberbullying_detection import CyberbullyingDetector, DataProcessor, SyntheticDataGenerator
        from cyberbullying_detection.eval import Evaluator
        from cyberbullying_detection.utils import setup_logging, set_seed
        print("✅ All imports successful")
        return True
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def test_basic_functionality():
    """Test basic functionality."""
    try:
        from cyberbullying_detection import CyberbullyingDetector, SyntheticDataGenerator
        from cyberbullying_detection.utils import set_seed
        
        # Set seed
        set_seed(42)
        
        # Generate small dataset
        generator = SyntheticDataGenerator(seed=42)
        df = generator.generate_dataset(n_samples=50, bullying_ratio=0.3)
        print(f"✅ Generated {len(df)} samples")
        
        # Train simple model
        detector = CyberbullyingDetector(model_type="baseline")
        detector.fit(df)
        print("✅ Model training successful")
        
        # Test prediction
        test_text = "You're so ugly and useless."
        prediction = detector.predict(test_text)
        probability = detector.predict_proba(test_text)
        print(f"✅ Prediction: {prediction}, Probability: {probability:.3f}")
        
        return True
    except Exception as e:
        print(f"❌ Functionality error: {e}")
        return False

def main():
    """Run quick tests."""
    print("🧪 Quick Test of Cyberbullying Detection System")
    print("=" * 50)
    
    # Test imports
    if not test_imports():
        return
    
    # Test basic functionality
    if not test_basic_functionality():
        return
    
    print("\n✅ All tests passed!")
    print("\n💡 The system is ready to use.")
    print("   - Run 'python3 0909.py' for full demo")
    print("   - Run 'streamlit run demo/app.py' for interactive demo")

if __name__ == "__main__":
    main()
