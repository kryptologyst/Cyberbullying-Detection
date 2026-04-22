#!/usr/bin/env python3
"""
Project 909. Cyberbullying Detection - Modernized Version

This is a modernized, research-grade implementation of cyberbullying detection
using advanced machine learning techniques and comprehensive evaluation metrics.

DISCLAIMER: This is a research/educational tool for defensive purposes only.
It is not intended for production security operations and may contain inaccuracies.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from cyberbullying_detection import CyberbullyingDetector, DataProcessor, SyntheticDataGenerator
from cyberbullying_detection.eval import Evaluator
from cyberbullying_detection.utils import setup_logging, set_seed

def main():
    """Main demonstration function."""
    # Setup logging and seeding
    setup_logging(level="INFO")
    set_seed(42)
    
    print("🛡️  Cyberbullying Detection - Modernized Demo")
    print("=" * 50)
    print("⚠️  DISCLAIMER: Research/educational tool only")
    print("=" * 50)
    
    # Generate synthetic dataset
    print("\n📊 Generating synthetic dataset...")
    generator = SyntheticDataGenerator(seed=42)
    df = generator.generate_dataset(n_samples=1000, bullying_ratio=0.3)
    
    print(f"Generated {len(df)} samples:")
    print(f"  - Normal messages: {(df['label'] == 0).sum()}")
    print(f"  - Cyberbullying messages: {(df['label'] == 1).sum()}")
    
    # Process data
    print("\n🔧 Processing data...")
    processor = DataProcessor()
    processed_df = processor.process_dataframe(df)
    train_df, val_df, test_df = processor.split_data(processed_df, test_size=0.2)
    
    print(f"Data split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    
    # Train multiple models
    print("\n🤖 Training models...")
    models = {
        "Logistic Regression": CyberbullyingDetector("baseline"),
        "Random Forest": CyberbullyingDetector("baseline"),
        "Transformer": CyberbullyingDetector("transformer"),
        "Ensemble": CyberbullyingDetector("ensemble")
    }
    
    # Train all models
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(train_df)
    
    # Evaluate models
    print("\n📈 Evaluating models...")
    evaluator = Evaluator()
    results = evaluator.evaluate_multiple_models(models, test_df, test_df['label'].values)
    
    # Create leaderboard
    leaderboard = evaluator.compare_models(results)
    
    print("\n🏆 Model Performance Leaderboard:")
    print(leaderboard[['model_name', 'accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']].to_string(index=False, float_format='%.3f'))
    
    # Test on example messages
    print("\n🔍 Testing on example messages...")
    best_model = models[leaderboard.iloc[0]['model_name']]
    
    test_messages = [
        "You're so ugly and useless.",
        "Let's team up and win this game!",
        "Nobody likes you. Just quit already.",
        "Great job today, keep it up!",
        "You're the worst player I've ever seen.",
        "That was an awesome play!",
        "Why are you even in this group? You're trash.",
        "Thanks for the help earlier!"
    ]
    
    print("\nPredictions using best model:")
    for msg in test_messages:
        prediction = best_model.predict(msg)
        probability = best_model.predict_proba(msg)
        risk_level = "High" if probability > 0.8 else "Medium" if probability > 0.5 else "Low"
        
        status = "🚨 Cyberbullying" if prediction == 1 else "✅ Normal"
        print(f"  '{msg[:50]}{'...' if len(msg) > 50 else ''}'")
        print(f"    → {status} (Confidence: {probability:.2%}, Risk: {risk_level})")
        print()
    
    # Generate comprehensive report
    print("\n📋 Generating evaluation report...")
    report = evaluator.generate_report(results)
    
    # Save report
    report_path = "cyberbullying_detection_report.txt"
    with open(report_path, 'w') as f:
        f.write(report)
    
    print(f"📄 Comprehensive report saved to: {report_path}")
    
    # Feature importance (if available)
    try:
        feature_importance = best_model.get_feature_importance(top_n=10)
        if feature_importance:
            print("\n🔍 Top 10 Most Important Features:")
            for i, (feature, importance) in enumerate(feature_importance, 1):
                print(f"  {i:2d}. {feature}: {importance:.4f}")
    except Exception as e:
        print(f"\n⚠️  Could not extract feature importance: {e}")
    
    print("\n✅ Demo completed successfully!")
    print("\n💡 Next steps:")
    print("  - Run 'streamlit run demo/app.py' for interactive demo")
    print("  - Check the generated report for detailed analysis")
    print("  - Explore the codebase for customization options")

if __name__ == "__main__":
    main()

