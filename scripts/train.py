#!/usr/bin/env python3
"""Training script for cyberbullying detection models."""

import argparse
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from cyberbullying_detection import CyberbullyingDetector, DataProcessor, SyntheticDataGenerator
from cyberbullying_detection.eval import Evaluator
from cyberbullying_detection.utils import setup_logging, set_seed

def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train cyberbullying detection models")
    parser.add_argument("--model-type", type=str, default="ensemble", 
                       choices=["baseline", "transformer", "ensemble"],
                       help="Type of model to train")
    parser.add_argument("--samples", type=int, default=1000,
                       help="Number of training samples")
    parser.add_argument("--bullying-ratio", type=float, default=0.3,
                       help="Ratio of bullying samples")
    parser.add_argument("--test-size", type=float, default=0.2,
                       help="Test set size")
    parser.add_argument("--output-dir", type=str, default="models",
                       help="Output directory for trained models")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(level=args.log_level)
    logger = logging.getLogger(__name__)
    
    # Set seed
    set_seed(args.seed)
    
    logger.info("Starting cyberbullying detection model training")
    logger.info(f"Model type: {args.model_type}")
    logger.info(f"Training samples: {args.samples}")
    logger.info(f"Bullying ratio: {args.bullying_ratio}")
    
    try:
        # Generate synthetic data
        logger.info("Generating synthetic dataset...")
        generator = SyntheticDataGenerator(seed=args.seed)
        df = generator.generate_dataset(
            n_samples=args.samples,
            bullying_ratio=args.bullying_ratio,
            include_metadata=True
        )
        
        # Split data
        logger.info("Splitting data...")
        processor = DataProcessor()
        train_df, val_df, test_df = processor.split_data(df, test_size=args.test_size)
        
        logger.info(f"Data split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        
        # Train model
        logger.info(f"Training {args.model_type} model...")
        model = CyberbullyingDetector(model_type=args.model_type)
        model.fit(train_df)
        
        # Evaluate model
        logger.info("Evaluating model...")
        evaluator = Evaluator()
        results = evaluator.evaluate_model(model, test_df, test_df['label'].values, args.model_type)
        
        # Print results
        logger.info("Training completed!")
        logger.info(f"Accuracy: {results['accuracy']:.4f}")
        logger.info(f"Precision: {results['precision']:.4f}")
        logger.info(f"Recall: {results['recall']:.4f}")
        logger.info(f"F1 Score: {results['f1_score']:.4f}")
        logger.info(f"ROC AUC: {results.get('roc_auc', 0):.4f}")
        
        # Save model
        output_dir = Path(args.output_dir)
        output_dir.mkdir(exist_ok=True)
        
        model_path = output_dir / f"{args.model_type}_model.joblib"
        model.save(str(model_path))
        logger.info(f"Model saved to {model_path}")
        
        # Save results
        results_path = output_dir / f"{args.model_type}_results.json"
        evaluator.save_results(str(results_path))
        logger.info(f"Results saved to {results_path}")
        
        # Generate report
        report_path = output_dir / f"{args.model_type}_report.txt"
        report = evaluator.generate_report(save_path=str(report_path))
        logger.info(f"Report saved to {report_path}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
