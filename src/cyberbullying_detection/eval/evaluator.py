"""Main evaluator class for cyberbullying detection."""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import pandas as pd
import logging
from pathlib import Path

from .metrics import MetricsCalculator
from ..models.cyberbullying_detector import CyberbullyingDetector

logger = logging.getLogger(__name__)


class Evaluator:
    """Comprehensive evaluator for cyberbullying detection models."""
    
    def __init__(self, positive_label: int = 1):
        """Initialize the evaluator.
        
        Args:
            positive_label: Label for positive class (cyberbullying)
        """
        self.positive_label = positive_label
        self.metrics_calculator = MetricsCalculator(positive_label)
        self.results = {}
    
    def evaluate_model(self, 
                      model: CyberbullyingDetector,
                      X_test: Union[List[str], pd.DataFrame],
                      y_test: np.ndarray,
                      model_name: str = "model") -> Dict[str, Any]:
        """Evaluate a single model.
        
        Args:
            model: Trained cyberbullying detector
            X_test: Test texts or DataFrame
            y_test: Test labels
            model_name: Name for the model in results
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info(f"Evaluating model: {model_name}")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        
        # Calculate comprehensive metrics
        metrics = self.metrics_calculator.calculate_all_metrics(y_test, y_pred, y_proba)
        
        # Add model information
        metrics['model_name'] = model_name
        metrics['model_type'] = model.model_type
        
        # Store results
        self.results[model_name] = metrics
        
        logger.info(f"Evaluation completed for {model_name}")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  F1 Score: {metrics['f1_score']:.4f}")
        logger.info(f"  ROC AUC: {metrics.get('roc_auc', 0):.4f}")
        
        return metrics
    
    def evaluate_multiple_models(self, 
                               models: Dict[str, CyberbullyingDetector],
                               X_test: Union[List[str], pd.DataFrame],
                               y_test: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """Evaluate multiple models.
        
        Args:
            models: Dictionary of model_name -> model
            X_test: Test texts or DataFrame
            y_test: Test labels
            
        Returns:
            Dictionary with results for all models
        """
        logger.info(f"Evaluating {len(models)} models")
        
        all_results = {}
        
        for model_name, model in models.items():
            try:
                results = self.evaluate_model(model, X_test, y_test, model_name)
                all_results[model_name] = results
            except Exception as e:
                logger.error(f"Error evaluating model {model_name}: {e}")
                all_results[model_name] = {'error': str(e)}
        
        return all_results
    
    def compare_models(self, 
                      results: Optional[Dict[str, Dict[str, Any]]] = None) -> pd.DataFrame:
        """Compare multiple models and create a leaderboard.
        
        Args:
            results: Optional results dictionary (uses stored results if None)
            
        Returns:
            DataFrame with model comparison
        """
        if results is None:
            results = self.results
        
        if not results:
            raise ValueError("No results to compare")
        
        # Extract key metrics for comparison
        comparison_data = []
        
        for model_name, metrics in results.items():
            if 'error' in metrics:
                continue
            
            row = {
                'model_name': model_name,
                'model_type': metrics.get('model_type', 'unknown'),
                'accuracy': metrics.get('accuracy', 0),
                'precision': metrics.get('precision', 0),
                'recall': metrics.get('recall', 0),
                'f1_score': metrics.get('f1_score', 0),
                'roc_auc': metrics.get('roc_auc', 0),
                'pr_auc': metrics.get('pr_auc', 0),
                'specificity': metrics.get('confusion_matrix', {}).get('specificity', 0),
                'sensitivity': metrics.get('confusion_matrix', {}).get('sensitivity', 0),
                'false_positive_rate': metrics.get('confusion_matrix', {}).get('false_positive_rate', 0),
                'alert_rate': metrics.get('alert_volume', {}).get('alert_rate', 0),
            }
            
            comparison_data.append(row)
        
        if not comparison_data:
            raise ValueError("No valid results to compare")
        
        # Create DataFrame and sort by F1 score
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('f1_score', ascending=False).reset_index(drop=True)
        
        # Add rank
        comparison_df['rank'] = range(1, len(comparison_df) + 1)
        
        logger.info("Model comparison completed")
        logger.info(f"Best model: {comparison_df.iloc[0]['model_name']} (F1: {comparison_df.iloc[0]['f1_score']:.4f})")
        
        return comparison_df
    
    def generate_report(self, 
                       results: Optional[Dict[str, Dict[str, Any]]] = None,
                       save_path: Optional[str] = None) -> str:
        """Generate a comprehensive evaluation report.
        
        Args:
            results: Optional results dictionary
            save_path: Optional path to save the report
            
        Returns:
            Report as string
        """
        if results is None:
            results = self.results
        
        if not results:
            raise ValueError("No results to generate report from")
        
        # Create comparison table
        comparison_df = self.compare_models(results)
        
        # Generate report
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("CYBERBULLYING DETECTION - MODEL EVALUATION REPORT")
        report_lines.append("=" * 80)
        report_lines.append("")
        
        # Summary
        report_lines.append("SUMMARY")
        report_lines.append("-" * 40)
        report_lines.append(f"Total models evaluated: {len(results)}")
        report_lines.append(f"Best performing model: {comparison_df.iloc[0]['model_name']}")
        report_lines.append(f"Best F1 score: {comparison_df.iloc[0]['f1_score']:.4f}")
        report_lines.append(f"Best accuracy: {comparison_df.iloc[0]['accuracy']:.4f}")
        report_lines.append("")
        
        # Leaderboard
        report_lines.append("LEADERBOARD")
        report_lines.append("-" * 40)
        report_lines.append(comparison_df.to_string(index=False, float_format='%.4f'))
        report_lines.append("")
        
        # Detailed results for each model
        report_lines.append("DETAILED RESULTS")
        report_lines.append("-" * 40)
        
        for model_name, metrics in results.items():
            if 'error' in metrics:
                report_lines.append(f"\n{model_name}: ERROR - {metrics['error']}")
                continue
            
            report_lines.append(f"\n{model_name.upper()}")
            report_lines.append("-" * 20)
            report_lines.append(f"Model Type: {metrics.get('model_type', 'unknown')}")
            report_lines.append(f"Accuracy: {metrics.get('accuracy', 0):.4f}")
            report_lines.append(f"Precision: {metrics.get('precision', 0):.4f}")
            report_lines.append(f"Recall: {metrics.get('recall', 0):.4f}")
            report_lines.append(f"F1 Score: {metrics.get('f1_score', 0):.4f}")
            report_lines.append(f"ROC AUC: {metrics.get('roc_auc', 0):.4f}")
            report_lines.append(f"PR AUC: {metrics.get('pr_auc', 0):.4f}")
            
            # Confusion matrix
            cm = metrics.get('confusion_matrix', {})
            if cm:
                report_lines.append(f"Confusion Matrix:")
                report_lines.append(f"  True Positives: {cm.get('true_positives', 0)}")
                report_lines.append(f"  True Negatives: {cm.get('true_negatives', 0)}")
                report_lines.append(f"  False Positives: {cm.get('false_positives', 0)}")
                report_lines.append(f"  False Negatives: {cm.get('false_negatives', 0)}")
            
            # Alert volume
            alert_vol = metrics.get('alert_volume', {})
            if alert_vol:
                report_lines.append(f"Alert Volume:")
                report_lines.append(f"  Total Samples: {alert_vol.get('total_samples', 0)}")
                report_lines.append(f"  Predicted Positives: {alert_vol.get('predicted_positives', 0)}")
                report_lines.append(f"  Actual Positives: {alert_vol.get('actual_positives', 0)}")
                report_lines.append(f"  Alert Rate: {alert_vol.get('alert_rate', 0):.4f}")
                report_lines.append(f"  Prevalence: {alert_vol.get('prevalence', 0):.4f}")
        
        report_lines.append("")
        report_lines.append("=" * 80)
        report_lines.append("END OF REPORT")
        report_lines.append("=" * 80)
        
        report = "\n".join(report_lines)
        
        # Save report if path provided
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w') as f:
                f.write(report)
            logger.info(f"Report saved to {save_path}")
        
        return report
    
    def save_results(self, filepath: str, results: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        """Save evaluation results to file.
        
        Args:
            filepath: Path to save results
            results: Optional results dictionary
        """
        if results is None:
            results = self.results
        
        import json
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for model_name, metrics in results.items():
            serializable_metrics = {}
            for key, value in metrics.items():
                if isinstance(value, np.ndarray):
                    serializable_metrics[key] = value.tolist()
                elif isinstance(value, np.integer):
                    serializable_metrics[key] = int(value)
                elif isinstance(value, np.floating):
                    serializable_metrics[key] = float(value)
                else:
                    serializable_metrics[key] = value
            serializable_results[model_name] = serializable_metrics
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Results saved to {filepath}")
    
    def load_results(self, filepath: str) -> Dict[str, Dict[str, Any]]:
        """Load evaluation results from file.
        
        Args:
            filepath: Path to load results from
            
        Returns:
            Loaded results dictionary
        """
        import json
        
        with open(filepath, 'r') as f:
            results = json.load(f)
        
        self.results = results
        logger.info(f"Results loaded from {filepath}")
        
        return results
