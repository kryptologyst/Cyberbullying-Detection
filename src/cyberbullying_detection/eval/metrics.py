"""Comprehensive metrics calculation for cyberbullying detection."""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, precision_recall_curve,
    roc_curve, confusion_matrix, classification_report
)
import logging

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculate comprehensive metrics for cyberbullying detection."""
    
    def __init__(self, positive_label: int = 1):
        """Initialize the metrics calculator.
        
        Args:
            positive_label: Label for positive class (cyberbullying)
        """
        self.positive_label = positive_label
    
    def calculate_all_metrics(self, 
                            y_true: np.ndarray, 
                            y_pred: np.ndarray,
                            y_proba: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Calculate all available metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities for positive class
            
        Returns:
            Dictionary with all calculated metrics
        """
        metrics = {}
        
        # Basic classification metrics
        metrics.update(self._calculate_classification_metrics(y_true, y_pred))
        
        # Confusion matrix
        metrics['confusion_matrix'] = self._calculate_confusion_matrix(y_true, y_pred)
        
        # Probability-based metrics
        if y_proba is not None:
            metrics.update(self._calculate_probability_metrics(y_true, y_proba))
        
        # Business-relevant metrics
        metrics.update(self._calculate_business_metrics(y_true, y_pred, y_proba))
        
        # Detailed classification report
        metrics['classification_report'] = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )
        
        return metrics
    
    def _calculate_classification_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate basic classification metrics."""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_binary': precision_score(y_true, y_pred, pos_label=self.positive_label, zero_division=0),
            'recall_binary': recall_score(y_true, y_pred, pos_label=self.positive_label, zero_division=0),
            'f1_binary': f1_score(y_true, y_pred, pos_label=self.positive_label, zero_division=0),
        }
    
    def _calculate_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        """Calculate confusion matrix and derived metrics."""
        cm = confusion_matrix(y_true, y_pred)
        
        # Calculate metrics from confusion matrix
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        return {
            'matrix': cm.tolist(),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0.0,
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0.0,
            'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0.0,
            'false_negative_rate': fn / (fn + tp) if (fn + tp) > 0 else 0.0,
        }
    
    def _calculate_probability_metrics(self, y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
        """Calculate probability-based metrics."""
        metrics = {}
        
        try:
            # ROC AUC
            metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
            
            # Precision-Recall AUC
            metrics['pr_auc'] = average_precision_score(y_true, y_proba)
            
            # ROC curve
            fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba)
            metrics['roc_curve'] = {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'thresholds': roc_thresholds.tolist()
            }
            
            # Precision-Recall curve
            precision, recall, pr_thresholds = precision_recall_curve(y_true, y_proba)
            metrics['pr_curve'] = {
                'precision': precision.tolist(),
                'recall': recall.tolist(),
                'thresholds': pr_thresholds.tolist()
            }
            
            # Find optimal threshold (Youden's J statistic)
            j_scores = tpr - fpr
            optimal_idx = np.argmax(j_scores)
            metrics['optimal_threshold'] = float(roc_thresholds[optimal_idx])
            metrics['optimal_tpr'] = float(tpr[optimal_idx])
            metrics['optimal_fpr'] = float(fpr[optimal_idx])
            
        except Exception as e:
            logger.warning(f"Could not calculate probability metrics: {e}")
            metrics['roc_auc'] = 0.0
            metrics['pr_auc'] = 0.0
        
        return metrics
    
    def _calculate_business_metrics(self, 
                                  y_true: np.ndarray, 
                                  y_pred: np.ndarray,
                                  y_proba: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Calculate business-relevant metrics for cyberbullying detection."""
        metrics = {}
        
        # Alert volume metrics
        total_samples = len(y_true)
        positive_predictions = np.sum(y_pred == self.positive_label)
        actual_positives = np.sum(y_true == self.positive_label)
        
        metrics['alert_volume'] = {
            'total_samples': int(total_samples),
            'predicted_positives': int(positive_predictions),
            'actual_positives': int(actual_positives),
            'alert_rate': float(positive_predictions / total_samples) if total_samples > 0 else 0.0,
            'prevalence': float(actual_positives / total_samples) if total_samples > 0 else 0.0,
        }
        
        # Precision at different recall levels
        if y_proba is not None:
            precision_at_recall = self._calculate_precision_at_recall(y_true, y_proba)
            metrics['precision_at_recall'] = precision_at_recall
        
        # False positive rate at different thresholds
        if y_proba is not None:
            fpr_at_thresholds = self._calculate_fpr_at_thresholds(y_true, y_proba)
            metrics['fpr_at_thresholds'] = fpr_at_thresholds
        
        return metrics
    
    def _calculate_precision_at_recall(self, y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
        """Calculate precision at different recall levels."""
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
        
        # Find precision at specific recall levels
        target_recalls = [0.5, 0.7, 0.8, 0.9, 0.95]
        precision_at_recall = {}
        
        for target_recall in target_recalls:
            # Find the highest precision where recall >= target_recall
            valid_indices = recall >= target_recall
            if np.any(valid_indices):
                max_precision = np.max(precision[valid_indices])
                precision_at_recall[f'recall_{target_recall}'] = float(max_precision)
            else:
                precision_at_recall[f'recall_{target_recall}'] = 0.0
        
        return precision_at_recall
    
    def _calculate_fpr_at_thresholds(self, y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
        """Calculate false positive rate at different thresholds."""
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        
        # Find FPR at specific thresholds
        target_thresholds = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
        fpr_at_thresholds = {}
        
        for target_threshold in target_thresholds:
            # Find the FPR at the closest threshold
            closest_idx = np.argmin(np.abs(thresholds - target_threshold))
            fpr_at_thresholds[f'threshold_{target_threshold}'] = float(fpr[closest_idx])
        
        return fpr_at_thresholds
    
    def calculate_precision_at_k(self, 
                                y_true: np.ndarray, 
                                y_proba: np.ndarray, 
                                k_values: List[int] = None) -> Dict[str, float]:
        """Calculate precision at K for ranking evaluation.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            k_values: List of K values to evaluate
            
        Returns:
            Dictionary with precision@K for each K value
        """
        if k_values is None:
            k_values = [10, 50, 100, 500]
        
        # Sort by probability (descending)
        sorted_indices = np.argsort(y_proba)[::-1]
        sorted_labels = y_true[sorted_indices]
        
        precision_at_k = {}
        
        for k in k_values:
            if k > len(sorted_labels):
                k = len(sorted_labels)
            
            top_k_labels = sorted_labels[:k]
            precision = np.sum(top_k_labels == self.positive_label) / k
            precision_at_k[f'precision_at_{k}'] = float(precision)
        
        return precision_at_k
    
    def calculate_calibration_metrics(self, y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
        """Calculate calibration metrics for probability predictions."""
        from sklearn.calibration import calibration_curve
        
        try:
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_true, y_proba, n_bins=10
            )
            
            # Calculate Expected Calibration Error (ECE)
            bin_boundaries = np.linspace(0, 1, 11)
            bin_lowers = bin_boundaries[:-1]
            bin_uppers = bin_boundaries[1:]
            
            ece = 0
            for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
                in_bin = (y_proba > bin_lower) & (y_proba <= bin_upper)
                prop_in_bin = in_bin.mean()
                
                if prop_in_bin > 0:
                    accuracy_in_bin = y_true[in_bin].mean()
                    avg_confidence_in_bin = y_proba[in_bin].mean()
                    ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
            return {
                'expected_calibration_error': float(ece),
                'calibration_curve': {
                    'fraction_of_positives': fraction_of_positives.tolist(),
                    'mean_predicted_value': mean_predicted_value.tolist()
                }
            }
            
        except Exception as e:
            logger.warning(f"Could not calculate calibration metrics: {e}")
            return {'expected_calibration_error': 0.0}
