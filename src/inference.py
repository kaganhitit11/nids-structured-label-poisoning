"""
Inference script for trained NIDS models

Load trained models, run predictions on test sets, compute evaluation metrics
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
import pickle
import json
import logging
from typing import Dict, Any, Tuple

logger = logging.getLogger(__name__)


class NIDSInference:
    """
    Inference engine for NIDS models
    """
    
    def __init__(self, model_path: str):
        """
        Args:
            model_path: Path to trained model checkpoint
        """
        self.model_path = Path(model_path)
        self.model = None
        self.metadata = None
        self.load_model()
    
    def load_model(self):
        """Load trained model"""
        logger.info(f"Loading model from {self.model_path}")
        
        # Load model
        model_file = self.model_path / "model.pkl"
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        
        with open(model_file, 'rb') as f:
            self.model = pickle.load(f)
        
        # Load metadata
        metadata_file = self.model_path / "metadata.json"
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                self.metadata = json.load(f)
        
        logger.info("Model loaded successfully")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Feature matrix
        
        Returns:
            Predicted labels
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities
        
        Args:
            X: Feature matrix
        
        Returns:
            Prediction probabilities
        """
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            raise AttributeError("Model does not support probability predictions")
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray, 
                 class_names: list = None) -> Dict[str, Any]:
        """
        Evaluate model performance
        
        Args:
            X: Feature matrix
            y_true: True labels
            class_names: Optional list of class names
        
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating model on {len(X)} samples...")
        
        # Make predictions
        y_pred = self.predict(X)
        
        # Compute metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        
        # Macro-averaged metrics
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Compile results
        results = {
            'accuracy': float(accuracy),
            'precision_macro': float(precision_macro),
            'recall_macro': float(recall_macro),
            'f1_macro': float(f1_macro),
            'confusion_matrix': cm.tolist(),
            'per_class_metrics': {}
        }
        
        # Per-class results
        unique_classes = np.unique(np.concatenate([y_true, y_pred]))
        for i, class_id in enumerate(unique_classes):
            class_name = class_names[int(class_id)] if class_names else f"Class_{class_id}"
            if i < len(precision):
                results['per_class_metrics'][class_name] = {
                    'precision': float(precision[i]),
                    'recall': float(recall[i]),
                    'f1': float(f1[i]),
                    'support': int(support[i])
                }
        
        # Print summary
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Macro-F1: {f1_macro:.4f}")
        logger.info(f"Macro-Precision: {precision_macro:.4f}")
        logger.info(f"Macro-Recall: {recall_macro:.4f}")
        
        return results
    
    def save_results(self, results: Dict[str, Any], output_path: str):
        """Save evaluation results"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")
        
        # Also save as CSV for easy analysis
        csv_path = output_path.with_suffix('.csv')
        
        # Flatten per-class metrics
        rows = []
        for class_name, metrics in results.get('per_class_metrics', {}).items():
            row = {
                'class': class_name,
                'precision': metrics['precision'],
                'recall': metrics['recall'],
                'f1': metrics['f1'],
                'support': metrics['support']
            }
            rows.append(row)
        
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(csv_path, index=False)
            logger.info(f"Per-class metrics saved to {csv_path}")


def load_test_data(dataset_name: str, 
                   data_dir: str = "data/processed") -> Tuple[np.ndarray, np.ndarray]:
    """
    Load test data for a dataset
    
    Args:
        dataset_name: Name of dataset
        data_dir: Directory containing processed data
    
    Returns:
        X_test, y_test
    """
    data_path = Path(data_dir) / dataset_name
    
    X_path = data_path / "X.npy"
    y_path = data_path / "y.npy"
    
    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"Data files not found in {data_path}")
    
    X = np.load(X_path)
    y = np.load(y_path)
    
    # Split to get test set (using same logic as training)
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_test, y_test


def run_inference(dataset: str, 
                  model: str, 
                  strategy: str = "clean",
                  rate: float = 0.0,
                  model_dir: str = "models/checkpoints",
                  data_dir: str = "data/processed",
                  output_dir: str = "results/metrics") -> Dict[str, Any]:
    """
    Run inference for a specific experiment
    
    Args:
        dataset: Dataset name
        model: Model name
        strategy: Poisoning strategy name
        rate: Poison rate
        model_dir: Directory containing model checkpoints
        data_dir: Directory containing processed data
        output_dir: Directory to save results
    
    Returns:
        Evaluation results dictionary
    """
    from .utils import setup_logging, get_experiment_name
    
    setup_logging()
    
    # Construct paths
    exp_name = get_experiment_name(dataset, model, strategy, rate)
    model_path = Path(model_dir) / exp_name
    output_path = Path(output_dir) / f"{exp_name}_results.json"
    
    logger.info(f"Running inference for experiment: {exp_name}")
    
    # Load model
    inference = NIDSInference(model_path)
    
    # Load test data
    X_test, y_test = load_test_data(dataset, data_dir)
    logger.info(f"Loaded test data: {X_test.shape}")
    
    # Run evaluation
    results = inference.evaluate(X_test, y_test)
    
    # Add experiment info to results
    results['experiment'] = {
        'dataset': dataset,
        'model': model,
        'strategy': strategy,
        'poison_rate': rate,
        'exp_name': exp_name
    }
    
    # Save results
    inference.save_results(results, output_path)
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run inference on trained NIDS models")
    parser.add_argument('--dataset', type=str, required=True,
                       help='Dataset name')
    parser.add_argument('--model', type=str, required=True,
                       help='Model name (lr, rf, mlp, etc.)')
    parser.add_argument('--strategy', type=str, default='clean',
                       help='Poisoning strategy')
    parser.add_argument('--rate', type=float, default=0.0,
                       help='Poison rate (0.0 to 1.0)')
    parser.add_argument('--model_dir', type=str, default='models/checkpoints',
                       help='Directory containing model checkpoints')
    parser.add_argument('--data_dir', type=str, default='data/processed',
                       help='Directory containing processed data')
    parser.add_argument('--output_dir', type=str, default='results/metrics',
                       help='Directory to save results')
    
    args = parser.parse_args()
    
    results = run_inference(
        dataset=args.dataset,
        model=args.model,
        strategy=args.strategy,
        rate=args.rate,
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        output_dir=args.output_dir
    )
    
    print(f"\nInference complete!")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro-F1: {results['f1_macro']:.4f}")
