"""
Influence-aware / loss-aware poisoning strategy

Train a baseline model, flip labels for highest loss or lowest-confidence points
"""

import numpy as np
from .base import BasePoisoningStrategy
import logging

logger = logging.getLogger(__name__)


class InfluenceAwarePoisoning(BasePoisoningStrategy):
    """
    Influence-/loss-aware poisoning [10]
    
    Train a baseline model, then flip labels for samples with:
    - Highest loss (hard samples)
    - Lowest confidence (uncertain predictions)
    
    This is optimally guided by influence estimates to maximize
    impact on model performance.
    """
    
    def __init__(self, poison_rate: float = 0.1,
                 baseline_model_type: str = 'rf',
                 loss_percentile: float = 90,
                 flip_to_class: int = 0,
                 random_state: int = 42):
        """
        Args:
            poison_rate: Fraction of training labels to flip
            baseline_model_type: Type of baseline model ('rf', 'lr', 'mlp')
            loss_percentile: Percentile for loss threshold (e.g., 90 = top 10%)
            flip_to_class: Class to flip to (default: 0 for benign)
            random_state: Random seed
        """
        super().__init__(poison_rate, random_state)
        self.baseline_model_type = baseline_model_type
        self.loss_percentile = loss_percentile
        self.flip_to_class = flip_to_class
        self.baseline_model = None
    
    def train_baseline_model(self, X: np.ndarray, y: np.ndarray):
        """Train a baseline model"""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        
        logger.info(f"Training baseline {self.baseline_model_type} model...")
        
        # Split for validation to get unbiased loss estimates
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        if self.baseline_model_type == 'rf':
            self.baseline_model = RandomForestClassifier(
                n_estimators=50, random_state=self.random_state, n_jobs=-1
            )
        elif self.baseline_model_type == 'lr':
            self.baseline_model = LogisticRegression(
                max_iter=1000, random_state=self.random_state, n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown baseline model type: {self.baseline_model_type}")
        
        self.baseline_model.fit(X_train, y_train)
        
        score = self.baseline_model.score(X_val, y_val)
        logger.info(f"Baseline model validation accuracy: {score:.4f}")
        
        # Retrain on full dataset
        self.baseline_model.fit(X, y)
    
    def compute_losses(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Compute loss for each sample
        
        Uses cross-entropy loss: -log(p(y_true))
        """
        # Get probability predictions
        probs = self.baseline_model.predict_proba(X)
        
        # Compute cross-entropy loss for each sample
        # loss = -log(p(y_true))
        n_samples = len(y)
        losses = np.zeros(n_samples)
        
        for i in range(n_samples):
            true_class = int(y[i])
            if true_class < probs.shape[1]:
                prob_true_class = probs[i, true_class]
                # Add small epsilon to avoid log(0)
                losses[i] = -np.log(prob_true_class + 1e-10)
            else:
                # Handle case where true class is not predicted by model
                losses[i] = np.inf
        
        return losses
    
    def select_samples_to_poison(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Select samples with highest loss to poison
        """
        # Train baseline model
        self.train_baseline_model(X, y)
        
        # Compute losses
        losses = self.compute_losses(X, y)
        
        # Select top loss_percentile samples
        loss_threshold = np.percentile(losses[np.isfinite(losses)], self.loss_percentile)
        high_loss_indices = np.where(losses >= loss_threshold)[0]
        
        logger.info(f"Found {len(high_loss_indices)} samples with loss >= {loss_threshold:.4f}")
        
        # Sample poison_rate fraction from high-loss samples
        num_to_poison = int(len(y) * self.poison_rate)
        
        if len(high_loss_indices) < num_to_poison:
            logger.warning(f"Not enough high-loss samples, poisoning all {len(high_loss_indices)}")
            poisoned_indices = high_loss_indices
        else:
            # Sample from high-loss indices, weighted by loss
            loss_weights = losses[high_loss_indices]
            loss_weights = loss_weights / loss_weights.sum()
            
            poisoned_indices = np.random.choice(
                high_loss_indices,
                size=num_to_poison,
                replace=False,
                p=loss_weights
            )
        
        return poisoned_indices
    
    def flip_labels(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """Flip labels to flip_to_class"""
        y_poisoned = y.copy()
        y_poisoned[indices] = self.flip_to_class
        
        logger.info(f"Flipped {len(indices)} high-loss labels to class {self.flip_to_class}")
        
        return y_poisoned
