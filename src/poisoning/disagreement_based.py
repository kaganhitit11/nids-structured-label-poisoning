"""
Disagreement-based poisoning strategy

Train two heterogeneous models, flip labels where predictions disagree most
"""

import numpy as np
from .base import BasePoisoningStrategy
import logging

logger = logging.getLogger(__name__)


class DisagreementBasedPoisoning(BasePoisoningStrategy):
    """
    Disagreement-based poisoning [11]
    
    Train two heterogeneous models (e.g., RF and MLP), flip labels where
    predictions disagree the most. This targets the decision boundary.
    """
    
    def __init__(self, poison_rate: float = 0.1,
                 model1_type: str = 'rf',
                 model2_type: str = 'mlp',
                 flip_to_class: int = 0,
                 random_state: int = 42):
        super().__init__(poison_rate, random_state)
        self.model1_type = model1_type
        self.model2_type = model2_type
        self.flip_to_class = flip_to_class
        self.model1 = None
        self.model2 = None
    
    def select_samples_to_poison(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Select samples where models disagree"""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        
        logger.info(f"Training models {self.model1_type} and {self.model2_type}...")
        
        # Train first model
        if self.model1_type == 'rf':
            self.model1 = RandomForestClassifier(n_estimators=50, random_state=self.random_state)
        else:
            self.model1 = LogisticRegression(max_iter=1000, random_state=self.random_state)
        
        # Train second model
        if self.model2_type == 'mlp':
            self.model2 = MLPClassifier(hidden_layer_sizes=(100, 50), random_state=self.random_state)
        else:
            self.model2 = LogisticRegression(max_iter=1000, random_state=self.random_state)
        
        self.model1.fit(X, y)
        self.model2.fit(X, y)
        
        # Get predictions
        pred1 = self.model1.predict(X)
        pred2 = self.model2.predict(X)
        
        # Find disagreement
        disagreement_mask = pred1 != pred2
        disagreement_indices = np.where(disagreement_mask)[0]
        
        logger.info(f"Found {len(disagreement_indices)} disagreeing samples "
                   f"({len(disagreement_indices)/len(y)*100:.2f}%)")
        
        # Sample from disagreeing samples
        num_to_poison = int(len(y) * self.poison_rate)
        
        if len(disagreement_indices) < num_to_poison:
            poisoned_indices = disagreement_indices
        else:
            poisoned_indices = np.random.choice(
                disagreement_indices, size=num_to_poison, replace=False
            )
        
        return poisoned_indices
    
    def flip_labels(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray) -> np.ndarray:
        y_poisoned = y.copy()
        y_poisoned[indices] = self.flip_to_class
        return y_poisoned
