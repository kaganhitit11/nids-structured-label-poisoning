"""
Class-flipping poisoning strategy

Flip labels from a target attack class (→) to benign (or majority) class
"""

import numpy as np
from .base import BasePoisoningStrategy
import logging

logger = logging.getLogger(__name__)


class ClassFlippingPoisoning(BasePoisoningStrategy):
    """
    Class-flipping poisoning [8]
    
    Flip labels from a target attack class to benign or majority class.
    This is the simplest form of label poisoning.
    """
    
    def __init__(self, poison_rate: float = 0.1, 
                 target_class: int = None,
                 flip_to_class: int = 0,
                 random_state: int = 42):
        """
        Args:
            poison_rate: Fraction of training labels to flip
            target_class: Class to flip from (if None, uses largest attack class)
            flip_to_class: Class to flip to (default: 0 for benign)
            random_state: Random seed
        """
        super().__init__(poison_rate, random_state)
        self.target_class = target_class
        self.flip_to_class = flip_to_class
    
    def select_samples_to_poison(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Select samples to poison
        
        Strategy: 
        - If target_class is specified, select from that class
        - Otherwise, select from the largest attack class (excluding benign class 0)
        - Randomly sample poison_rate fraction of the target class
        """
        # Determine target class if not specified
        if self.target_class is None:
            # Find largest attack class (excluding benign class 0)
            unique, counts = np.unique(y[y != self.flip_to_class], return_counts=True)
            if len(unique) == 0:
                logger.warning("No attack samples found, selecting from all classes")
                unique, counts = np.unique(y, return_counts=True)
            
            self.target_class = unique[np.argmax(counts)]
            logger.info(f"Auto-selected target class: {self.target_class} "
                       f"(largest class with {counts[np.argmax(counts)]} samples)")
        
        # Get indices of target class
        target_indices = np.where(y == self.target_class)[0]
        
        if len(target_indices) == 0:
            logger.warning(f"No samples found for target class {self.target_class}")
            return np.array([], dtype=int)
        
        # Sample poison_rate fraction
        num_to_poison = int(len(target_indices) * self.poison_rate)
        poisoned_indices = np.random.choice(
            target_indices, 
            size=min(num_to_poison, len(target_indices)),
            replace=False
        )
        
        return poisoned_indices
    
    def flip_labels(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """Flip labels to flip_to_class"""
        y_poisoned = y.copy()
        y_poisoned[indices] = self.flip_to_class
        
        logger.info(f"Flipped {len(indices)} labels from class {self.target_class} "
                   f"to class {self.flip_to_class}")
        
        return y_poisoned
