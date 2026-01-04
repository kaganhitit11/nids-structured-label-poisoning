"""
Base class for poisoning strategies
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class BasePoisoningStrategy(ABC):
    """
    Base class for label poisoning strategies
    """
    
    def __init__(self, poison_rate: float = 0.1, random_state: int = 42):
        """
        Args:
            poison_rate: Fraction of training labels to flip (0.0 to 1.0)
            random_state: Random seed for reproducibility
        """
        if not 0.0 <= poison_rate <= 1.0:
            raise ValueError(f"poison_rate must be between 0.0 and 1.0, got {poison_rate}")
        
        self.poison_rate = poison_rate
        self.random_state = random_state
        self.poisoned_indices = None
        np.random.seed(random_state)
    
    @abstractmethod
    def select_samples_to_poison(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Select which samples to poison
        
        Args:
            X: Feature matrix
            y: Label vector
        
        Returns:
            Array of indices to poison
        """
        pass
    
    @abstractmethod
    def flip_labels(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """
        Flip labels for selected samples
        
        Args:
            X: Feature matrix
            y: Label vector
            indices: Indices of samples to poison
        
        Returns:
            Poisoned label vector
        """
        pass
    
    def poison(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply poisoning strategy to dataset
        
        Args:
            X: Feature matrix
            y: Label vector
        
        Returns:
            X (unchanged), y_poisoned, poisoned_indices
        """
        logger.info(f"Applying {self.__class__.__name__} with poison_rate={self.poison_rate}")
        logger.info(f"Dataset size: {len(y)} samples")
        
        # Select samples to poison
        self.poisoned_indices = self.select_samples_to_poison(X, y)
        
        logger.info(f"Selected {len(self.poisoned_indices)} samples to poison "
                   f"({len(self.poisoned_indices)/len(y)*100:.2f}%)")
        
        # Flip labels
        y_poisoned = self.flip_labels(X, y.copy(), self.poisoned_indices)
        
        # Verify poisoning
        num_flipped = np.sum(y != y_poisoned)
        logger.info(f"Actually flipped {num_flipped} labels "
                   f"({num_flipped/len(y)*100:.2f}%)")
        
        return X, y_poisoned
    
    def get_poisoned_indices(self) -> Optional[np.ndarray]:
        """Return indices of poisoned samples"""
        return self.poisoned_indices
    
    def save_poisoned_data(self, X: np.ndarray, y_poisoned: np.ndarray, 
                          output_path: str):
        """Save poisoned dataset"""
        from pathlib import Path
        
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save features and poisoned labels
        np.save(output_path / "X.npy", X)
        np.save(output_path / "y_poisoned.npy", y_poisoned)
        
        # Save poisoned indices
        if self.poisoned_indices is not None:
            np.save(output_path / "poisoned_indices.npy", self.poisoned_indices)
        
        # Save metadata
        import json
        metadata = {
            'strategy': self.__class__.__name__,
            'poison_rate': self.poison_rate,
            'random_state': self.random_state,
            'num_samples': len(y_poisoned),
            'num_poisoned': len(self.poisoned_indices) if self.poisoned_indices is not None else 0,
            'num_classes': len(np.unique(y_poisoned))
        }
        
        with open(output_path / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Poisoned data saved to {output_path}")
