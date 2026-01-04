"""
Feature-targeted poisoning strategy

Flip labels only for samples matching specific protocol/port/duration ranges
"""

import numpy as np
from .base import BasePoisoningStrategy
import logging

logger = logging.getLogger(__name__)


class FeatureTargetedPoisoning(BasePoisoningStrategy):
    """
    Feature-targeted poisoning
    
    Flip labels only for samples matching protocol/port/duration ranges.
    This targets samples with specific characteristics that make them
    easier to corrupt in specific regions of feature space.
    """
    
    def __init__(self, poison_rate: float = 0.1,
                 protocols: list = None,
                 port_ranges: list = None,
                 duration_threshold: float = None,
                 flip_to_class: int = 0,
                 random_state: int = 42):
        """
        Args:
            poison_rate: Fraction of matching samples to poison
            protocols: List of protocol values to target (if applicable)
            port_ranges: List of [min_port, max_port] ranges
            duration_threshold: Duration threshold (flows > threshold are targeted)
            flip_to_class: Class to flip to (default: 0 for benign)
            random_state: Random seed
        """
        super().__init__(poison_rate, random_state)
        self.protocols = protocols or []
        self.port_ranges = port_ranges or []
        self.duration_threshold = duration_threshold
        self.flip_to_class = flip_to_class
    
    def matches_criteria(self, X: np.ndarray, feature_names: list = None) -> np.ndarray:
        """
        Determine which samples match the targeting criteria
        
        Returns:
            Boolean mask of matching samples
        """
        mask = np.ones(len(X), dtype=bool)
        
        # Note: This is a simplified version
        # In practice, you would need to know which columns correspond to
        # protocol, port, duration, etc. This would come from feature_names
        
        # For demonstration, assume:
        # - Column 4 is protocol
        # - Column 1 is source port
        # - Column 3 is destination port  
        # - Column 6 is duration
        
        # Protocol filtering
        if self.protocols and X.shape[1] > 4:
            protocol_col = X[:, 4]
            protocol_mask = np.isin(protocol_col, self.protocols)
            mask &= protocol_mask
        
        # Port filtering
        if self.port_ranges and X.shape[1] > 3:
            sport_col = X[:, 1]
            dport_col = X[:, 3]
            
            port_mask = np.zeros(len(X), dtype=bool)
            for min_port, max_port in self.port_ranges:
                port_mask |= ((sport_col >= min_port) & (sport_col <= max_port))
                port_mask |= ((dport_col >= min_port) & (dport_col <= max_port))
            
            mask &= port_mask
        
        # Duration filtering
        if self.duration_threshold is not None and X.shape[1] > 6:
            duration_col = X[:, 6]
            duration_mask = duration_col > self.duration_threshold
            mask &= duration_mask
        
        return mask
    
    def select_samples_to_poison(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Select samples matching criteria to poison"""
        
        # Find samples matching criteria
        matching_mask = self.matches_criteria(X)
        matching_indices = np.where(matching_mask)[0]
        
        logger.info(f"Found {len(matching_indices)} samples matching criteria "
                   f"({len(matching_indices)/len(y)*100:.2f}%)")
        
        if len(matching_indices) == 0:
            logger.warning("No samples match the targeting criteria")
            return np.array([], dtype=int)
        
        # Sample poison_rate fraction of matching samples
        num_to_poison = int(len(matching_indices) * self.poison_rate)
        poisoned_indices = np.random.choice(
            matching_indices,
            size=min(num_to_poison, len(matching_indices)),
            replace=False
        )
        
        return poisoned_indices
    
    def flip_labels(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """Flip labels to flip_to_class"""
        y_poisoned = y.copy()
        
        # Only flip if not already flip_to_class
        flip_mask = y_poisoned[indices] != self.flip_to_class
        actual_flip_indices = indices[flip_mask]
        
        y_poisoned[actual_flip_indices] = self.flip_to_class
        
        logger.info(f"Flipped {len(actual_flip_indices)} labels to class {self.flip_to_class}")
        
        return y_poisoned
