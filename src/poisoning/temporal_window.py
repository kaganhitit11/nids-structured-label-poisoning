"""
Temporal-window poisoning strategy

Sort flows by time, flip labels within selected contiguous windows
"""

import numpy as np
from .base import BasePoisoningStrategy
import logging

logger = logging.getLogger(__name__)


class TemporalWindowPoisoning(BasePoisoningStrategy):
    """
    Temporal-window poisoning [12]
    
    Sort flows by time, flip labels within selected contiguous windows.
    Time-localized corruption resembling campaigns or bursts.
    """
    
    def __init__(self, poison_rate: float = 0.1,
                 window_size: int = 1000,
                 num_windows: int = None,
                 flip_to_class: int = 0,
                 random_state: int = 42):
        super().__init__(poison_rate, random_state)
        self.window_size = window_size
        self.num_windows = num_windows
        self.flip_to_class = flip_to_class
    
    def select_samples_to_poison(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Select samples in temporal windows"""
        
        # Determine number of windows if not specified
        if self.num_windows is None:
            total_to_poison = int(len(y) * self.poison_rate)
            self.num_windows = max(1, total_to_poison // self.window_size)
        
        logger.info(f"Creating {self.num_windows} temporal windows of size {self.window_size}")
        
        # Randomly select starting points for windows
        max_start = max(0, len(y) - self.window_size)
        window_starts = np.random.choice(
            max_start + 1,
            size=self.num_windows,
            replace=False
        )
        
        # Collect indices from all windows
        poisoned_indices = []
        for start in window_starts:
            end = min(start + self.window_size, len(y))
            window_indices = np.arange(start, end)
            poisoned_indices.extend(window_indices)
        
        poisoned_indices = np.unique(poisoned_indices)
        
        return poisoned_indices
    
    def flip_labels(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray) -> np.ndarray:
        y_poisoned = y.copy()
        y_poisoned[indices] = self.flip_to_class
        return y_poisoned
