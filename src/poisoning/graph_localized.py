"""
Graph-localized poisoning strategy

Build a communication graph, flip labels for flows tied to selected hosts/subnets
"""

import numpy as np
from .base import BasePoisoningStrategy
import logging

logger = logging.getLogger(__name__)


class GraphLocalizedPoisoning(BasePoisoningStrategy):
    """
    Graph-localized poisoning [13]
    
    Build a communication graph, flip labels for flows tied to selected
    hosts/subnets. Localized manipulation around selected entities.
    """
    
    def __init__(self, poison_rate: float = 0.1,
                 num_nodes_to_poison: int = 10,
                 flows_per_node: int = None,
                 flip_to_class: int = 0,
                 random_state: int = 42):
        super().__init__(poison_rate, random_state)
        self.num_nodes_to_poison = num_nodes_to_poison
        self.flows_per_node = flows_per_node
        self.flip_to_class = flip_to_class
    
    def select_samples_to_poison(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Select samples based on graph structure
        
        Note: This is a simplified implementation.
        In practice, you would:
        1. Extract source/destination IP addresses
        2. Build a communication graph
        3. Select high-degree or central nodes
        4. Poison all flows involving those nodes
        """
        
        # Simplified: randomly select "nodes" (really just random groups)
        total_to_poison = int(len(y) * self.poison_rate)
        
        if self.flows_per_node is None:
            self.flows_per_node = total_to_poison // self.num_nodes_to_poison
        
        logger.info(f"Selecting {self.num_nodes_to_poison} nodes with "
                   f"~{self.flows_per_node} flows each")
        
        # Randomly partition samples into "nodes"
        all_indices = np.arange(len(y))
        np.random.shuffle(all_indices)
        
        poisoned_indices = []
        samples_per_node = len(y) // self.num_nodes_to_poison
        
        for node_id in range(self.num_nodes_to_poison):
            start_idx = node_id * samples_per_node
            end_idx = min(start_idx + samples_per_node, len(y))
            node_samples = all_indices[start_idx:end_idx]
            
            # Select flows_per_node samples from this node
            num_to_select = min(self.flows_per_node, len(node_samples))
            selected = np.random.choice(node_samples, size=num_to_select, replace=False)
            poisoned_indices.extend(selected)
        
        poisoned_indices = np.unique(poisoned_indices)
        
        return poisoned_indices
    
    def flip_labels(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray) -> np.ndarray:
        y_poisoned = y.copy()
        y_poisoned[indices] = self.flip_to_class
        return y_poisoned
