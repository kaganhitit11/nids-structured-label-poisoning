"""
Utility functions for the NIDS label poisoning framework
"""

import os
import random
import yaml
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Dict, Any, Tuple
import logging


def setup_logging(log_file: str = None, level=logging.INFO):
    """Setup logging configuration"""
    handlers = [logging.StreamHandler()]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )
    return logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str):
    """Create directory if it doesn't exist"""
    Path(path).mkdir(parents=True, exist_ok=True)


def get_device(gpu_id: int = 0) -> torch.device:
    """Get torch device"""
    if torch.cuda.is_available():
        return torch.device(f'cuda:{gpu_id}')
    return torch.device('cpu')


def save_results(results: Dict[str, Any], output_path: str):
    """Save results to file"""
    ensure_dir(os.path.dirname(output_path))
    
    if output_path.endswith('.csv'):
        df = pd.DataFrame(results)
        df.to_csv(output_path, index=False)
    elif output_path.endswith('.json'):
        import json
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
    elif output_path.endswith('.pkl'):
        import pickle
        with open(output_path, 'wb') as f:
            pickle.dump(results, f)
    else:
        raise ValueError(f"Unsupported file format: {output_path}")


def load_results(input_path: str) -> Dict[str, Any]:
    """Load results from file"""
    if input_path.endswith('.csv'):
        return pd.read_csv(input_path).to_dict('records')
    elif input_path.endswith('.json'):
        import json
        with open(input_path, 'r') as f:
            return json.load(f)
    elif input_path.endswith('.pkl'):
        import pickle
        with open(input_path, 'rb') as f:
            return pickle.load(f)
    else:
        raise ValueError(f"Unsupported file format: {input_path}")


def get_experiment_name(dataset: str, model: str, strategy: str, rate: float) -> str:
    """Generate experiment name"""
    if strategy == "clean" or rate == 0:
        return f"{dataset}_{model}_clean"
    return f"{dataset}_{model}_{strategy}_{int(rate*100)}pct"


def split_data(X: np.ndarray, y: np.ndarray, 
               test_size: float = 0.2, 
               val_size: float = 0.1,
               random_state: int = 42,
               stratify: bool = True) -> Tuple:
    """Split data into train, validation, and test sets"""
    from sklearn.model_selection import train_test_split
    
    # First split: train+val vs test
    stratify_labels = y if stratify else None
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, 
        stratify=stratify_labels
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    stratify_labels_temp = y_temp if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, 
        random_state=random_state, stratify=stratify_labels_temp
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_class_distribution(y: np.ndarray) -> Dict[int, int]:
    """Get class distribution"""
    unique, counts = np.unique(y, return_counts=True)
    return dict(zip(unique.astype(int), counts.astype(int)))


def print_class_distribution(y: np.ndarray, class_names: list = None, title: str = "Class Distribution"):
    """Print class distribution"""
    dist = get_class_distribution(y)
    print(f"\n{title}:")
    print("-" * 50)
    for class_id, count in sorted(dist.items()):
        class_name = class_names[class_id] if class_names else f"Class {class_id}"
        percentage = (count / len(y)) * 100
        print(f"{class_name:30s}: {count:6d} ({percentage:5.2f}%)")
    print("-" * 50)
    print(f"Total samples: {len(y)}\n")
