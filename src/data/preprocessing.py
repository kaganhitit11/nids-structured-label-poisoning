"""
Unified preprocessing pipeline for NIDS datasets

Preprocessing steps:
1. Remove malformed records and duplicate flows
2. Handle missing values
3. Encode categorical fields (protocol, service, flags)
4. Normalize numerical features
5. Construct stratified training, validation, and test splits
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from pathlib import Path
import logging
import pickle
from typing import Tuple, Dict, Any

logger = logging.getLogger(__name__)


class NIDSPreprocessor:
    """
    Unified preprocessing pipeline for NIDS datasets
    """
    
    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='mean')
        self.feature_names = None
        self.categorical_columns = []
        self.numerical_columns = []
        self.is_fitted = False
    
    def identify_column_types(self, X: pd.DataFrame):
        """Identify categorical and numerical columns"""
        self.categorical_columns = []
        self.numerical_columns = []
        
        for col in X.columns:
            if X[col].dtype == 'object' or X[col].dtype.name == 'category':
                self.categorical_columns.append(col)
            else:
                # Check if it's truly numerical or just numeric codes for categories
                unique_values = X[col].nunique()
                if unique_values < 20 and X[col].dtype in ['int64', 'int32']:
                    # Likely categorical
                    self.categorical_columns.append(col)
                else:
                    self.numerical_columns.append(col)
        
        logger.info(f"Identified {len(self.categorical_columns)} categorical columns")
        logger.info(f"Identified {len(self.numerical_columns)} numerical columns")
    
    def remove_malformed_records(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Remove malformed records:
        - Rows with too many missing values (>50%)
        - Infinite values
        - Invalid values
        """
        logger.info(f"Initial samples: {len(X)}")
        
        # Remove rows with too many missing values
        missing_threshold = 0.5
        missing_mask = X.isnull().sum(axis=1) / len(X.columns) < missing_threshold
        X = X[missing_mask]
        y = y[missing_mask]
        logger.info(f"After removing rows with >{missing_threshold*100}% missing: {len(X)}")
        
        # Replace infinite values with NaN
        X = X.replace([np.inf, -np.inf], np.nan)
        
        # Remove rows with any remaining NaN in critical columns (if any)
        # This can be customized based on dataset
        
        return X, y
    
    def remove_duplicates(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Remove duplicate flows"""
        logger.info(f"Before removing duplicates: {len(X)}")
        
        # Combine X and y for duplicate detection
        df = X.copy()
        df['__label__'] = y.values
        
        # Remove exact duplicates
        df = df.drop_duplicates()
        
        y = df['__label__']
        X = df.drop('__label__', axis=1)
        
        logger.info(f"After removing duplicates: {len(X)}")
        
        return X, y
    
    def encode_categorical(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Encode categorical fields using one-hot encoding or label encoding
        
        Args:
            X: Input DataFrame
            fit: Whether to fit the encoder (True for training, False for test)
        """
        X = X.copy()
        
        for col in self.categorical_columns:
            if col not in X.columns:
                continue
            
            if fit:
                # Fit label encoder
                le = LabelEncoder()
                # Handle unseen categories by adding a 'Unknown' category
                X[col] = X[col].fillna('Unknown').astype(str)
                le.fit(X[col])
                self.label_encoders[col] = le
            
            # Transform
            if col in self.label_encoders:
                le = self.label_encoders[col]
                X[col] = X[col].fillna('Unknown').astype(str)
                # Handle unseen categories
                X[col] = X[col].apply(
                    lambda x: x if x in le.classes_ else 'Unknown'
                )
                # If 'Unknown' is not in classes, add it
                if 'Unknown' not in le.classes_:
                    le.classes_ = np.append(le.classes_, 'Unknown')
                X[col] = le.transform(X[col])
        
        return X
    
    def normalize_numerical(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Normalize numerical features using StandardScaler
        
        Args:
            X: Input DataFrame
            fit: Whether to fit the scaler (True for training, False for test)
        """
        X = X.copy()
        
        if not self.numerical_columns:
            return X
        
        # Select only numerical columns that exist in X
        num_cols = [col for col in self.numerical_columns if col in X.columns]
        
        if not num_cols:
            return X
        
        if fit:
            # Fit imputer and scaler
            X[num_cols] = self.imputer.fit_transform(X[num_cols])
            X[num_cols] = self.scaler.fit_transform(X[num_cols])
            self.is_fitted = True
        else:
            # Transform only
            if not self.is_fitted:
                raise ValueError("Preprocessor must be fitted before transforming")
            X[num_cols] = self.imputer.transform(X[num_cols])
            X[num_cols] = self.scaler.transform(X[num_cols])
        
        return X
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit preprocessor and transform data (for training set)
        
        Args:
            X: Features
            y: Labels
        
        Returns:
            X_transformed, y_clean
        """
        logger.info(f"Preprocessing {self.dataset_name} dataset...")
        
        # Remove malformed records
        X, y = self.remove_malformed_records(X, y)
        
        # Remove duplicates
        X, y = self.remove_duplicates(X, y)
        
        # Identify column types
        self.identify_column_types(X)
        
        # Encode categorical features
        X = self.encode_categorical(X, fit=True)
        
        # Normalize numerical features
        X = self.normalize_numerical(X, fit=True)
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        logger.info(f"Preprocessing complete. Final shape: {X.shape}")
        
        return X, y
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted preprocessor (for validation/test sets)
        
        Args:
            X: Features
        
        Returns:
            X_transformed
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming")
        
        X = X.copy()
        
        # Encode categorical features
        X = self.encode_categorical(X, fit=False)
        
        # Normalize numerical features
        X = self.normalize_numerical(X, fit=False)
        
        # Ensure same column order as training
        X = X[self.feature_names]
        
        return X
    
    def save(self, output_path: str):
        """Save fitted preprocessor"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'wb') as f:
            pickle.dump(self, f)
        logger.info(f"Preprocessor saved to {output_path}")
    
    @staticmethod
    def load(input_path: str) -> 'NIDSPreprocessor':
        """Load fitted preprocessor"""
        with open(input_path, 'rb') as f:
            preprocessor = pickle.load(f)
        logger.info(f"Preprocessor loaded from {input_path}")
        return preprocessor


def preprocess_dataset(dataset_name: str,
                       input_dir: str = "data/raw",
                       output_dir: str = "data/processed",
                       save_preprocessor: bool = True) -> Dict[str, Any]:
    """
    Preprocess a NIDS dataset and save processed data
    
    Args:
        dataset_name: Name of dataset
        input_dir: Directory containing raw data
        output_dir: Directory to save processed data
        save_preprocessor: Whether to save the fitted preprocessor
    
    Returns:
        Dictionary with paths to processed data and metadata
    """
    from .loaders import get_loader
    
    # Load raw data
    loader = get_loader(dataset_name, data_dir=f"{input_dir}/{dataset_name}")
    X, y = loader.load()
    
    logger.info(f"Loaded {dataset_name}: {X.shape[0]} samples, {X.shape[1]} features")
    
    # Initialize preprocessor
    preprocessor = NIDSPreprocessor(dataset_name)
    
    # Fit and transform
    X_processed, y_clean = preprocessor.fit_transform(X, y)
    
    # Save processed data
    output_path = Path(output_dir) / dataset_name
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Convert to numpy arrays
    X_processed = X_processed.to_numpy()
    y_clean = y_clean.to_numpy()
    
    # Save as numpy arrays
    np.save(output_path / "X.npy", X_processed)
    np.save(output_path / "y.npy", y_clean)
    
    # Save feature names
    with open(output_path / "feature_names.txt", 'w') as f:
        for fname in preprocessor.feature_names:
            f.write(f"{fname}\n")
    
    # Save preprocessor
    if save_preprocessor:
        preprocessor.save(output_path / "preprocessor.pkl")
    
    # Save metadata
    metadata = {
        'dataset_name': dataset_name,
        'num_samples': len(X_processed),
        'num_features': X_processed.shape[1],
        'num_classes': len(np.unique(y_clean)),
        'class_distribution': {
            int(k): int(v) for k, v in zip(*np.unique(y_clean, return_counts=True))
        },
        'feature_names': preprocessor.feature_names,
        'categorical_columns': preprocessor.categorical_columns,
        'numerical_columns': preprocessor.numerical_columns
    }
    
    import json
    with open(output_path / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Processed data saved to {output_path}")
    logger.info(f"  - X.npy: {X_processed.shape}")
    logger.info(f"  - y.npy: {y_clean.shape}")
    logger.info(f"  - Number of classes: {metadata['num_classes']}")
    
    return metadata


if __name__ == "__main__":
    import argparse
    from ..utils import setup_logging
    
    setup_logging()
    
    parser = argparse.ArgumentParser(description="Preprocess NIDS datasets")
    parser.add_argument('--dataset', type=str, default='all',
                       help='Dataset to preprocess (unsw_nb15, cicids2017, etc., or "all")')
    parser.add_argument('--input_dir', type=str, default='data/raw',
                       help='Directory containing raw datasets')
    parser.add_argument('--output_dir', type=str, default='data/processed',
                       help='Directory to save processed datasets')
    
    args = parser.parse_args()
    
    if args.dataset == 'all':
        datasets = ['unsw_nb15', 'cicids2017', 'lycos_ids2017', 'cupid', 'gtcs']
    else:
        datasets = [args.dataset]
    
    for dataset_name in datasets:
        try:
            print(f"\n{'='*60}")
            print(f"Preprocessing: {dataset_name.upper()}")
            print(f"{'='*60}")
            preprocess_dataset(dataset_name, args.input_dir, args.output_dir)
        except Exception as e:
            logger.error(f"Error preprocessing {dataset_name}: {e}")
            continue
