"""
Dataset loaders for NIDS datasets

Supports:
- UNSW-NB15
- CIC-IDS2017
- LYCOS-IDS2017
- CUPID
- GTCS
"""

import os
import pandas as pd
import numpy as np
import requests
import wget
from pathlib import Path
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Base class for dataset loaders"""
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = data_dir
        Path(data_dir).mkdir(parents=True, exist_ok=True)
    
    def download(self):
        """Download dataset"""
        raise NotImplementedError
    
    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Load dataset and return features, labels"""
        raise NotImplementedError


class UNSWN B15Loader(DatasetLoader):
    """
    UNSW-NB15 Dataset Loader
    
    Reference: https://research.unsw.edu.au/projects/unsw-nb15-dataset
    """
    
    FEATURE_NAMES = [
        'srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur', 'sbytes',
        'dbytes', 'sttl', 'dttl', 'sloss', 'dloss', 'service', 'Sload', 'Dload',
        'Spkts', 'Dpkts', 'swin', 'dwin', 'stcpb', 'dtcpb', 'smeansz', 'dmeansz',
        'trans_depth', 'res_bdy_len', 'Sjit', 'Djit', 'Stime', 'Ltime', 'Sintpkt',
        'Dintpkt', 'tcprtt', 'synack', 'ackdat', 'is_sm_ips_ports', 'ct_state_ttl',
        'ct_flw_http_mthd', 'is_ftp_login', 'ct_ftp_cmd', 'ct_srv_src', 'ct_srv_dst',
        'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm',
        'ct_dst_src_ltm', 'attack_cat', 'Label'
    ]
    
    ATTACK_CATEGORIES = {
        'Normal': 0,
        'Generic': 1,
        'Exploits': 2,
        'Fuzzers': 3,
        'DoS': 4,
        'Reconnaissance': 5,
        'Analysis': 6,
        'Backdoor': 7,
        'Shellcode': 8,
        'Worms': 9
    }
    
    def __init__(self, data_dir: str = "data/raw/unsw_nb15"):
        super().__init__(data_dir)
        self.dataset_name = "unsw_nb15"
    
    def download(self):
        """
        Download UNSW-NB15 dataset
        
        Note: Manual download required from official website
        Instructions provided for users
        """
        logger.info("UNSW-NB15 requires manual download from:")
        logger.info("https://research.unsw.edu.au/projects/unsw-nb15-dataset")
        logger.info(f"Please download files and place them in: {self.data_dir}")
        logger.info("Required files:")
        logger.info("  - UNSW-NB15_1.csv")
        logger.info("  - UNSW-NB15_2.csv")
        logger.info("  - UNSW-NB15_3.csv")
        logger.info("  - UNSW-NB15_4.csv")
        logger.info("  - UNSW_NB15_training-set.csv")
        logger.info("  - UNSW_NB15_testing-set.csv")
    
    def load(self, use_official_split: bool = False) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load UNSW-NB15 dataset
        
        Args:
            use_official_split: If True, use official train/test split files
        
        Returns:
            X: Features DataFrame
            y: Labels Series
        """
        logger.info(f"Loading UNSW-NB15 dataset from {self.data_dir}")
        
        if use_official_split:
            # Load official train/test split
            train_path = os.path.join(self.data_dir, "UNSW_NB15_training-set.csv")
            test_path = os.path.join(self.data_dir, "UNSW_NB15_testing-set.csv")
            
            if not os.path.exists(train_path) or not os.path.exists(test_path):
                raise FileNotFoundError(
                    f"Official split files not found. Please download from official website."
                )
            
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            df = pd.concat([train_df, test_df], ignore_index=True)
        else:
            # Load all CSV files
            dfs = []
            for i in range(1, 5):
                file_path = os.path.join(self.data_dir, f"UNSW-NB15_{i}.csv")
                if os.path.exists(file_path):
                    logger.info(f"Loading {file_path}")
                    df_part = pd.read_csv(file_path, header=None, names=self.FEATURE_NAMES)
                    dfs.append(df_part)
                else:
                    logger.warning(f"File not found: {file_path}")
            
            if not dfs:
                raise FileNotFoundError(
                    f"No dataset files found in {self.data_dir}. "
                    f"Please run download() first or manually download the dataset."
                )
            
            df = pd.concat(dfs, ignore_index=True)
        
        logger.info(f"Loaded {len(df)} samples")
        
        # Separate features and labels
        if 'attack_cat' in df.columns:
            # Map attack categories to numeric labels
            df['label'] = df['attack_cat'].map(self.ATTACK_CATEGORIES)
            # Fill NaN values (for 'Normal' class if attack_cat is empty)
            df['label'] = df['label'].fillna(0)
            X = df.drop(['attack_cat', 'Label', 'label'], axis=1)
            y = df['label']
        elif 'Label' in df.columns:
            # Binary classification
            X = df.drop(['Label'], axis=1)
            y = df['Label']
        else:
            raise ValueError("No label column found in dataset")
        
        return X, y


class CICIDS2017Loader(DatasetLoader):
    """
    CIC-IDS2017 Dataset Loader
    
    Reference: https://www.unb.ca/cic/datasets/ids-2017.html
    """
    
    FILES = [
        "Monday-WorkingHours.pcap_ISCX.csv",
        "Tuesday-WorkingHours.pcap_ISCX.csv",
        "Wednesday-workingHours.pcap_ISCX.csv",
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    ]
    
    ATTACK_CATEGORIES = {
        'BENIGN': 0,
        'FTP-Patator': 1,
        'SSH-Patator': 2,
        'DoS slowloris': 3,
        'DoS Slowhttptest': 4,
        'DoS Hulk': 5,
        'DoS GoldenEye': 6,
        'Heartbleed': 7,
        'Web Attack � Brute Force': 8,
        'Web Attack � XSS': 9,
        'Web Attack � Sql Injection': 10,
        'Infiltration': 11,
        'Bot': 12,
        'PortScan': 13,
        'DDoS': 14
    }
    
    def __init__(self, data_dir: str = "data/raw/cicids2017"):
        super().__init__(data_dir)
        self.dataset_name = "cicids2017"
    
    def download(self):
        """Download CIC-IDS2017 dataset"""
        logger.info("CIC-IDS2017 requires manual download from:")
        logger.info("https://www.unb.ca/cic/datasets/ids-2017.html")
        logger.info(f"Please download CSV files and place them in: {self.data_dir}")
        logger.info("Required files:")
        for file in self.FILES:
            logger.info(f"  - {file}")
    
    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Load CIC-IDS2017 dataset"""
        logger.info(f"Loading CIC-IDS2017 dataset from {self.data_dir}")
        
        dfs = []
        for file in self.FILES:
            file_path = os.path.join(self.data_dir, file)
            if os.path.exists(file_path):
                logger.info(f"Loading {file}")
                df_part = pd.read_csv(file_path)
                dfs.append(df_part)
            else:
                logger.warning(f"File not found: {file_path}")
        
        if not dfs:
            raise FileNotFoundError(
                f"No dataset files found in {self.data_dir}. "
                f"Please run download() first."
            )
        
        df = pd.concat(dfs, ignore_index=True)
        logger.info(f"Loaded {len(df)} samples")
        
        # Extract label column (typically named 'Label' or ' Label')
        label_col = [col for col in df.columns if 'label' in col.lower()]
        if not label_col:
            raise ValueError("No label column found in dataset")
        
        label_col = label_col[0]
        
        # Map attack categories to numeric labels
        df['label'] = df[label_col].str.strip().map(self.ATTACK_CATEGORIES)
        
        # Handle unknown categories
        if df['label'].isna().any():
            unknown_cats = df[df['label'].isna()][label_col].unique()
            logger.warning(f"Unknown attack categories found: {unknown_cats}")
            # Assign new labels to unknown categories
            next_label = max(self.ATTACK_CATEGORIES.values()) + 1
            for cat in unknown_cats:
                self.ATTACK_CATEGORIES[cat] = next_label
                df.loc[df[label_col] == cat, 'label'] = next_label
                next_label += 1
        
        X = df.drop([label_col, 'label'], axis=1)
        y = df['label']
        
        return X, y


class LYCOSIDS2017Loader(DatasetLoader):
    """
    LYCOS-IDS2017 Dataset Loader (Re-extracted CIC-IDS2017)
    """
    
    def __init__(self, data_dir: str = "data/raw/lycos_ids2017"):
        super().__init__(data_dir)
        self.dataset_name = "lycos_ids2017"
    
    def download(self):
        """Download LYCOS-IDS2017 dataset"""
        logger.info("LYCOS-IDS2017 can be downloaded from:")
        logger.info("https://www.kaggle.com/datasets/cicdataset/lycos-ids2017")
        logger.info(f"Please download and place files in: {self.data_dir}")
    
    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Load LYCOS-IDS2017 dataset"""
        logger.info(f"Loading LYCOS-IDS2017 dataset from {self.data_dir}")
        
        # Similar structure to CIC-IDS2017
        csv_files = list(Path(self.data_dir).glob("*.csv"))
        
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files found in {self.data_dir}. "
                f"Please run download() first."
            )
        
        dfs = []
        for file_path in csv_files:
            logger.info(f"Loading {file_path.name}")
            df_part = pd.read_csv(file_path)
            dfs.append(df_part)
        
        df = pd.concat(dfs, ignore_index=True)
        logger.info(f"Loaded {len(df)} samples")
        
        # Extract labels (assuming similar structure to CIC-IDS2017)
        label_col = [col for col in df.columns if 'label' in col.lower()]
        if not label_col:
            raise ValueError("No label column found in dataset")
        
        label_col = label_col[0]
        X = df.drop([label_col], axis=1)
        y = df[label_col]
        
        return X, y


class CUPIDLoader(DatasetLoader):
    """
    CUPID Dataset Loader
    Small testbed, professional profiling (scripted + humans)
    """
    
    def __init__(self, data_dir: str = "data/raw/cupid"):
        super().__init__(data_dir)
        self.dataset_name = "cupid"
    
    def download(self):
        """Download CUPID dataset"""
        logger.info("CUPID dataset information:")
        logger.info("Please contact dataset authors for access")
        logger.info(f"Place downloaded files in: {self.data_dir}")
    
    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Load CUPID dataset"""
        logger.info(f"Loading CUPID dataset from {self.data_dir}")
        
        csv_files = list(Path(self.data_dir).glob("*.csv"))
        
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files found in {self.data_dir}. "
                f"Please download the dataset first."
            )
        
        dfs = []
        for file_path in csv_files:
            logger.info(f"Loading {file_path.name}")
            df_part = pd.read_csv(file_path)
            dfs.append(df_part)
        
        df = pd.concat(dfs, ignore_index=True)
        logger.info(f"Loaded {len(df)} samples")
        
        # Binary classification (benign vs. attack)
        label_col = [col for col in df.columns if 'label' in col.lower()]
        if not label_col:
            raise ValueError("No label column found in dataset")
        
        label_col = label_col[0]
        X = df.drop([label_col], axis=1)
        y = df[label_col]
        
        return X, y


class GTCSLoader(DatasetLoader):
    """
    GTCS Dataset Loader
    Weak logs (virtual topology), CICFlowMeter features, benign via Ostinato
    """
    
    def __init__(self, data_dir: str = "data/raw/gtcs"):
        super().__init__(data_dir)
        self.dataset_name = "gtcs"
    
    def download(self):
        """Download GTCS dataset"""
        logger.info("GTCS dataset information:")
        logger.info("Please contact dataset authors for access")
        logger.info(f"Place downloaded files in: {self.data_dir}")
    
    def load(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Load GTCS dataset"""
        logger.info(f"Loading GTCS dataset from {self.data_dir}")
        
        csv_files = list(Path(self.data_dir).glob("*.csv"))
        
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files found in {self.data_dir}. "
                f"Please download the dataset first."
            )
        
        dfs = []
        for file_path in csv_files:
            logger.info(f"Loading {file_path.name}")
            df_part = pd.read_csv(file_path)
            dfs.append(df_part)
        
        df = pd.concat(dfs, ignore_index=True)
        logger.info(f"Loaded {len(df)} samples")
        
        label_col = [col for col in df.columns if 'label' in col.lower()]
        if not label_col:
            raise ValueError("No label column found in dataset")
        
        label_col = label_col[0]
        X = df.drop([label_col], axis=1)
        y = df[label_col]
        
        return X, y


def get_loader(dataset_name: str, data_dir: str = None) -> DatasetLoader:
    """
    Factory function to get appropriate dataset loader
    
    Args:
        dataset_name: Name of dataset ('unsw_nb15', 'cicids2017', etc.)
        data_dir: Optional custom data directory
    
    Returns:
        DatasetLoader instance
    """
    loaders = {
        'unsw_nb15': UNSWN B15Loader,
        'cicids2017': CICIDS2017Loader,
        'lycos_ids2017': LYCOSIDS2017Loader,
        'cupid': CUPIDLoader,
        'gtcs': GTCSLoader
    }
    
    if dataset_name not in loaders:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Available datasets: {list(loaders.keys())}"
        )
    
    if data_dir:
        return loaders[dataset_name](data_dir)
    return loaders[dataset_name]()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Download NIDS datasets")
    parser.add_argument('--dataset', type=str, default='all',
                       help='Dataset to download (unsw_nb15, cicids2017, etc., or "all")')
    parser.add_argument('--data_dir', type=str, default='data/raw',
                       help='Directory to store datasets')
    
    args = parser.parse_args()
    
    if args.dataset == 'all':
        datasets = ['unsw_nb15', 'cicids2017', 'lycos_ids2017', 'cupid', 'gtcs']
    else:
        datasets = [args.dataset]
    
    for dataset_name in datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name.upper()}")
        print(f"{'='*60}")
        loader = get_loader(dataset_name, args.data_dir)
        loader.download()
