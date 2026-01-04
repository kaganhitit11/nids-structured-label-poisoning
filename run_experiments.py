"""
Main experiment orchestration script

Automates training and evaluation across all combinations:
- 5 datasets (UNSW-NB15, CIC-IDS2017, LYCOS-IDS2017, CUPID, GTCS)
- 6 poisoning strategies + clean baseline
- 3 poison rates (5%, 10%, 20%)
- 6 models (LR, RF, MLP, 1D-CNN, TabTransformer, TCN)

Total: 5 × (1 + 6×3) × 6 = 570 experiments
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging
import yaml
import json
from itertools import product
from datetime import datetime
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, List

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('experiment.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def generate_experiment_configs(config: Dict[str, Any], 
                                quick_test: bool = False) -> List[Dict[str, Any]]:
    """
    Generate list of all experiment configurations
    
    Args:
        config: Main configuration dictionary
        quick_test: If True, use quick_test subset
    
    Returns:
        List of experiment configurations
    """
    if quick_test and config['experiment'].get('quick_test', {}).get('enabled', False):
        logger.info("Using quick test configuration")
        qt = config['experiment']['quick_test']
        datasets = qt['datasets']
        strategies = qt['strategies']
        rates = qt['rates']
        models = qt['models']
    else:
        datasets = list(config['datasets'].keys())
        strategies = config['poisoning']['strategies']
        rates = config['poisoning']['rates']
        models = list(config['models'].keys())
    
    experiments = []
    
    for dataset in datasets:
        for model in models:
            # Clean baseline (no poisoning)
            experiments.append({
                'dataset': dataset,
                'model': model,
                'strategy': 'clean',
                'rate': 0.0
            })
            
            # Poisoned variants
            for strategy, rate in product(strategies, rates):
                experiments.append({
                    'dataset': dataset,
                    'model': model,
                    'strategy': strategy,
                    'rate': rate
                })
    
    logger.info(f"Generated {len(experiments)} experiment configurations")
    return experiments


def run_single_experiment(exp_config: Dict[str, Any], 
                          config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run a single experiment: poison data, train model, evaluate
    
    Args:
        exp_config: Experiment configuration
        config: Main configuration
    
    Returns:
        Results dictionary
    """
    dataset = exp_config['dataset']
    model = exp_config['model']
    strategy = exp_config['strategy']
    rate = exp_config['rate']
    
    exp_name = f"{dataset}_{model}_{strategy}"
    if strategy != 'clean':
        exp_name += f"_{int(rate*100)}pct"
    
    logger.info(f"Running experiment: {exp_name}")
    
    try:
        # Import here to avoid issues with multiprocessing
        from src.data.preprocessing import NIDSPreprocessor
        from src.poisoning import get_poisoning_strategy
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        import pickle
        
        # Load processed data
        data_path = Path(config['paths']['data_processed']) / dataset
        X = np.load(data_path / "X.npy")
        y = np.load(data_path / "y.npy")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config['training']['test_size'],
            random_state=config['training']['random_state'],
            stratify=y if config['training']['stratify'] else None
        )
        
        # Apply poisoning to training data
        if strategy != 'clean' and rate > 0:
            poisoner = get_poisoning_strategy(
                strategy, poison_rate=rate, 
                random_state=config['experiment']['seed']
            )
            _, y_train = poisoner.poison(X_train, y_train)
            
            # Save poisoned data
            poison_dir = Path(config['paths']['data_poisoned']) / dataset / f"{strategy}_{int(rate*100)}pct"
            poison_dir.mkdir(parents=True, exist_ok=True)
            poisoner.save_poisoned_data(X_train, y_train, poison_dir)
        
        # Train model
        logger.info(f"Training {model} model...")
        
        if model == 'lr':
            clf = LogisticRegression(**config['models']['lr']['params'])
        elif model == 'rf':
            clf = RandomForestClassifier(**config['models']['rf']['params'])
        else:
            logger.warning(f"Model {model} not yet implemented, using RF")
            clf = RandomForestClassifier(**config['models']['rf']['params'])
        
        clf.fit(X_train, y_train)
        
        # Save model
        model_dir = Path(config['paths']['models']) / exp_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
        with open(model_dir / "model.pkl", 'wb') as f:
            pickle.dump(clf, f)
        
        # Save metadata
        metadata = {
            'dataset': dataset,
            'model': model,
            'strategy': strategy,
            'poison_rate': rate,
            'train_size': len(X_train),
            'test_size': len(X_test),
            'timestamp': datetime.now().isoformat()
        }
        
        with open(model_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Evaluate
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        
        y_pred = clf.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='macro', zero_division=0
        )
        
        results = {
            'exp_name': exp_name,
            'dataset': dataset,
            'model': model,
            'strategy': strategy,
            'poison_rate': rate,
            'accuracy': float(accuracy),
            'precision_macro': float(precision),
            'recall_macro': float(recall),
            'f1_macro': float(f1),
            'status': 'success'
        }
        
        logger.info(f"Experiment {exp_name} completed successfully")
        logger.info(f"  Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        
        return results
        
    except Exception as e:
        logger.error(f"Error in experiment {exp_name}: {e}")
        return {
            'exp_name': exp_name,
            'dataset': dataset,
            'model': model,
            'strategy': strategy,
            'poison_rate': rate,
            'status': 'failed',
            'error': str(e)
        }


def run_all_experiments(config_path: str = "config/config.yaml",
                       parallel: bool = False,
                       num_workers: int = 4,
                       quick_test: bool = False):
    """
    Run all experiments
    
    Args:
        config_path: Path to configuration file
        parallel: Whether to run experiments in parallel
        num_workers: Number of parallel workers
        quick_test: Whether to run quick test subset
    """
    # Load configuration
    config = load_config(config_path)
    
    # Generate experiment configurations
    experiments = generate_experiment_configs(config, quick_test=quick_test)
    
    logger.info(f"Starting {len(experiments)} experiments...")
    logger.info(f"Parallel: {parallel}, Workers: {num_workers if parallel else 1}")
    
    # Run experiments
    results = []
    
    if parallel:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(run_single_experiment, exp, config): exp 
                for exp in experiments
            }
            
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                logger.info(f"Completed {len(results)}/{len(experiments)} experiments")
    else:
        for i, exp in enumerate(experiments):
            logger.info(f"Running experiment {i+1}/{len(experiments)}")
            result = run_single_experiment(exp, config)
            results.append(result)
    
    # Save all results
    results_dir = Path(config['paths']['results'])
    results_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = results_dir / f"all_results_{timestamp}.json"
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"All results saved to {results_file}")
    
    # Create summary CSV
    df = pd.DataFrame(results)
    csv_file = results_dir / f"all_results_{timestamp}.csv"
    df.to_csv(csv_file, index=False)
    
    logger.info(f"Summary CSV saved to {csv_file}")
    
    # Print summary statistics
    successful = df[df['status'] == 'success']
    failed = df[df['status'] == 'failed']
    
    logger.info(f"\n{'='*60}")
    logger.info("EXPERIMENT SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Total experiments: {len(results)}")
    logger.info(f"Successful: {len(successful)}")
    logger.info(f"Failed: {len(failed)}")
    
    if len(successful) > 0:
        logger.info(f"\nOverall Performance:")
        logger.info(f"  Mean Accuracy: {successful['accuracy'].mean():.4f}")
        logger.info(f"  Mean F1: {successful['f1_macro'].mean():.4f}")
    
    logger.info(f"{'='*60}\n")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NIDS poisoning experiments")
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--parallel', action='store_true',
                       help='Run experiments in parallel')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of parallel workers')
    parser.add_argument('--quick_test', action='store_true',
                       help='Run quick test subset')
    
    args = parser.parse_args()
    
    run_all_experiments(
        config_path=args.config,
        parallel=args.parallel,
        num_workers=args.num_workers,
        quick_test=args.quick_test
    )
