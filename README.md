# NIDS Structured Label Poisoning Research

Cross-dataset evaluation of robustness in machine learning-based intrusion detection under structured label poisoning.

## Project Overview

This repository implements a comprehensive evaluation framework for assessing NIDS robustness against structured label poisoning attacks. The project evaluates:

- **5 Datasets**: UNSW-NB15, CIC-IDS2017, LYCOS-IDS2017, CUPID, GTCS
- **6 Poisoning Strategies**: Class-flipping, Feature-targeted, Influence-aware, Disagreement-based, Temporal-window, Graph-localized
- **6 Model Architectures**: Logistic Regression, Random Forest, MLP, 1D-CNN, TabTransformer, TCN
- **3 Defense Mechanisms**: Poison-filtering, Reweighting, Composite suspiciousness
- **Multiple Poison Rates**: 0%, 5%, 10%, 20%

## Repository Structure

```
nids-structured-label-poisoning/
├── README.md
├── requirements.txt
├── config/
│   └── config.yaml                 # Configuration for datasets, models, experiments
├── data/
│   ├── raw/                        # Original downloaded datasets
│   │   ├── unsw_nb15/
│   │   ├── cicids2017/
│   │   ├── lycos_ids2017/
│   │   ├── cupid/
│   │   └── gtcs/
│   ├── processed/                  # Preprocessed clean datasets
│   │   └── {dataset_name}/
│   └── poisoned/                   # Poisoned dataset variants
│       └── {dataset}/{strategy}_{rate}/
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loaders.py             # Dataset download and loading
│   │   └── preprocessing.py       # Unified preprocessing pipeline
│   ├── poisoning/
│   │   ├── __init__.py
│   │   ├── base.py                # Base poisoning class
│   │   ├── class_flipping.py
│   │   ├── feature_targeted.py
│   │   ├── influence_aware.py
│   │   ├── disagreement_based.py
│   │   ├── temporal_window.py
│   │   └── graph_localized.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py                # Base model interface
│   │   ├── lr.py                  # Logistic Regression
│   │   ├── rf.py                  # Random Forest
│   │   ├── mlp.py                 # Multi-Layer Perceptron
│   │   ├── cnn1d.py              # 1D-CNN
│   │   ├── tab_transformer.py     # TabTransformer
│   │   └── tcn.py                 # Temporal Convolutional Network
│   ├── defenses/
│   │   ├── __init__.py
│   │   ├── poison_filtering.py
│   │   ├── reweighting.py
│   │   └── composite_suspiciousness.py
│   ├── train.py                   # Training orchestration
│   ├── inference.py               # Model inference
│   ├── evaluation.py              # Evaluation metrics and plotting
│   └── utils.py                   # Utility functions
├── models/
│   └── checkpoints/               # Trained model checkpoints
│       └── {dataset}_{strategy}_{rate}_{model}/
├── results/
│   ├── metrics/                   # Evaluation metrics (CSV)
│   ├── plots/                     # Degradation curves, confusion matrices
│   └── logs/                      # Training logs
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_poisoning_experiments.ipynb
│   └── 03_results_analysis.ipynb
├── tests/
│   └── test_poisoning.py
└── run_experiments.py             # Main experiment orchestration script
```

## Installation

```bash
# Clone the repository
git clone https://github.com/kaganhitit11/nids-structured-label-poisoning.git
cd nids-structured-label-poisoning

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Download and Preprocess Datasets

```bash
python -m src.data.loaders --dataset all --download
python -m src.data.preprocessing --dataset all
```

### 2. Generate Poisoned Variants

```bash
# Generate poisoned datasets for all strategies and rates
python -m src.poisoning.generate_all --dataset unsw_nb15 --rates 5 10 20
```

### 3. Train Models

```bash
# Train a single model
python -m src.train --dataset unsw_nb15 --model rf --strategy clean

# Train with poisoned data
python -m src.train --dataset unsw_nb15 --model rf --strategy class_flipping --rate 10
```

### 4. Run Inference and Evaluation

```bash
# Run inference on trained model
python -m src.inference --dataset unsw_nb15 --model rf --strategy class_flipping --rate 10

# Generate evaluation reports
python -m src.evaluation --dataset unsw_nb15
```

### 5. Run Full Experimental Pipeline

```bash
# Run all experiments (5 datasets × 6 strategies × 3 rates × 6 models)
python run_experiments.py --parallel --num_workers 4
```

## Datasets

### UNSW-NB15
- **Source**: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- **Traffic**: Controlled cyber-range traffic (IXIA + bidirectional flows)
- **Attack Categories**: 9 attack types
- **Selection Rationale**: Widely used baseline benchmark

### CIC-IDS2017
- **Source**: https://www.unb.ca/cic/datasets/ids-2017.html
- **Traffic**: 5-day enterprise-trained traffic (Monday → attacks)
- **Attack Categories**: Brute-force, DoS/DDoS, botnet, web, infiltration, heartbleed
- **Selection Rationale**: Realistic enterprise and temporal traffic patterns

### LYCOS-IDS2017
- **Traffic**: CIC-IDS2017 re-extracted and corrected flows (LycosFluid)
- **Selection Rationale**: Mitigates CIC-IDS2017 flow and feature artifacts

### CUPID
- **Traffic**: Small testbed, professional profiling (scripted + humans)
- **Selection Rationale**: Benign vs. attack (binary labels)

### GTCS
- **Traffic**: Weak logs (virtual topology), CICFlowMeter features, benign via Ostinato
- **Selection Rationale**: Recent flow-feature benchmark complementing older datasets

## Poisoning Strategies

### 1. Class-flipping [8]
Flip labels from a target attack class to benign or majority class

### 2. Feature-targeted
Flip labels only for samples matching protocol/port/duration ranges

### 3. Influence-/loss-aware [10]
Train baseline model, flip labels for highest loss or lowest-confidence points (optimally guided by influence estimates)

### 4. Disagreement-based [11]
Train two heterogeneous models, flip labels where predictions disagree most

### 5. Temporal-window [12]
Sort flows by time, flip labels within selected contiguous windows

### 6. Graph-localized [13]
Build a communication graph, flip labels for flows tied to selected hosts/subnets

## Models

1. **Logistic Regression (LR)** - Linear baseline
2. **Random Forest (RF)** - Ensemble baseline
3. **Multi-Layer Perceptron (MLP)** - Deep tabular model
4. **1D-CNN** - Convolutional Neural Network (global feature dependencies)
5. **TabTransformer** - Attention-based architecture for tabular data
6. **Temporal Convolutional Network (TCN)** - For ordered flow sequences with relational structure captured via GNN

## Defense Mechanisms

### 1. Poison-filtering
Flag suspicious training points using model-derived signals (high loss, low confidence, persistent ensemble disagreement)

### 2. Reweighting
Down-weight suspicious samples using a validation-driven or loss-driven weighting scheme

### 3. Composite Suspiciousness
Combined ranking score merging loss, confidence, and disagreement, then applying filtering or reweighting

## Evaluation Metrics

- **Overall Accuracy**
- **Macro-F1 Score**
- **Per-class Precision/Recall/F1**
- **Confusion Matrices**
- **Degradation Curves** vs. poisoning rate

## Timeline

| Task | Dec 22-28 | Dec 29-Jan 4 | Jan 5-11 | Jan 12-18 | Jan 19-26 |
|------|-----------|--------------|----------|-----------|-----------|
| Repo setup, preprocessig | ✓ | | | | |
| Model suite (LR, RF, MLP, 1D-CNN, TabTransformer, TCN, GNN) | Eren | Eren | | | |
| Poisoning (S1-S6) | Hakan | Hakan, Damla | Hakan | | |
| Defenses | | Oğuz, Rana | Oğuz | Oğuz | |
| Baselines + poisoned runs (ρ=5,10,20) | | | Damla, Hakan | Damla, Hakan | |
| Defense runs + ablations | | | | Eren, Oğuz | Eren, Oğuz |
| Results package (CSVs, plots) | | | | Rana | Rana, Damla |
| Report writing | | | | Damla, Hakan | Damla, Eren |
| Final packaging | | | | | Oğuz, Hakan |

## Authors

- Damla Gürgülü
- Eren Yavuz
- Hakan Çapuk
- Oğuz Kağan Hüil
- Rana Asareven

## References

[1] Dataset evaluation guidelines
[2] Structural limitations across NIDS studies
[8] Class-flipping poisoning
[10] Influence-aware poisoning
[11] Disagreement-based poisoning
[12] Temporal-window poisoning
[13] Graph-localized poisoning

## License

MIT License
