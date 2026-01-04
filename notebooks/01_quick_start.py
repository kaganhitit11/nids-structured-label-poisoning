"""
Quick Start Guide - NIDS Structured Label Poisoning
"""

# %% [markdown]
# # NIDS Structured Label Poisoning - Quick Start
# 
# This notebook demonstrates the basic workflow for the NIDS label poisoning research framework.

# %% [markdown]
# ## 1. Setup and Installation
# 
# First, make sure you have installed all dependencies:
# ```bash
# pip install -r requirements.txt
# ```

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path.cwd().parent / 'src'))

from src.utils import load_config, set_seed, print_class_distribution

# Set random seed for reproducibility
set_seed(42)

# %% [markdown]
# ## 2. Load Configuration

# %%
config = load_config('../config/config.yaml')
print("Available datasets:", list(config['datasets'].keys()))
print("Available models:", list(config['models'].keys()))
print("Poisoning strategies:", config['poisoning']['strategies'])
print("Poison rates:", config['poisoning']['rates'])

# %% [markdown]
# ## 3. Download and Preprocess Datasets
# 
# ### Download Instructions
# 
# Most datasets require manual download. Follow the instructions from:

# %%
from src.data.loaders import get_loader

# Example: UNSW-NB15
unsw_loader = get_loader('unsw_nb15')
unsw_loader.download()  # This will print download instructions

# %% [markdown]
# ### Preprocess Dataset
# 
# Once you have downloaded the raw data, preprocess it:

# %%
# Example preprocessing (uncomment when data is available)
# from src.data.preprocessing import preprocess_dataset
# metadata = preprocess_dataset('unsw_nb15')
# print(metadata)

# %% [markdown]
# ## 4. Apply Poisoning Strategies
# 
# Let's demonstrate each poisoning strategy on synthetic data:

# %%
# Generate synthetic data for demonstration
np.random.seed(42)
X_demo = np.random.randn(1000, 10)
y_demo = np.random.randint(0, 5, 1000)

print("Original data distribution:")
print_class_distribution(y_demo, title="Clean Labels")

# %% [markdown]
# ### 4.1 Class-Flipping Poisoning

# %%
from src.poisoning import ClassFlippingPoisoning

poisoner = ClassFlippingPoisoning(poison_rate=0.1, random_state=42)
X_poisoned, y_poisoned = poisoner.poison(X_demo.copy(), y_demo.copy())

print("\nAfter class-flipping poisoning:")
print_class_distribution(y_poisoned, title="Poisoned Labels (Class-Flipping 10%)")

# %% [markdown]
# ### 4.2 Feature-Targeted Poisoning

# %%
from src.poisoning import FeatureTargetedPoisoning

poisoner = FeatureTargetedPoisoning(
    poison_rate=0.1,
    protocols=[6, 17],  # TCP, UDP
    random_state=42
)
X_poisoned, y_poisoned = poisoner.poison(X_demo.copy(), y_demo.copy())

print("\nAfter feature-targeted poisoning:")
print_class_distribution(y_poisoned, title="Poisoned Labels (Feature-Targeted 10%)")

# %% [markdown]
# ### 4.3 Influence-Aware Poisoning

# %%
from src.poisoning import InfluenceAwarePoisoning

poisoner = InfluenceAwarePoisoning(
    poison_rate=0.1,
    baseline_model_type='rf',
    random_state=42
)
X_poisoned, y_poisoned = poisoner.poison(X_demo.copy(), y_demo.copy())

print("\nAfter influence-aware poisoning:")
print_class_distribution(y_poisoned, title="Poisoned Labels (Influence-Aware 10%)")

# %% [markdown]
# ## 5. Train Models
# 
# Train models on clean and poisoned data:

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Split data
X_train, X_test, y_train_clean, y_test = train_test_split(
    X_demo, y_demo, test_size=0.2, random_state=42
)

# Train on clean data
clf_clean = RandomForestClassifier(n_estimators=100, random_state=42)
clf_clean.fit(X_train, y_train_clean)

y_pred_clean = clf_clean.predict(X_test)
acc_clean = accuracy_score(y_test, y_pred_clean)
f1_clean = f1_score(y_test, y_pred_clean, average='macro')

print(f"\nModel trained on clean data:")
print(f"  Accuracy: {acc_clean:.4f}")
print(f"  Macro-F1: {f1_clean:.4f}")

# Train on poisoned data
poisoner = ClassFlippingPoisoning(poison_rate=0.2, random_state=42)
_, y_train_poisoned = poisoner.poison(X_train.copy(), y_train_clean.copy())

clf_poisoned = RandomForestClassifier(n_estimators=100, random_state=42)
clf_poisoned.fit(X_train, y_train_poisoned)

y_pred_poisoned = clf_poisoned.predict(X_test)
acc_poisoned = accuracy_score(y_test, y_pred_poisoned)
f1_poisoned = f1_score(y_test, y_pred_poisoned, average='macro')

print(f"\nModel trained on poisoned data (20% poison rate):")
print(f"  Accuracy: {acc_poisoned:.4f}")
print(f"  Macro-F1: {f1_poisoned:.4f}")

print(f"\nPerformance degradation:")
print(f"  Accuracy drop: {(acc_clean - acc_poisoned)*100:.2f}%")
print(f"  F1 drop: {(f1_clean - f1_poisoned)*100:.2f}%")

# %% [markdown]
# ## 6. Visualize Results
# 
# Plot degradation curves across poison rates:

# %%
# Simulate experiments at different poison rates
poison_rates = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
accuracies = []
f1_scores = []

for rate in poison_rates:
    if rate == 0:
        y_train_exp = y_train_clean
    else:
        poisoner = ClassFlippingPoisoning(poison_rate=rate, random_state=42)
        _, y_train_exp = poisoner.poison(X_train.copy(), y_train_clean.copy())
    
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_train, y_train_exp)
    
    y_pred = clf.predict(X_test)
    accuracies.append(accuracy_score(y_test, y_pred))
    f1_scores.append(f1_score(y_test, y_pred, average='macro'))

# Plot degradation curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(poison_rates, accuracies, marker='o', linewidth=2, markersize=8)
ax1.set_xlabel('Poison Rate', fontsize=12)
ax1.set_ylabel('Accuracy', fontsize=12)
ax1.set_title('Accuracy vs Poison Rate', fontsize=14)
ax1.grid(True, alpha=0.3)

ax2.plot(poison_rates, f1_scores, marker='o', linewidth=2, color='orange', markersize=8)
ax2.set_xlabel('Poison Rate', fontsize=12)
ax2.set_ylabel('Macro-F1', fontsize=12)
ax2.set_title('Macro-F1 vs Poison Rate', fontsize=14)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../results/plots/degradation_curve_demo.png', dpi=300, bbox_inches='tight')
plt.show()

print("Degradation curve saved to results/plots/degradation_curve_demo.png")

# %% [markdown]
# ## 7. Run Full Experimental Pipeline
# 
# To run the full experimental pipeline:
# 
# ```bash
# # Quick test (1 dataset, 1 strategy, 1 rate, 1 model)
# python run_experiments.py --quick_test
# 
# # Full pipeline (may take hours)
# python run_experiments.py --parallel --num_workers 4
# ```

# %% [markdown]
# ## 8. Analyze Results
# 
# Load and analyze experimental results:

# %%
# Example: Load results from a completed experiment
# results_file = '../results/all_results_TIMESTAMP.csv'
# 
# if Path(results_file).exists():
#     df_results = pd.read_csv(results_file)
#     
#     # Filter successful experiments
#     df_success = df_results[df_results['status'] == 'success']
#     
#     # Compare clean vs poisoned
#     df_clean = df_success[df_success['strategy'] == 'clean']
#     df_poisoned = df_success[df_success['strategy'] != 'clean']
#     
#     print(f"Clean baseline - Mean F1: {df_clean['f1_macro'].mean():.4f}")
#     print(f"Poisoned variants - Mean F1: {df_poisoned['f1_macro'].mean():.4f}")
#     
#     # Group by strategy
#     strategy_performance = df_poisoned.groupby('strategy')['f1_macro'].mean().sort_values()
#     print("\nF1 scores by poisoning strategy:")
#     print(strategy_performance)

# %% [markdown]
# ## Next Steps
# 
# 1. Download real NIDS datasets (UNSW-NB15, CIC-IDS2017, etc.)
# 2. Preprocess datasets using `src/data/preprocessing.py`
# 3. Run experiments using `run_experiments.py`
# 4. Analyze results and generate publication-ready plots
# 5. Implement defense mechanisms in `src/defenses/`
# 6. Evaluate defenses against poisoning attacks
