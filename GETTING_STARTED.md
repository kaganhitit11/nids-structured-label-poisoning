# Getting Started with NIDS Label Poisoning Research

This guide will walk you through setting up and running your first experiments.

## Prerequisites

- Python 3.8 or higher
- 8GB+ RAM (16GB+ recommended)
- 50GB+ free disk space (for datasets)
- (Optional) NVIDIA GPU with CUDA for deep learning models

## Step-by-Step Setup

### 1. Environment Setup

```bash
# Navigate to project directory
cd /Users/damlagorgulu/Desktop/nids-structured-label-poisoning

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Your First Dataset

We recommend starting with **UNSW-NB15** as it's widely used and well-documented.

#### UNSW-NB15 Download Instructions:

1. Visit: https://research.unsw.edu.au/projects/unsw-nb15-dataset
2. Download the following files:
   - `UNSW-NB15_1.csv`
   - `UNSW-NB15_2.csv`
   - `UNSW-NB15_3.csv`
   - `UNSW-NB15_4.csv`
   - (Optional) `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`

3. Place files in: `data/raw/unsw_nb15/`

```bash
# Create directory
mkdir -p data/raw/unsw_nb15

# Move downloaded files there
# mv ~/Downloads/UNSW-NB15_*.csv data/raw/unsw_nb15/
```

### 3. Preprocess the Dataset

```bash
# Preprocess UNSW-NB15
python -m src.data.preprocessing --dataset unsw_nb15 --input_dir data/raw --output_dir data/processed

# This will create:
# - data/processed/unsw_nb15/X.npy (features)
# - data/processed/unsw_nb15/y.npy (labels)
# - data/processed/unsw_nb15/metadata.json (dataset info)
# - data/processed/unsw_nb15/preprocessor.pkl (fitted preprocessor)
```

**Expected output:**
```
Loading UNSW-NB15 dataset from data/raw/unsw_nb15
Loaded 2,540,044 samples
Preprocessing unsw_nb15 dataset...
After removing rows with >50% missing: 2,540,044
After removing duplicates: 2,218,761
Identified 6 categorical columns
Identified 42 numerical columns
Preprocessing complete. Final shape: (2218761, 48)
Processed data saved to data/processed/unsw_nb15
  - X.npy: (2218761, 48)
  - y.npy: (2218761,)
  - Number of classes: 10
```

### 4. Run Your First Experiment (Quick Test)

```bash
# Run a single quick experiment
python run_experiments.py --quick_test

# This runs:
# - 1 dataset (unsw_nb15)
# - 1 clean baseline
# - 1 poisoning strategy (class_flipping)
# - 1 poison rate (10%)
# - 1 model (Random Forest)
# Total: 2 experiments (~5-10 minutes)
```

**Expected output:**
```
Generated 2 experiment configurations
Starting 2 experiments...
Running experiment 1/2
Running experiment: unsw_nb15_rf_clean
Training rf model...
Experiment unsw_nb15_rf_clean completed successfully
  Accuracy: 0.9234, F1: 0.8756

Running experiment 2/2
Running experiment: unsw_nb15_rf_class_flipping_10pct
Applying ClassFlippingPoisoning with poison_rate=0.1
Flipped 88752 labels from class 4 to class 0
Training rf model...
Experiment unsw_nb15_rf_class_flipping_10pct completed successfully
  Accuracy: 0.8891, F1: 0.8234

EXPERIMENT SUMMARY
Total experiments: 2
Successful: 2
Failed: 0

Overall Performance:
  Mean Accuracy: 0.9063
  Mean F1: 0.8495
```

### 5. Examine Results

```bash
# Results are saved in:
ls results/

# View summary CSV
cat results/all_results_*.csv

# View individual experiment results
cat results/metrics/unsw_nb15_rf_clean_results.json
```

### 6. Run Inference on Trained Model

```bash
# Test the clean baseline model
python -m src.inference \
  --dataset unsw_nb15 \
  --model rf \
  --strategy clean \
  --rate 0.0

# Test a poisoned model
python -m src.inference \
  --dataset unsw_nb15 \
  --model rf \
  --strategy class_flipping \
  --rate 0.10
```

### 7. Generate Poisoned Variants

You can generate poisoned datasets independently:

```bash
# In Python
python3 << EOF
import numpy as np
from src.poisoning import ClassFlippingPoisoning

# Load preprocessed data
X = np.load('data/processed/unsw_nb15/X.npy')
y = np.load('data/processed/unsw_nb15/y.npy')

# Apply poisoning
poisoner = ClassFlippingPoisoning(poison_rate=0.20, random_state=42)
X_poisoned, y_poisoned = poisoner.poison(X, y)

# Save
poisoner.save_poisoned_data(
    X_poisoned, y_poisoned, 
    'data/poisoned/unsw_nb15/class_flipping_20pct'
)
print("Poisoned dataset saved!")
EOF
```

### 8. Explore Different Poisoning Strategies

```python
from src.poisoning import (
    ClassFlippingPoisoning,
    FeatureTargetedPoisoning,
    InfluenceAwarePoisoning,
    DisagreementBasedPoisoning,
    TemporalWindowPoisoning,
    GraphLocalizedPoisoning
)

# Try different strategies
strategies = {
    'class_flipping': ClassFlippingPoisoning(poison_rate=0.1),
    'influence_aware': InfluenceAwarePoisoning(poison_rate=0.1),
    'disagreement': DisagreementBasedPoisoning(poison_rate=0.1),
}

for name, poisoner in strategies.items():
    X_p, y_p = poisoner.poison(X.copy(), y.copy())
    print(f"{name}: flipped {np.sum(y != y_p)} labels")
```

## Next Steps

### Option A: Scale to Full Dataset
```bash
# Run all 6 poisoning strategies with 3 rates
# Uses Random Forest only (~20 experiments, 1-2 hours)
python run_experiments.py --parallel --num_workers 4
```

### Option B: Add More Datasets
```bash
# Download CIC-IDS2017
# ... (follow download instructions in README)

# Preprocess
python -m src.data.preprocessing --dataset cicids2017

# Run experiments on both datasets
python run_experiments.py --parallel --num_workers 4
```

### Option C: Implement Deep Learning Models
Edit `run_experiments.py` to add MLP, CNN implementations using PyTorch.

### Option D: Explore Interactively
```bash
# Launch Jupyter notebook
jupyter notebook notebooks/01_quick_start.py
```

## Common Issues & Solutions

### Issue: "FileNotFoundError: No dataset files found"
**Solution:** Download the dataset files and place them in `data/raw/{dataset_name}/`

### Issue: "MemoryError: Unable to allocate array"
**Solution:** 
- Reduce dataset size by sampling
- Increase system RAM
- Process one dataset at a time

### Issue: "ImportError: No module named 'src'"
**Solution:**
```bash
# Ensure you're in the project root directory
cd /Users/damlagorgulu/Desktop/nids-structured-label-poisoning

# Reinstall in development mode
pip install -e .
```

### Issue: Experiments taking too long
**Solution:**
- Start with `--quick_test`
- Reduce number of estimators in config.yaml (rf: n_estimators: 50)
- Use `--parallel` flag
- Start with smaller datasets (CUPID, GTCS)

## Configuration Tips

Edit `config/config.yaml` to customize:

```yaml
# Reduce poison rates for faster experiments
poisoning:
  rates: [0.10]  # Instead of [0.05, 0.10, 0.20]

# Use fewer trees for faster Random Forest
models:
  rf:
    params:
      n_estimators: 50  # Instead of 100

# Enable quick test mode by default
experiment:
  quick_test:
    enabled: true
```

## Monitoring Progress

```bash
# Watch experiment log in real-time
tail -f experiment.log

# Count completed experiments
ls models/checkpoints/ | wc -l

# Check results summary
tail results/all_results_*.csv
```

## Getting Help

- Check `README.md` for detailed documentation
- Check `IMPLEMENTATION_SUMMARY.md` for project status
- Review `notebooks/01_quick_start.py` for examples
- Open an issue on GitHub for bugs

## What You Should Have Now

After completing this guide, you should have:

✅ Working Python environment with all dependencies  
✅ At least one preprocessed dataset (UNSW-NB15)  
✅ Successfully run 2 experiments (clean + poisoned)  
✅ Generated results files with metrics  
✅ Trained model checkpoints saved  
✅ Understanding of the workflow  

## Timeline Estimate

| Task | Time | Difficulty |
|------|------|------------|
| Environment setup | 10 min | Easy |
| Download UNSW-NB15 | 30 min | Easy |
| Preprocessing | 5-15 min | Easy |
| Quick test | 5-10 min | Easy |
| Full single dataset | 1-2 hours | Medium |
| All 5 datasets | 10-20 hours | Medium |
| Deep learning models | 1-2 days | Hard |
| Defense mechanisms | 2-3 days | Hard |

**Total for baseline results:** 1-2 days  
**Total for complete project:** 1-2 weeks

## Success Criteria

You're ready to move forward when:

1. ✅ `run_experiments.py --quick_test` completes successfully
2. ✅ You see accuracy and F1 scores printed
3. ✅ Results files exist in `results/`
4. ✅ Model checkpoints exist in `models/checkpoints/`
5. ✅ You can load and run inference on a saved model

---

**Ready to start?** Run `./quickstart.sh` or follow the manual steps above!

**Have questions?** Check the README or open an issue.

**Good luck with your research! 🚀**
