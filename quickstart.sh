#!/bin/bash

# Quick Start Script for NIDS Structured Label Poisoning Research

echo "========================================="
echo "NIDS Label Poisoning Research Framework"
echo "========================================="
echo ""

# Step 1: Setup
echo "[1/5] Setting up environment..."
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

echo "Activating virtual environment..."
source venv/bin/activate

echo "Installing dependencies..."
pip install -r requirements.txt --quiet

echo "✓ Environment setup complete"
echo ""

# Step 2: Download instructions
echo "[2/5] Dataset download instructions:"
echo ""
echo "Please download the following datasets manually:"
echo ""
echo "1. UNSW-NB15:"
echo "   https://research.unsw.edu.au/projects/unsw-nb15-dataset"
echo "   Place CSV files in: data/raw/unsw_nb15/"
echo ""
echo "2. CIC-IDS2017:"
echo "   https://www.unb.ca/cic/datasets/ids-2017.html"
echo "   Place CSV files in: data/raw/cicids2017/"
echo ""
echo "3. LYCOS-IDS2017:"
echo "   https://www.kaggle.com/datasets/cicdataset/lycos-ids2017"
echo "   Place CSV files in: data/raw/lycos_ids2017/"
echo ""
echo "Press Enter when datasets are downloaded..."
read -p ""

# Step 3: Preprocess datasets
echo "[3/5] Preprocessing datasets..."
python -m src.data.preprocessing --dataset all

if [ $? -eq 0 ]; then
    echo "✓ Preprocessing complete"
else
    echo "✗ Preprocessing failed (this is expected if datasets are not yet downloaded)"
fi
echo ""

# Step 4: Run quick test
echo "[4/5] Running quick test experiment..."
python run_experiments.py --quick_test

if [ $? -eq 0 ]; then
    echo "✓ Quick test complete"
else
    echo "✗ Quick test failed"
fi
echo ""

# Step 5: Instructions for full pipeline
echo "[5/5] Next steps:"
echo ""
echo "To run the full experimental pipeline:"
echo "  python run_experiments.py --parallel --num_workers 4"
echo ""
echo "To run inference on a trained model:"
echo "  python -m src.inference --dataset unsw_nb15 --model rf --strategy clean"
echo ""
echo "To explore the framework interactively:"
echo "  jupyter notebook notebooks/01_quick_start.py"
echo ""
echo "========================================="
echo "Setup complete! Check README.md for more details."
echo "========================================="
