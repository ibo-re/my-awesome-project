#!/bin/bash
#==============================================================================
# Setup Script for Neuron-Analysis on Vega Supercomputer (EuroHPC)
#==============================================================================
# Usage: bash setup_vega.sh
#==============================================================================

echo "=============================================================="
echo "  Neuron-Analysis - Vega Supercomputer Setup"
echo "=============================================================="

# Step 1: Load required modules
echo ""
echo "[1/4] Loading modules..."
module purge

# Load CUDA (NVHPC includes CUDA and cuDNN)
module load NVHPC-HPCX-CUDA12/24.9

# Load Anaconda
module load Anaconda3/2023.07-2

echo ""
echo "Loaded modules:"
module list

# Step 2: Create conda environment
echo ""
echo "[2/4] Creating conda environment 'neuron'..."

# Initialize conda
eval "$(conda shell.bash hook)"

# Check if environment exists
if conda info --envs 2>/dev/null | grep -q "neuron"; then
    echo "Environment 'neuron' already exists. Removing..."
    conda env remove -n neuron -y
fi

# Create fresh environment
conda create -n neuron python=3.11 -y
conda activate neuron

echo "Done creating environment"

# Step 3: Install PyTorch with CUDA support
echo ""
echo "[3/4] Installing PyTorch with CUDA 12.x support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "Done installing PyTorch"

# Step 4: Install project dependencies
echo ""
echo "[4/4] Installing project dependencies..."

pip install numpy scipy pandas scikit-learn scikit-image matplotlib seaborn tqdm nibabel mne pyedflib pydicom transformers huggingface_hub accelerate datasets pillow opencv-python h5py pyyaml wandb tensorboard tensorflow

echo "Done installing dependencies"

# Verify installation
echo ""
echo "=============================================================="
echo "  Verifying Installation"
echo "=============================================================="

python -c "
import torch
import numpy as np
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'NumPy version: {np.__version__}')
"

echo ""
echo "=============================================================="
echo "  Setup Complete!"
echo "=============================================================="
echo ""
echo "To activate the environment:"
echo "  module load NVHPC-HPCX-CUDA12/24.9 Anaconda3/2023.07-2"
echo "  conda activate neuron"
echo ""
echo "To submit a job:"
echo "  sbatch job_vega.sh"
echo ""
echo "=============================================================="
