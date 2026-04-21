#!/bin/bash
#==============================================================================
# SLURM Job Script for Vega Supercomputer
#==============================================================================
#SBATCH --job-name=neuron-train
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --mem=64G
#SBATCH --account=YOUR_PROJECT_ACCOUNT
#==============================================================================
# Adjust the above parameters based on your needs:
#   --time: Maximum runtime (HH:MM:SS)
#   --gpus: Number of GPUs (1-4 typically)
#   --mem: Memory allocation
#   --partition: gpu, cpu, or other available partitions
#   --account: Your EuroHPC project account
#==============================================================================

echo "=============================================================="
echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "=============================================================="

# Create logs directory if not exists
mkdir -p logs

# Load modules
module purge
module load NVHPC-HPCX-CUDA12/24.9
module load Anaconda3/2023.07-2

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate neuron

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export TF_CPP_MIN_LOG_LEVEL=2

# Print GPU info
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo ""

# Navigate to project directory
cd $SLURM_SUBMIT_DIR

#==============================================================================
# YOUR TRAINING COMMAND HERE
#==============================================================================
# Example 1: Train EEG seizure classifier
# python training/train_eeg_seizure.py --epochs 100 --batch_size 32

# Example 2: Train multimodal model
# python training/train_multimodal.py --config configs/multimodal.yaml

# Example 3: Preprocess data
# python scripts/preprocess_tuh_seizure.py /data/tuh_seizure/v2.0.3

# Default: Pretrained multimodal training (ClinicalBERT + 3D ResNet)
python training/train_multimodal_pretrained.py \
    --text_dir data/diagnostic_text_matched \
    --image_dir ~/adni-training \
    --epochs 50 \
    --batch_size 4 \
    --fusion attention \
    --patience 7

#==============================================================================

echo ""
echo "=============================================================="
echo "Job finished at: $(date)"
echo "=============================================================="
