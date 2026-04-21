#!/bin/bash
#SBATCH --job-name=tuh_epilepsy_training
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your.email@example.com

# Vega SLURM Job Script for TUH Seizure Model Training
# This script sets up the environment and runs the training pipeline on the Vega cluster

echo "======================================"
echo "Job started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $SLURM_GPUS_ON_NODE"
echo "======================================"

# Load required modules (adjust for your Vega configuration)
module purge
module load CUDA/11.8.0
module load cuDNN/8.6.0-CUDA-11.8.0
module load NCCL/2.16.2-CUDA-11.8.0
module load Python/3.9.6

# Activate conda environment
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate neuron-analysis

# Verify Python and CUDA
echo "Python version:"
python --version
echo "CUDA devices:"
nvidia-smi

# Set environment variables
export CUDA_VISIBLE_DEVICES=0,1,2,3
export MASTER_ADDR=$(hostname)
export MASTER_PORT=29500
export WORLD_SIZE=4
export RANK=0

# Paths (Vega directory structure)
# Assuming you're in: ~/neuron-analysis, ~/tuh-preparer, ~/tuh-training
BASE_DIR="$HOME"
PROJECT_DIR="${BASE_DIR}/neuron-analysis"
DATA_DIR="${BASE_DIR}/tuh-training/tuh_seizure_processed"
OUTPUT_DIR="${BASE_DIR}/tuh-training/outputs/run_${SLURM_JOB_ID}"
CONFIG_FILE="${PROJECT_DIR}/configs/vega_training_config.yaml"

# Create output directories
mkdir -p ${OUTPUT_DIR}/checkpoints
mkdir -p ${OUTPUT_DIR}/logs
mkdir -p ${OUTPUT_DIR}/predictions

# Navigate to project directory
cd ${PROJECT_DIR}

echo "======================================"
echo "Starting data preprocessing check..."
echo "======================================"

# Verify preprocessed data exists
if [ ! -f "${DATA_DIR}/manifest.jsonl" ]; then
    echo "ERROR: Manifest file not found at ${DATA_DIR}/manifest.jsonl"
    echo "Please run data preprocessing first:"
    echo "  python data_preparation/prepare_tuh_seizure.py \\"
    echo "    --input_dir /path/to/raw/tuh_seizure \\"
    echo "    --output_dir ${DATA_DIR}"
    exit 1
fi

# Print dataset statistics
echo "Dataset statistics:"
python -c "
import json
stats = json.load(open('${DATA_DIR}/statistics.json'))
print(f\"Files: {stats['n_files']}\")
print(f\"Patients: {stats['n_patients']}\")
print(f\"Total segments: {stats['total_segments']}\")
print(f\"Seizure: {stats['label_distribution']['seizure']} ({stats['label_distribution_pct']['seizure']:.1f}%)\")
print(f\"Normal: {stats['label_distribution']['normal']} ({stats['label_distribution_pct']['normal']:.1f}%)\")
"

echo "======================================"
echo "Starting model training..."
echo "======================================"

# Run training with distributed data parallel
python -m torch.distributed.launch \
    --nproc_per_node=4 \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    training/train_multimodal_epilepsy.py \
    --text_dir ${BASE_DIR}/tuh-training/epilepsy_clinical_notes \
    --eeg_dir ${DATA_DIR}/segments \
    --config ${CONFIG_FILE} \
    --output_dir ${OUTPUT_DIR} \
    --epochs 50 \
    --batch_size 32 \
    --learning_rate 1e-4 \
    --bert_lr 2e-5 \
    --embedding_dim 256 \
    --fusion attention \
    --checkpoint_dir ${OUTPUT_DIR}/checkpoints \
    --log_dir ${OUTPUT_DIR}/logs \
    --num_workers 8 \
    --mixed_precision \
    --gradient_clip 1.0 \
    --save_every 5 \
    --seed 42

TRAIN_EXIT_CODE=$?

if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo "======================================"
    echo "Training completed successfully!"
    echo "======================================"

    # Run evaluation on test set
    echo "Starting model evaluation..."

    python training/evaluate_model.py \
        --checkpoint ${OUTPUT_DIR}/checkpoints/best_model.pt \
        --test_dir ${BASE_DIR}/tuh-training/tuh_seizure_processed/segments \
        --output_dir ${OUTPUT_DIR}/predictions \
        --batch_size 64 \
        --num_workers 8

    EVAL_EXIT_CODE=$?

    if [ $EVAL_EXIT_CODE -eq 0 ]; then
        echo "Evaluation completed successfully!"
    else
        echo "ERROR: Evaluation failed with exit code $EVAL_EXIT_CODE"
    fi

else
    echo "ERROR: Training failed with exit code $TRAIN_EXIT_CODE"
    exit $TRAIN_EXIT_CODE
fi

# Archive results
echo "======================================"
echo "Archiving results..."
echo "======================================"

cd ${OUTPUT_DIR}
tar -czf results_${SLURM_JOB_ID}.tar.gz checkpoints/ logs/ predictions/

echo "Results archived to: ${OUTPUT_DIR}/results_${SLURM_JOB_ID}.tar.gz"

# Print summary
echo "======================================"
echo "Job Summary"
echo "======================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $SLURM_JOB_START_TIME"
echo "End time: $(date)"
echo "Output directory: ${OUTPUT_DIR}"
echo "======================================"

# Cleanup temporary files if needed
# rm -rf ${OUTPUT_DIR}/tmp

echo "Job completed at: $(date)"
