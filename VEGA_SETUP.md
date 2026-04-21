# Neuron-Analysis: Vega Supercomputer Setup Guide

## Overview

This guide explains how to set up and run the Neuron-Analysis project on the **Vega** supercomputer (EuroHPC, Slovenia).

---

## Quick Start

```bash
# 1. Transfer project to Vega
scp -r neuron-analysis/ username@vega.izum.si:~/

# 2. SSH into Vega
ssh username@vega.izum.si

# 3. Run setup script
cd neuron-analysis
bash setup_vega.sh

# 4. Submit a job
sbatch job_vega.sh
```

---

## Step-by-Step Guide

### 1. Transfer Project Files

**Option A: Using SCP**
```bash
# From your local machine
scp -r /home/ubuntu/neuron-analysis username@vega.izum.si:~/
```
''' important thing on vega
You need to fix the line endings first before running the script. The chmod +x command only makes it executable, but doesn't fix the Windows line ending problem. Run this command on Vega:
sed -i 's/\r$//' prepare_data_pipeline.sh
Python/3.9.6-GCCcore-11.2.0
Then run the script:
./prepare_data_pipeline.sh 
'''

**Option B: Using rsync with exclude file (recommended)**
```bash
cd /home/ubuntu/neuron-analysis
rsync -avz --progress --exclude-from='.rsyncignore' \
    ./ eubaraar@login.vega.izum.si:~/neuron-analysis/
```

This excludes: `node_modules`, `.next`, `__pycache__`, `.git`, `logs/`, etc. (data files are **included**)

**Option C: Using Git**
```bash
# On Vega
git clone https://github.com/your-repo/neuron-analysis.git
```

### 2. Connect to Vega

```bash
ssh username@vega.izum.si

# Or with port forwarding for Jupyter
ssh -L 8888:localhost:8888 username@vega.izum.si
```

### 3. Load Required Modules

Vega uses Lmod for software management:

```bash
# List available modules
module avail

# Load required modules
module load CUDA/12.1.1
module load cuDNN/8.9.2.26-CUDA-12.1.1
module load Python/3.11.3-GCCcore-12.3.0
module load Anaconda3/2023.09-0
```

### 4. Create Conda Environment

```bash
# Create environment
conda create -n neuron python=3.11 -y

# Activate
source activate neuron
```

### 5. Install Dependencies

**Option A: Using setup script (recommended)**
```bash
bash setup_vega.sh
```

**Option B: Manual installation**
```bash
# PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# TensorFlow
pip install tensorflow[and-cuda]

# Other dependencies
pip install -r requirements_minimal.txt
```

### 6. Verify Installation

```bash
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')
"
```

---

## Running Jobs on Vega

### Interactive Session (for testing)

```bash
# Request interactive GPU node
srun --partition=gpu --gpus=1 --time=01:00:00 --pty bash

# Then run your code
source activate neuron
python training/train_eeg_seizure.py
```

### Batch Job Submission

Edit `job_vega.sh` with your training command, then:

```bash
sbatch job_vega.sh
```

### Monitor Jobs

```bash
# Check job status
squeue -u $USER

# Check job details
scontrol show job <JOB_ID>

# Cancel a job
scancel <JOB_ID>

# View output
tail -f logs/job_<JOB_ID>.out
```

---

## Data Transfer

### Transfer Dataset to Vega

```bash
# For large datasets, use rsync
rsync -avz --progress /path/to/data/ username@vega.izum.si:~/neuron-analysis/data/
```

### Use Vega's Storage

Vega has different storage areas:

| Location | Purpose | Quota |
|----------|---------|-------|
| `$HOME` | Code, small files | ~50 GB |
| `$SCRATCH` | Large datasets, temp | High capacity |
| `/ceph/` | Shared project data | Project-based |

```bash
# Move large data to scratch
mv data/large_dataset $SCRATCH/

# Create symlink
ln -s $SCRATCH/large_dataset data/large_dataset
```

---

## Sample Job Scripts

### Training Job

```bash
#!/bin/bash
#SBATCH --job-name=train-seizure
#SBATCH --output=logs/%j.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --mem=64G

module load CUDA/12.1.1 Anaconda3/2023.09-0
source activate neuron

python training/train_eeg_seizure.py \
    --epochs 100 \
    --batch_size 32 \
    --learning_rate 0.001
```

### Multi-GPU Training

```bash
#!/bin/bash
#SBATCH --job-name=multi-gpu
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --partition=gpu

module load CUDA/12.1.1 Anaconda3/2023.09-0
source activate neuron

# PyTorch DDP
torchrun --nproc_per_node=4 training/train_distributed.py
```

### Preprocessing Job (CPU)

```bash
#!/bin/bash
#SBATCH --job-name=preprocess
#SBATCH --output=logs/%j.out
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --partition=cpu

module load Python/3.11.3-GCCcore-12.3.0 Anaconda3/2023.09-0
source activate neuron

python scripts/preprocess_tuh_seizure.py /data/tuh_seizure/v2.0.3
```

---

## Troubleshooting

### Module not found
```bash
# Search for module
module spider cuda
module spider python

# Load specific version
module load CUDA/12.1.1
```

### CUDA out of memory
```bash
# Reduce batch size in your script
# Or request more GPUs
#SBATCH --gpus=2
```

### Job pending too long
```bash
# Check queue status
squeue -p gpu

# Try different partition
#SBATCH --partition=gpu-short
```

### Environment issues
```bash
# Recreate environment
conda env remove -n neuron
conda create -n neuron python=3.11 -y
source activate neuron
pip install -r requirements_minimal.txt
```

---

## File Structure on Vega

```
~/neuron-analysis/
├── setup_vega.sh          # Setup script
├── job_vega.sh            # SLURM job template
├── requirements_minimal.txt
├── training/              # Training scripts
├── models/                # Model definitions
├── scripts/               # Preprocessing scripts
├── data/                  # Data (or symlink to $SCRATCH)
└── logs/                  # Job output logs
```

---

## Useful Commands

```bash
# Check GPU availability
nvidia-smi

# Check disk quota
quota -s

# Check scratch space
df -h $SCRATCH

# Job accounting
sacct -u $USER --starttime=2024-01-01

# Load all common modules at once
module load CUDA/12.1.1 cuDNN/8.9.2.26-CUDA-12.1.1 Anaconda3/2023.09-0
```

---

## Contact & Resources

- **Vega Documentation**: https://doc.vega.izum.si/
- **SLURM Guide**: https://slurm.schedmd.com/documentation.html
- **EuroHPC Support**: support@izum.si

---

## Files Created

| File | Purpose |
|------|---------|
| `setup_vega.sh` | Automated setup script |
| `job_vega.sh` | SLURM job submission template |
| `requirements_minimal.txt` | Core Python dependencies |
| `.rsyncignore` | Exclude list for rsync (node_modules, data, etc.) |
| `environment.yml` | Full conda environment export |
| `requirements.txt` | Full pip requirements |


scp -r eubaraar@vega.izum.si:~/neuron-analysis/models/checkpoints/multimodal /home/ubuntu/neuron-analysis/models/checkpoints/


# Copy TUH data FROM local Lexar TO Vega
rsync -avz --progress "/media/ubuntu/Lexar/tuh seizure -train/" \
    eubaraar@login.vega.izum.si:~/tuh-preparer/"tuh seizure -train"/

# Alternative with scp (less recommended):
# scp -r "/media/ubuntu/Lexar/tuh seizure -train/" eubaraar@login.vega.izum.si:~/tuh-preparer/

scp -r "/neuron-analysis/" eubaraar@login.vega.izum.si:~/neuron-analysis/

# important command should always remmmeber
srun --partition=gpu --gres=gpu:4 --mem=128G --time=48:00:00 --pty bash


python training/train_tuh_eeg.py \
    --manifest ~/tuh-training/tuh_seizure_processed/manifest.jsonl \
    --epochs 20 \
    --batch_size 32 \
    --learning_rate 1e-4 \
    --balance_train \
    --checkpoint_dir ~/tuh-training/checkpoints/tuh_eeg \
    --num_workers 4 \
    --mixed_precision \
    --pin_memory