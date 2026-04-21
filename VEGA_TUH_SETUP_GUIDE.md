# Vega TUH Dataset Setup Guide

## Directory Structure on Vega

After setup, your Vega home directory will look like this:

```
~/
├── neuron-analysis/          # Project code
├── adni-training/            # Existing ADNI data
├── tuh-preparer/             # TUH raw data (input)
│   └── tuh seizure -train/   # Raw TUH dataset from Lexar
└── tuh-training/             # TUH processed data (output)
    ├── tuh_seizure_processed/  # Preprocessed segments
    ├── reports/                # Analysis reports
    ├── checkpoints/            # Model checkpoints
    ├── outputs/                # Training outputs
    ├── tensorboard_logs/       # TensorBoard logs
    └── predictions/            # Model predictions
```

---

## Step 1: Create Directories on Vega

**On Vega cluster:**

```bash
# SSH to Vega
ssh vega

# Create directory structure
cd ~
mkdir -p tuh-preparer
mkdir -p tuh-training/{reports,checkpoints,outputs,tensorboard_logs,predictions}

# Verify structure
ls -la ~/
```

Expected output:
```
drwxr-xr-x eubaraar eubaraar  adni-training
drwxr-xr-x eubaraar eubaraar  neuron-analysis
drwxr-xr-x eubaraar eubaraar  tuh-preparer
drwxr-xr-x eubaraar eubaraar  tuh-training
```

---

## Step 2: Sync Project Code to Vega

**From your local machine:**

```bash
# Sync neuron-analysis project to Vega
rsync -avz --progress ~/neuron-analysis/ \
    vega:~/neuron-analysis/ \
    --exclude '*.pyc' \
    --exclude '__pycache__' \
    --exclude '.git/objects' \
    --exclude 'venv' \
    --exclude 'node_modules' \
    --exclude 'data/tuh*' \
    --exclude '.vscode'
```

**Estimated time:** ~2-5 minutes (project is ~7.9 GB)

---

## Step 3: Transfer TUH Dataset from Lexar to Vega

### Option A: Direct Transfer (Faster, no compression)

```bash
# From local machine
rsync -avz --progress "/media/ubuntu/Lexar/tuh seizure -train/" \
    vega:~/tuh-preparer/"tuh seizure -train"/
```

**Estimated time:** ~35-45 minutes (25 GB at 100 Mbps)

### Option B: Compress First (Slower transfer, saves bandwidth)

```bash
# On local machine: Compress
cd "/media/ubuntu/Lexar"
tar -czf tuh_seizure_train.tar.gz "tuh seizure -train/"

# Transfer compressed file
rsync -avz --progress tuh_seizure_train.tar.gz vega:~/tuh-preparer/

# On Vega: Extract
ssh vega
cd ~/tuh-preparer
tar -xzf tuh_seizure_train.tar.gz
rm tuh_seizure_train.tar.gz  # Clean up
```

**Estimated time:** Compress (~10 min) + Transfer (~20 min) + Extract (~5 min) = ~35 min

---

## Step 4: Verify Transfer

**On Vega:**

```bash
# Check TUH data is present
ls ~/tuh-preparer/"tuh seizure -train"/ | head

# Check total size
du -sh ~/tuh-preparer/"tuh seizure -train"/

# Count EDF files
find ~/tuh-preparer/"tuh seizure -train"/ -name "*.edf" | wc -l
```

Expected output:
- Size: ~25 GB
- Files: ~1,500-2,000 EDF files

---

## Step 5: Setup Python Environment on Vega

**On Vega:**

```bash
cd ~/neuron-analysis

# Load required modules (adjust for your Vega configuration)
module purge
module load Python/3.9.6
module load CUDA/11.8.0

# Create virtual environment (if not using conda)
python -m venv venv
source venv/bin/activate

# OR activate conda environment
# conda activate neuron-analysis

# Install dependencies
pip install -r requirements.txt

# Verify MNE is installed (needed for EEG processing)
python -c "import mne; print(f'MNE version: {mne.__version__}')"
```

---

## Step 6: Run Preprocessing on Vega

### Test Run (100 files, ~5-10 minutes)

```bash
cd ~/neuron-analysis

# Test preprocessing with 100 files
./scripts/prepare_data_pipeline.sh --test
```

This will create:
- `~/tuh-training/tuh_seizure_test/` (test output)

### Full Preprocessing (~2-4 hours)

```bash
cd ~/neuron-analysis

# Full preprocessing
./scripts/prepare_data_pipeline.sh
```

This will create:
- `~/tuh-training/tuh_seizure_processed/manifest.jsonl`
- `~/tuh-training/tuh_seizure_processed/statistics.json`
- `~/tuh-training/tuh_seizure_processed/segments/` (~50-100 GB)
- `~/tuh-training/reports/tuh_analysis/analysis_report.html`

**Monitor progress:**
```bash
# In another terminal
tail -f ~/neuron-analysis/logs/preprocessing_*.log
```

---

## Step 7: Verify Preprocessing Output

**On Vega:**

```bash
# Check manifest exists
ls -lh ~/tuh-training/tuh_seizure_processed/manifest.jsonl

# Check statistics
cat ~/tuh-training/tuh_seizure_processed/statistics.json | python -m json.tool

# Check segment count
find ~/tuh-training/tuh_seizure_processed/segments/ -name "*.npz" | wc -l

# Check total size
du -sh ~/tuh-training/tuh_seizure_processed/
```

Expected output:
- Manifest: ~10-50 MB
- Segments: 40,000-50,000 NPZ files
- Total size: ~50-100 GB

---

## Step 8: Submit Training Job

**On Vega:**

```bash
cd ~/neuron-analysis

# Submit SLURM job
sbatch scripts/vega_train.sh

# Check job status
squeue -u $USER

# Monitor training logs
tail -f logs/train_*.out

# Monitor errors
tail -f logs/train_*.err
```

---

## Updated Configuration Summary

All paths are now configured for the Vega directory structure:

### [scripts/prepare_data_pipeline.sh](scripts/prepare_data_pipeline.sh)
```bash
INPUT_DIR="../tuh-preparer/tuh seizure -train"
OUTPUT_DIR="../tuh-training/tuh_seizure_processed"
REPORT_DIR="../tuh-training/reports/tuh_analysis"
```

### [scripts/vega_train.sh](scripts/vega_train.sh)
```bash
BASE_DIR="$HOME"
PROJECT_DIR="${BASE_DIR}/neuron-analysis"
DATA_DIR="${BASE_DIR}/tuh-training/tuh_seizure_processed"
OUTPUT_DIR="${BASE_DIR}/tuh-training/outputs/run_${SLURM_JOB_ID}"
```

### [configs/vega_training_config.yaml](configs/vega_training_config.yaml)
```yaml
data:
  manifest_path: "~/tuh-training/tuh_seizure_processed/manifest.jsonl"

training:
  checkpointing:
    save_dir: "~/tuh-training/checkpoints/epilepsy"

logging:
  tensorboard:
    log_dir: "~/tuh-training/tensorboard_logs"

evaluation:
  predictions_path: "~/tuh-training/predictions/test_predictions.csv"
```

---

## Quick Reference Commands

```bash
# 1. Create directories on Vega
ssh vega "mkdir -p tuh-preparer tuh-training/{reports,checkpoints,outputs,tensorboard_logs,predictions}"

# 2. Sync project
rsync -avz ~/neuron-analysis/ vega:~/neuron-analysis/ --exclude 'data' --exclude '.git/objects'

# 3. Transfer TUH data
rsync -avz "/media/ubuntu/Lexar/tuh seizure -train/" vega:~/tuh-preparer/"tuh seizure -train"/

# 4. On Vega: Run preprocessing
ssh vega "cd ~/neuron-analysis && ./scripts/prepare_data_pipeline.sh"

# 5. On Vega: Submit training
ssh vega "cd ~/neuron-analysis && sbatch scripts/vega_train.sh"
```

---

## Disk Space Requirements

| Location | Required Space | Notes |
|----------|---------------|-------|
| `~/tuh-preparer/` | ~25 GB | Raw TUH data |
| `~/tuh-training/tuh_seizure_processed/` | ~50-100 GB | Preprocessed segments |
| `~/tuh-training/checkpoints/` | ~5-10 GB | Model checkpoints |
| `~/tuh-training/outputs/` | ~2-5 GB | Training logs & results |
| **Total** | **~85-140 GB** | |

**Before starting, verify Vega has enough space:**

```bash
ssh vega "df -h ~"
```

---

## Troubleshooting

### Issue: Out of space during preprocessing

**Solution:** Check available space and clean up if needed
```bash
ssh vega "df -h ~"
ssh vega "du -sh ~/tuh-training/*"
```

### Issue: Preprocessing fails with "Out of Memory"

**Solution:** Reduce number of workers
```bash
./scripts/prepare_data_pipeline.sh --workers 2
```

### Issue: Missing Python packages

**Solution:** Install dependencies
```bash
pip install mne numpy pandas torch scikit-learn matplotlib seaborn tqdm
```

### Issue: SLURM job fails to start

**Solution:** Check SLURM queue and resource availability
```bash
squeue -u $USER
sinfo -p gpu
```

---

## Next Steps After Setup

1. **Review preprocessing statistics:**
   ```bash
   cat ~/tuh-training/tuh_seizure_processed/statistics.json
   ```

2. **View analysis report:**
   - Download `~/tuh-training/reports/tuh_analysis/analysis_report.html`
   - Open in web browser

3. **Monitor training:**
   ```bash
   # Check job status
   squeue -u $USER

   # View logs
   tail -f logs/train_*.out

   # View TensorBoard (if enabled)
   tensorboard --logdir ~/tuh-training/tensorboard_logs
   ```

4. **After training completes:**
   ```bash
   # Check results
   ls -lh ~/tuh-training/outputs/run_*/

   # Download trained model
   rsync -avz vega:~/tuh-training/checkpoints/epilepsy/ ./local_checkpoints/
   ```

---

## Contact & Support

For issues or questions:
- Check logs in `~/neuron-analysis/logs/`
- Review [TUH_PREPARATION_SUMMARY.md](TUH_PREPARATION_SUMMARY.md)
- See full documentation in [docs/TUH_DATA_PREPARATION_GUIDE.md](docs/TUH_DATA_PREPARATION_GUIDE.md)

---

**Status:** Ready for Vega deployment
**Last Updated:** 2026-02-15
**Version:** 1.0.0
