# TUH Seizure Dataset - Quick Start Guide

## 🚀 One-Line Start

```bash
# Test mode (100 files, ~5-10 minutes)
./scripts/prepare_data_pipeline.sh --test

# Full preprocessing (~2-4 hours with 8 workers)
./scripts/prepare_data_pipeline.sh
```

## 📋 Prerequisites

```bash
# Install dependencies
pip install mne numpy pandas torch scikit-learn matplotlib seaborn tqdm

# Verify data location
ls "/media/ubuntu/Lexar/tuh seizure -train/" | head
```

## 🔧 Step-by-Step (Manual)

### 1. Preprocess Data (2-4 hours)

```bash
python data_preparation/prepare_tuh_seizure.py \
    --input_dir "/media/ubuntu/Lexar/tuh seizure -train" \
    --output_dir data/tuh_seizure_processed \
    --workers 8
```

### 2. Analyze & Validate (5-10 minutes)

```bash
python data_preparation/analyze_tuh_dataset.py \
    --manifest data/tuh_seizure_processed/manifest.jsonl \
    --output reports/tuh_analysis.html
```

### 3. Test DataLoader (1 minute)

```bash
python data_preparation/tuh_seizure_dataset.py \
    --manifest data/tuh_seizure_processed/manifest.jsonl \
    --batch_size 8
```

## 📊 Check Results

```bash
# View statistics
cat data/tuh_seizure_processed/statistics.json | python -m json.tool

# View analysis report
open reports/tuh_analysis.html  # or use your browser
```

## 🎯 Train Model (Local Testing)

```bash
# EEG-only training (recommended - no clinical text needed)
python training/train_tuh_eeg.py \
    --manifest data/tuh_seizure_processed/manifest.jsonl \
    --epochs 50 \
    --batch_size 32

# Quick test (5 epochs)
python training/train_tuh_eeg.py \
    --manifest data/tuh_seizure_processed/manifest.jsonl \
    --epochs 5 \
    --batch_size 8
```

**Note**: The TUH dataset does not include clinical notes, so we use EEG-only training.
For multimodal training (text + EEG), you would need clinical notes separately.

## ☁️ Deploy to Vega

### 1. Transfer Data

```bash
cd data
tar -czf tuh_seizure_processed.tar.gz tuh_seizure_processed/
rsync -avz tuh_seizure_processed.tar.gz user@vega:/path/to/data/
```

### 2. Update Configs

Edit `configs/vega_training_config.yaml`:
```yaml
data:
  manifest_path: "/vega/path/to/tuh_seizure_processed/manifest.jsonl"
```

Edit `scripts/vega_train.sh`:
```bash
PROJECT_DIR="/vega/path/to/neuron-analysis"
DATA_DIR="/vega/path/to/tuh_seizure_processed"
```

### 3. Submit Job

```bash
# On Vega
sbatch scripts/vega_train.sh

# Monitor
squeue -u $USER
tail -f logs/train_*.out
```

## 🐛 Common Issues

**Out of Memory?**
```bash
./scripts/prepare_data_pipeline.sh --workers 2
```

**Test First?**
```bash
./scripts/prepare_data_pipeline.sh --test
```

**CUDA OOM during training?**
```yaml
# In vega_training_config.yaml
data:
  batch_size: 16  # or 8
```

## 📚 Full Documentation

- **Complete Guide**: [docs/TUH_DATA_PREPARATION_GUIDE.md](docs/TUH_DATA_PREPARATION_GUIDE.md)
- **Summary**: [TUH_PREPARATION_SUMMARY.md](TUH_PREPARATION_SUMMARY.md)

## ✅ Validation Checklist

- [ ] Preprocessing completed successfully
- [ ] manifest.jsonl exists
- [ ] statistics.json shows reasonable numbers
- [ ] Analysis report generated
- [ ] Dataset loader test passes
- [ ] Vega configs updated (if deploying)

## 🆘 Help

```bash
# Pipeline help
./scripts/prepare_data_pipeline.sh --help

# Preprocessing help
python data_preparation/prepare_tuh_seizure.py --help

# Analysis help
python data_preparation/analyze_tuh_dataset.py --help
```

---

**Quick Links**:
- [Full Documentation](docs/TUH_DATA_PREPARATION_GUIDE.md)
- [Implementation Summary](TUH_PREPARATION_SUMMARY.md)
