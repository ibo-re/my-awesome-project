# Medical AI Model Training

Complete training infrastructure for the neuron-analysis medical AI agents.

## Overview

This directory contains everything needed to train the ML models used by the agents:

1. **UNet3D** - Brain MRI segmentation model (ImagingAgent)
2. **BioGPT** - Clinical diagnostic text model (DiagnosticAgent)

## Quick Start

### Test with Synthetic Data (5 minutes)

```bash
# Run the quick start script
./quick_start_training.sh
```

This will:
1. Generate synthetic training data
2. Let you choose which model to train
3. Train the model with a few epochs
4. Save checkpoints

### Train with Real Data

See [../data/DATA_COLLECTION_GUIDE.md](../data/DATA_COLLECTION_GUIDE.md) for detailed instructions on collecting real medical datasets.

---

## File Structure

```
training/
├── README.md                     # This file
├── train_unet3d.py               # UNet3D training script
├── train_biogpt.py               # BioGPT training script
├── data_loaders.py               # Dataset classes
├── utils.py                      # Training utilities
├── generate_synthetic_data.py    # Synthetic data generator
└── preprocessing/                # Data preprocessing scripts
    ├── convert_dicom_to_nifti.py
    ├── validate_mri_data.py
    └── anonymize_clinical_text.py
```

---

## Training UNet3D (MRI Segmentation)

### Data Requirements

```
data/mri_segmentation/
├── train/
│   ├── images/          # NIfTI files (.nii.gz)
│   └── masks/           # Segmentation masks
├── val/
└── test/
```

**Mask labels:**
- 0: Background
- 1: Hippocampus
- 2: Cortex
- 3: Ventricles

### Training Command

```bash
python training/train_unet3d.py \
    --data_dir data/mri_segmentation \
    --checkpoint_dir models/checkpoints/imaging \
    --epochs 100 \
    --batch_size 4 \
    --learning_rate 0.0001
```

### Configuration File (Recommended)

Create `configs/unet3d_config.yaml`:

```yaml
# Data
data_dir: data/mri_segmentation
checkpoint_dir: models/checkpoints/imaging
log_dir: logs/training

# Model
num_classes: 4

# Training
epochs: 100
batch_size: 4
learning_rate: 0.0001
weight_decay: 0.00001
grad_clip: 1.0

# Loss
dice_weight: 0.5
ce_weight: 0.5

# Optimization
early_stopping_patience: 15
early_stopping_delta: 0.001

# System
num_workers: 4
seed: 42
device: cuda  # or 'cpu'
experiment_name: unet3d_brain_segmentation
```

Then train with:

```bash
python training/train_unet3d.py --config configs/unet3d_config.yaml
```

### Monitoring Training

```bash
# Start TensorBoard
tensorboard --logdir logs/training/

# View at http://localhost:6006
```

### Expected Results

- **Dice Score**: 0.85-0.92 (per class average)
- **Training Time**: 2-6 hours (depends on dataset size and GPU)
- **GPU Memory**: ~8-12 GB

---

## Training BioGPT (Diagnostic Text)

### Data Requirements

```
data/diagnostic_text/
├── train.jsonl
├── val.jsonl
└── test.jsonl
```

**JSONL format:**
```json
{
  "patient_info": {"age": 45, "gender": "M"},
  "symptoms": ["headache", "dizziness"],
  "lab_results": {"bp": "140/90"},
  "diagnosis": {
    "primary": "Migraine",
    "reasoning": "..."
  }
}
```

### Training Command

```bash
python training/train_biogpt.py \
    --data_dir data/diagnostic_text \
    --checkpoint_dir models/checkpoints/diagnostic \
    --epochs 20 \
    --batch_size 8 \
    --learning_rate 0.00001
```

### Configuration File (Recommended)

Create `configs/biogpt_config.yaml`:

```yaml
# Data
data_dir: data/diagnostic_text
checkpoint_dir: models/checkpoints/diagnostic
log_dir: logs/training

# Training
epochs: 20
batch_size: 8
learning_rate: 0.00001
weight_decay: 0.01
grad_clip: 1.0
gradient_accumulation_steps: 2
warmup_ratio: 0.1

# Model
tokenizer: microsoft/biogpt  # or 'gpt2'

# System
num_workers: 4
seed: 42
device: cuda
use_amp: true  # Mixed precision training
experiment_name: biogpt_diagnostic
```

Then train with:

```bash
python training/train_biogpt.py --config configs/biogpt_config.yaml
```

### Expected Results

- **Perplexity**: 15-30 (lower is better)
- **Training Time**: 4-12 hours (depends on dataset size)
- **GPU Memory**: ~10-16 GB

---

## Generate Synthetic Data

For testing or initial development:

### MRI Data Only

```bash
python training/generate_synthetic_data.py \
    --mri \
    --num_mri_train 100 \
    --num_mri_val 20 \
    --num_mri_test 20
```

### Clinical Text Only

```bash
python training/generate_synthetic_data.py \
    --clinical \
    --num_clinical_train 1000 \
    --num_clinical_val 200 \
    --num_clinical_test 200
```

### Both Datasets

```bash
python training/generate_synthetic_data.py --all
```

---

## Resume Training

If training was interrupted:

```bash
# Resume UNet3D
python training/train_unet3d.py \
    --resume_checkpoint models/checkpoints/imaging/checkpoint_epoch_50.pt \
    --config configs/unet3d_config.yaml

# Resume BioGPT
python training/train_biogpt.py \
    --resume_checkpoint models/checkpoints/diagnostic/checkpoint_epoch_10.pt \
    --config configs/biogpt_config.yaml
```

---

## Using Trained Models

### Load Checkpoint in Agent

```python
from models import load_checkpoint
from pathlib import Path

# Load trained UNet3D
model = load_checkpoint(
    name='unet3d-epilepsy',
    checkpoint_path=Path('models/checkpoints/imaging/best_model.pt')
)

# Use in ImagingAgent
from agents.imaging.agent import ImagingAgent

agent = ImagingAgent(config={})
agent.segmentation.model = model  # Replace with trained model
```

### Inference Example

```python
import torch
import nibabel as nib

# Load MRI scan
mri = nib.load('scan.nii.gz').get_fdata()
mri_tensor = torch.from_numpy(mri).unsqueeze(0).unsqueeze(0).float()

# Run inference
model.eval()
with torch.no_grad():
    segmentation = model(mri_tensor)
    predicted_mask = segmentation.argmax(dim=1)
```

---

## Hyperparameter Tuning

### UNet3D

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| learning_rate | 1e-5 to 1e-3 | 1e-4 | Initial learning rate |
| batch_size | 2-8 | 4 | Depends on GPU memory |
| dice_weight | 0.3-0.7 | 0.5 | Weight for Dice loss |
| grad_clip | 0.5-2.0 | 1.0 | Gradient clipping |

### BioGPT

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| learning_rate | 1e-6 to 1e-4 | 1e-5 | Initial learning rate |
| batch_size | 4-16 | 8 | Depends on sequence length |
| warmup_ratio | 0.05-0.15 | 0.1 | LR warmup steps ratio |
| gradient_accumulation_steps | 1-8 | 1 | Accumulate gradients |

---

## Performance Optimization

### Reduce Memory Usage

```bash
# UNet3D: Smaller batch size
python training/train_unet3d.py --batch_size 2

# BioGPT: Gradient accumulation
python training/train_biogpt.py \
    --batch_size 4 \
    --gradient_accumulation_steps 4
```

### Speed Up Training

```bash
# Use mixed precision (requires GPU)
python training/train_biogpt.py --use_amp

# More data loading workers
python training/train_unet3d.py --num_workers 8

# Cache data in memory (if you have enough RAM)
# Modify data_loaders.py: cache_data=True
```

---

## Troubleshooting

### Out of Memory (OOM)

```bash
# Reduce batch size
--batch_size 2

# Enable gradient accumulation
--gradient_accumulation_steps 4

# Use CPU (slower)
--device cpu
```

### Slow Data Loading

```bash
# Increase workers
--num_workers 8

# Preprocess and cache data
python training/preprocessing/cache_preprocessed_data.py
```

### Training Not Converging

- Check learning rate (try reducing by 10x)
- Verify data quality and labels
- Increase batch size
- Add more training data

### NaN Loss

- Reduce learning rate
- Enable gradient clipping
- Check for corrupted data samples

---

## Data Collection

See [../data/DATA_COLLECTION_GUIDE.md](../data/DATA_COLLECTION_GUIDE.md) for:

- Recommended public datasets
- Data format specifications
- Preprocessing instructions
- Ethics and compliance guidelines

---

## Evaluation

After training, evaluate your models:

```bash
# Evaluate UNet3D
python training/evaluate_unet3d.py \
    --checkpoint models/checkpoints/imaging/best_model.pt \
    --test_data data/mri_segmentation/test/

# Evaluate BioGPT
python training/evaluate_biogpt.py \
    --checkpoint models/checkpoints/diagnostic/best_model.pt \
    --test_data data/diagnostic_text/test.jsonl
```

---

## Best Practices

1. **Always use validation set** - Don't train on your test data
2. **Monitor metrics** - Use TensorBoard to watch training
3. **Save checkpoints** - Training can be interrupted
4. **Version your data** - Track which data version trained each model
5. **Document experiments** - Keep notes on what works
6. **Start small** - Test with synthetic data first
7. **Use real data** - Synthetic data is for testing only

---

## Next Steps

1. ✅ Generate synthetic data for testing
2. ✅ Run quick start to verify setup
3. 📥 Collect real medical datasets
4. 🚀 Train models on real data
5. 📊 Evaluate model performance
6. 🔧 Deploy models to agents
7. 🧪 Test agents end-to-end

---

## Support

- **Documentation**: See [../data/DATA_COLLECTION_GUIDE.md](../data/DATA_COLLECTION_GUIDE.md)
- **Issues**: Check logs in `logs/training/`
- **Model Registry**: See [../models/README.md](../models/README.md)

---

## License

Medical AI training code for research and educational purposes.
Ensure compliance with data usage agreements for medical datasets.
