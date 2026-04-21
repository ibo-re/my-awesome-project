# Medical AI Training Data Collection Guide

This guide provides detailed instructions on collecting and preparing training data for the neuron-analysis medical AI agents.

## Overview

We need four types of datasets:
1. **MRI Brain Segmentation Data** - for ImagingAgent (UNet3D model)
2. **Clinical Diagnostic Text Data** - for DiagnosticAgent (BioGPT model)
3. **EEG Seizure Detection Data** - for EEGAgent (CNN-Transformer model)
4. **EEG Anomaly Detection Data** - for EEGAgent (VAE model)

---

## 1. MRI Segmentation Data

### Required Data Format

```
data/mri_segmentation/
├── train/
│   ├── images/          # MRI scans in NIfTI format
│   │   ├── sub-001_T1w.nii.gz
│   │   ├── sub-002_T1w.nii.gz
│   │   └── ...
│   └── masks/           # Segmentation masks (multi-class)
│       ├── sub-001_mask.nii.gz
│       ├── sub-002_mask.nii.gz
│       └── ...
├── val/                 # Same structure as train/
└── test/                # Same structure as train/
```

### Mask Label Values

- **0**: Background
- **1**: Hippocampus
- **2**: Cortex (gray matter)
- **3**: Ventricles (CSF)

### Recommended Datasets

#### A. OASIS (Open Access Series of Imaging Studies)
- **URL**: https://www.oasis-brains.org/
- **Access**: Free registration required
- **Content**: ~1000 T1-weighted MRI scans with segmentations
- **Format**: NIfTI (.nii.gz)
- **License**: Open access

**How to download:**
```bash
# 1. Register at https://www.oasis-brains.org/
# 2. Download OASIS-1 or OASIS-3 dataset
# 3. Extract to data/mri_segmentation/raw/
```

#### B. ADNI (Alzheimer's Disease Neuroimaging Initiative)
- **URL**: https://adni.loni.usc.edu/
- **Access**: Application required (research use)
- **Content**: 2000+ MRI scans with hippocampal segmentations
- **Format**: DICOM or NIfTI
- **License**: Research agreement required

**How to apply:**
1. Create account at https://adni.loni.usc.edu/
2. Complete Data Use Agreement
3. Download via LONI IDA portal

#### C. HarP (Harmonized Hippocampal Protocol)
- **URL**: https://www.hippocampal-protocol.net/
- **Access**: Free
- **Content**: Gold-standard hippocampal segmentations
- **Format**: NIfTI
- **Best for**: Hippocampal segmentation training

#### D. FreeSurfer Segmentation (Generate Your Own)
If you have raw MRI data without masks:

```bash
# Install FreeSurfer: https://surfer.nmr.mgh.harvard.edu/
# Process MRI to generate segmentations
recon-all -i input.nii.gz -s subject_001 -all

# Convert FreeSurfer output to training masks
python scripts/convert_freesurfer_to_masks.py \
    --subjects_dir $SUBJECTS_DIR \
    --output_dir data/mri_segmentation/train/masks/
```

### Data Preprocessing Steps

After downloading, run preprocessing:

```bash
# Convert DICOM to NIfTI (if needed)
python training/preprocessing/convert_dicom_to_nifti.py \
    --input_dir data/mri_segmentation/raw/dicom/ \
    --output_dir data/mri_segmentation/train/images/

# Validate data integrity
python training/preprocessing/validate_mri_data.py \
    --data_dir data/mri_segmentation/

# Split into train/val/test (80/10/10)
python training/preprocessing/split_dataset.py \
    --input_dir data/mri_segmentation/raw/ \
    --output_dir data/mri_segmentation/ \
    --train_ratio 0.8 \
    --val_ratio 0.1 \
    --test_ratio 0.1
```

### Minimum Dataset Size

- **Recommended**: 500+ training samples
- **Minimum**: 200 training samples
- **Validation**: 50+ samples
- **Test**: 50+ samples

---

## 2. Clinical Diagnostic Text Data

### Required Data Format

```
data/diagnostic_text/
├── train.jsonl
├── val.jsonl
└── test.jsonl
```

### JSONL Format Specification

Each line is a JSON object with this structure:

```json
{
  "patient_id": "P001",
  "patient_info": {
    "age": 45,
    "gender": "M",
    "medical_history": ["hypertension", "type 2 diabetes"]
  },
  "symptoms": [
    "severe headache for 3 days",
    "dizziness",
    "brief loss of consciousness",
    "numbness in left arm"
  ],
  "lab_results": {
    "blood_pressure": "160/95 mmHg",
    "glucose": "145 mg/dL",
    "cholesterol": "240 mg/dL"
  },
  "imaging_notes": "MRI shows small infarct in right MCA territory",
  "diagnosis": {
    "primary": "Acute Ischemic Stroke (Right MCA territory)",
    "differential": [
      "Transient Ischemic Attack",
      "Migraine with aura"
    ],
    "icd_codes": ["I63.9", "I67.9"],
    "confidence": 0.92,
    "reasoning": "Patient presents with acute focal neurological deficits consistent with vascular distribution. MRI confirms acute infarction. Risk factors include hypertension and diabetes."
  },
  "treatment_plan": "IV thrombolysis within therapeutic window, aspirin, statin therapy, blood pressure management",
  "follow_up": "Neurology clinic in 2 weeks, repeat MRI in 3 months"
}
```

### Recommended Datasets

#### A. MIMIC-III (Medical Information Mart for Intensive Care)
- **URL**: https://physionet.org/content/mimiciii/
- **Access**: Complete CITI training course + application
- **Content**: 40,000+ ICU patient records with clinical notes
- **Format**: CSV, text files
- **License**: PhysioNet Credentialed Health Data License

**How to access:**
1. Register at https://physionet.org/
2. Complete CITI "Data or Specimens Only Research" course
3. Submit access request with research purpose
4. Download dataset (requires signing Data Use Agreement)

**Extract clinical notes:**
```bash
python training/preprocessing/extract_mimic_notes.py \
    --mimic_dir /path/to/mimic-iii/ \
    --output_dir data/diagnostic_text/raw/
```

#### B. PMC-Patients (PubMed Central Case Reports)
- **URL**: https://github.com/zhao-zy15/PMC-Patients
- **Access**: Open source
- **Content**: 167,000+ patient case reports from medical literature
- **Format**: JSON
- **License**: Various (check individual papers)

**How to download:**
```bash
git clone https://github.com/zhao-zy15/PMC-Patients.git
python training/preprocessing/convert_pmc_to_training.py \
    --input_dir PMC-Patients/data/ \
    --output_dir data/diagnostic_text/
```

#### C. MedQA / MedMCQA
- **MedQA URL**: https://github.com/jind11/MedQA
- **MedMCQA URL**: https://medmcqa.github.io/
- **Access**: Open source
- **Content**: Medical question-answering datasets
- **Format**: JSON
- **Best for**: Pretraining and medical reasoning

#### D. Create Synthetic Data (For Initial Testing)
```bash
# Generate synthetic clinical cases for testing
python training/preprocessing/generate_synthetic_clinical_data.py \
    --output_dir data/diagnostic_text/ \
    --num_samples 100
```

### Data Preprocessing Steps

```bash
# 1. Convert to standardized JSONL format
python training/preprocessing/standardize_clinical_text.py \
    --input_dir data/diagnostic_text/raw/ \
    --output_dir data/diagnostic_text/

# 2. Clean and anonymize data (remove PHI)
python training/preprocessing/anonymize_clinical_text.py \
    --input_file data/diagnostic_text/train.jsonl \
    --output_file data/diagnostic_text/train_clean.jsonl

# 3. Validate data format
python training/preprocessing/validate_clinical_data.py \
    --data_file data/diagnostic_text/train.jsonl

# 4. Create tokenized cache (speeds up training)
python training/preprocessing/tokenize_clinical_data.py \
    --data_file data/diagnostic_text/train.jsonl \
    --output_dir data/diagnostic_text/tokenized/
```

### Minimum Dataset Size

- **Recommended**: 10,000+ training samples
- **Minimum**: 1,000 training samples
- **Validation**: 500+ samples
- **Test**: 500+ samples

---

## 3. EEG Data for Seizure Detection and Anomaly Detection

### Required Data Format

```
data/eeg/
├── seizure/                 # For CNN-Transformer (seizure detection)
│   ├── train/
│   │   ├── sample_0001.npy           # Shape: (21, 256) - 21 channels, 256 time points
│   │   ├── sample_0001_label.npy     # Label: 0=interictal, 1=preictal, 2=ictal
│   │   └── ...
│   ├── val/
│   └── test/
└── normal/                  # For VAE (anomaly detection)
    ├── train/
    │   ├── sample_0001_normal.npy    # Shape: (21, 256) - normal EEG only
    │   └── ...
    ├── val/
    └── test/
```

### EEG Data Specifications

- **Channels**: 21 (standard 10-20 electrode system)
- **Sampling Rate**: 256 Hz
- **Segment Duration**: 1 second (256 samples)
- **Format**: NumPy arrays (.npy files)
- **Data Type**: float32

### Seizure Classes

For seizure detection (CNN-Transformer):
- **0: Interictal** - Normal/between seizures (baseline)
- **1: Preictal** - Pre-seizure warning signs (minutes before)
- **2: Ictal** - During active seizure

For anomaly detection (VAE):
- Train only on **normal/interictal** EEG
- At inference, abnormal patterns = high reconstruction error

### Recommended Datasets

#### A. CHB-MIT Scalp EEG Database (Best for Epilepsy)
- **URL**: https://physionet.org/content/chbmit/1.0.0/
- **Access**: Free, open access
- **Content**: 24 pediatric epilepsy patients, 916 hours of continuous EEG
- **Seizures**: 198 seizure events annotated
- **Channels**: 23 channels
- **Sampling Rate**: 256 Hz
- **Format**: EDF (European Data Format)
- **License**: Open Database License (ODbL)

**How to download:**
```bash
# Install wget if needed
sudo apt-get install wget

# Download dataset (warning: ~50GB)
wget -r -N -c -np https://physionet.org/files/chbmit/1.0.0/

# Extract and organize
python training/preprocessing/organize_chbmit_data.py \
    --input_dir physionet.org/files/chbmit/1.0.0/ \
    --output_dir data/eeg/seizure/
```

#### B. TUH EEG Seizure Corpus
- **URL**: https://www.isip.piconepress.com/projects/tuh_eeg/html/downloads.shtml
- **Access**: Free registration required
- **Content**: 592 sessions, 4,597 seizure events
- **Patients**: Multiple age groups
- **Channels**: Variable (16-128 channels)
- **Sampling Rate**: 250-1000 Hz
- **Format**: EDF
- **Best for**: Large-scale seizure detection training

**How to access:**
1. Register at https://www.isip.piconepress.com/projects/tuh_eeg/
2. Download TUH EEG Seizure v1.5.2
3. Preprocess to standard format:
```bash
python training/preprocessing/preprocess_tuh_eeg.py \
    --input_dir /path/to/tuh_eeg/ \
    --output_dir data/eeg/seizure/ \
    --target_channels 21 \
    --target_sr 256
```

#### C. Siena Scalp EEG Database
- **URL**: https://physionet.org/content/siena-scalp-eeg/1.0.0/
- **Access**: Free, open access
- **Content**: 14 subjects, mix of normal and abnormal EEG
- **Duration**: ~20 minutes per subject
- **Channels**: 29 channels
- **Sampling Rate**: 512 Hz
- **Format**: EDF

#### D. Epilepsiae Database
- **URL**: http://epilepsiae.uniklinik-freiburg.de/
- **Access**: Application required (research use)
- **Content**: Long-term recordings from 275 patients
- **Duration**: Up to 2 years per patient
- **Channels**: Variable
- **Best for**: Long-term seizure prediction research

**How to apply:**
1. Visit the website and submit research proposal
2. Sign data use agreement
3. Receive access credentials

### Data Preprocessing Steps

After downloading EEG data, preprocess it:

```bash
# 1. Convert EDF to NumPy arrays
python training/preprocessing/edf_to_numpy.py \
    --input_dir data/eeg/raw/ \
    --output_dir data/eeg/preprocessed/ \
    --target_channels 21 \
    --target_sr 256

# 2. Extract seizure segments and labels
python training/preprocessing/extract_seizure_segments.py \
    --input_dir data/eeg/preprocessed/ \
    --annotations_file seizure_annotations.csv \
    --output_dir data/eeg/seizure/ \
    --segment_duration 1.0

# 3. Extract normal segments for anomaly detection
python training/preprocessing/extract_normal_segments.py \
    --input_dir data/eeg/preprocessed/ \
    --output_dir data/eeg/normal/ \
    --min_gap_from_seizure 3600  # 1 hour before/after seizure

# 4. Validate data integrity
python training/preprocessing/validate_eeg_data.py \
    --data_dir data/eeg/

# 5. Split into train/val/test
python training/preprocessing/split_eeg_dataset.py \
    --input_dir data/eeg/seizure/ \
    --train_ratio 0.7 \
    --val_ratio 0.15 \
    --test_ratio 0.15
```

### Channel Mapping (10-20 System)

Standard 21 channels used by the models:
```
Fp1, Fp2, F7, F3, Fz, F4, F8,
T3, C3, Cz, C4, T4,
T5, P3, Pz, P4, T6,
O1, O2, A1, A2
```

If your dataset has different channels, use remapping:
```bash
python training/preprocessing/remap_eeg_channels.py \
    --input_file data/eeg/raw/sample.edf \
    --output_file data/eeg/remapped/sample.npy \
    --channel_map configs/channel_mapping.json
```

### Data Augmentation for EEG

To increase dataset size, apply augmentation:
```python
# training/preprocessing/augment_eeg.py
import numpy as np

def augment_eeg(eeg_data, methods=['noise', 'scale', 'shift']):
    """
    Apply augmentation to EEG data.

    Args:
        eeg_data: (channels, time_points)
        methods: List of augmentation methods
    """
    if 'noise' in methods:
        # Add Gaussian noise
        noise = np.random.normal(0, 0.05, eeg_data.shape)
        eeg_data = eeg_data + noise

    if 'scale' in methods:
        # Random amplitude scaling
        scale = np.random.uniform(0.8, 1.2)
        eeg_data = eeg_data * scale

    if 'shift' in methods:
        # Random time shift
        shift = np.random.randint(-10, 10)
        eeg_data = np.roll(eeg_data, shift, axis=1)

    return eeg_data
```

### Minimum Dataset Size

#### For Seizure Detection (CNN-Transformer):
- **Recommended**: 1,500+ samples per class (4,500 total)
- **Minimum**: 300 samples per class (900 total)
- **Validation**: 150+ samples per class
- **Test**: 150+ samples per class

#### For Anomaly Detection (VAE):
- **Recommended**: 5,000+ normal samples
- **Minimum**: 1,000 normal samples
- **Validation**: 500+ samples
- **Test**: 500+ samples (mix of normal and abnormal)

### EEG Data Quality Checks

Before training, verify data quality:

```bash
# Check for artifacts
python training/preprocessing/check_eeg_quality.py \
    --data_dir data/eeg/seizure/ \
    --reject_threshold 100  # Reject if amplitude > 100 μV

# Visualize samples
python training/preprocessing/visualize_eeg_samples.py \
    --data_dir data/eeg/seizure/ \
    --num_samples 10 \
    --output_dir data/eeg/visualizations/
```

**Common EEG artifacts to check for:**
- Eye movement artifacts (EOG)
- Muscle artifacts (EMG)
- Electrode artifacts
- Motion artifacts
- Line noise (50/60 Hz)

### Working with Different EEG Formats

#### EDF (European Data Format)
```python
import mne

# Read EDF file
raw = mne.io.read_raw_edf('data.edf', preload=True)

# Extract data
data = raw.get_data()  # Shape: (n_channels, n_timepoints)
channel_names = raw.ch_names
sampling_rate = raw.info['sfreq']

# Save as NumPy
np.save('data.npy', data.astype(np.float32))
```

#### BDF (BioSemi Data Format)
```python
raw = mne.io.read_raw_bdf('data.bdf', preload=True)
data = raw.get_data()
```

#### FIF (Neuromag/Elekta)
```python
raw = mne.io.read_raw_fif('data.fif', preload=True)
data = raw.get_data()
```

---

## 4. Quick Start with Sample Data

For immediate testing, generate synthetic data:

```bash
# Generate ALL types of synthetic data at once
python training/generate_synthetic_data.py --all

# Or generate individually:

# MRI data (100 samples)
python training/generate_synthetic_data.py --mri \
    --num_mri_train 80 \
    --num_mri_val 10 \
    --num_mri_test 10

# Clinical text (1000 samples)
python training/generate_synthetic_data.py --clinical \
    --num_clinical_train 800 \
    --num_clinical_val 100 \
    --num_clinical_test 100

# EEG data (210 samples per dataset)
python training/generate_synthetic_data.py --eeg \
    --num_eeg_train 150 \
    --num_eeg_val 30 \
    --num_eeg_test 30
```

---

## 5. Data Ethics and Compliance

### HIPAA Compliance
- **Remove all PHI** (Protected Health Information)
- Use anonymization scripts before training
- Store data securely with encryption

### Research Ethics
- Obtain proper IRB approval for clinical data
- Follow dataset-specific terms of use
- Cite datasets in publications

### De-identification Checklist
- [ ] Remove patient names
- [ ] Remove dates (convert to relative times)
- [ ] Remove MRN/patient IDs (use anonymous IDs)
- [ ] Remove geographic identifiers
- [ ] Remove phone/fax numbers
- [ ] Remove email addresses
- [ ] Generalize ages >89 to ">89"

---

## 6. Data Validation

Before training, validate your data:

```bash
# Check MRI data
python training/validate_data.py --type mri

# Expected output:
# ✓ Found 500 training images
# ✓ Found 500 training masks
# ✓ All images have matching masks
# ✓ Image dimensions: 256x256x256
# ✓ Mask labels: [0, 1, 2, 3]
# ✓ No corrupted files

# Check clinical text data
python training/validate_data.py --type clinical

# Expected output:
# ✓ Found 5000 training samples
# ✓ All samples have required fields
# ✓ Valid JSON format
# ✓ No PHI detected
# ✓ Ready for training
```

---

## 7. Next Steps

Once data is collected and validated:

1. **Train UNet3D model:**
   ```bash
   python training/train_unet3d.py --config configs/unet3d_config.yaml
   ```

2. **Train BioGPT model:**
   ```bash
   python training/train_biogpt.py --config configs/biogpt_config.yaml
   ```

3. **Monitor training:**
   ```bash
   tensorboard --logdir logs/training/
   ```

---

## 8. Troubleshooting

### Issue: "Dataset too small"
- Use data augmentation (rotations, flips, intensity variations)
- Use transfer learning from pretrained models
- Reduce model complexity temporarily

### Issue: "Out of memory during training"
- Reduce batch size
- Use gradient accumulation
- Enable mixed precision training (fp16)

### Issue: "Slow data loading"
- Preprocess and cache data
- Use multiple data loader workers
- Store data on SSD instead of HDD

---

## 9. Resources

### MRI & Medical Imaging
- **FreeSurfer Documentation**: https://surfer.nmr.mgh.harvard.edu/
- **NiBabel (NIfTI handling)**: https://nipy.org/nibabel/
- **MONAI (Medical imaging library)**: https://monai.io/

### EEG & Neurophysiology
- **MNE-Python (EEG/MEG analysis)**: https://mne.tools/
- **PhysioNet EEG Databases**: https://physionet.org/
- **EEGLAB (MATLAB toolbox)**: https://sccn.ucsd.edu/eeglab/
- **pyEDFlib (EDF file handling)**: https://github.com/holgern/pyedflib

### Clinical Text & NLP
- **Hugging Face Medical Datasets**: https://huggingface.co/datasets?task_categories=medical
- **BioGPT**: https://github.com/microsoft/BioGPT
- **MIMIC-III**: https://physionet.org/content/mimiciii/

---

## Need Help?

If you encounter issues:
1. Check logs in `logs/training/`
2. Run validation scripts
3. See `training/README.md` for detailed troubleshooting
