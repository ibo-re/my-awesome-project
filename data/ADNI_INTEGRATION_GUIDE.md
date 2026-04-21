# ADNI ADNIMERGE Integration Guide

This guide explains how to process and integrate ADNI ADNIMERGE CSV data into your training pipeline.

## Overview

ADNIMERGE is the comprehensive merged dataset from ADNI containing:
- Patient demographics (age, gender, education)
- Diagnosis labels (CN, MCI, AD)
- Cognitive test scores (MMSE, ADAS-Cog, CDR)
- Imaging biomarkers (hippocampal volumes, ventricular volumes)
- Longitudinal visit data

## Quick Start

### 1. Download ADNIMERGE from ADNI

1. Log in to [ADNI LONI IDA](https://ida.loni.usc.edu/)
2. Navigate to **Download** → **Study Data** → **Study Info**
3. Download **ADNIMERGE.csv**
4. Save it to your data directory: `data/raw/ADNIMERGE.csv`

### 2. Process ADNIMERGE Data

We've created a processor that can prepare ADNIMERGE for both use cases:

#### Option A: For Clinical Text Training (BioGPT)

Generate clinical diagnostic text from ADNIMERGE data:

```bash
python preprocessing/adnimerge_processor.py \
    --input data/raw/ADNIMERGE.csv \
    --output_dir data/diagnostic_text \
    --mode clinical
```

This will create:
```
data/diagnostic_text/
├── train.jsonl          # Training cases (80%)
├── val.jsonl            # Validation cases (10%)
├── test.jsonl           # Test cases (10%)
└── dataset_stats.json   # Dataset statistics
```

#### Option B: For MRI Training Metadata (UNet3D)

Create metadata linking MRI scans with diagnosis labels:

```bash
python preprocessing/adnimerge_processor.py \
    --input data/raw/ADNIMERGE.csv \
    --output_dir data/mri_segmentation \
    --mode mri
```

This will create:
```
data/mri_segmentation/
├── adni_metadata.csv           # Metadata for all subjects
├── train_subjects.txt          # Training subject IDs
├── val_subjects.txt            # Validation subject IDs
├── test_subjects.txt           # Test subject IDs
└── README_MRI_MAPPING.txt      # Mapping guide
```

#### Option C: Both

Process for both use cases:

```bash
python preprocessing/adnimerge_processor.py \
    --input data/raw/ADNIMERGE.csv \
    --output_dir data \
    --mode both
```

---

## Use Case 1: Clinical Text Training

### Generated Data Format

The processor generates clinical cases in JSONL format:

```json
{
  "patient_id": "ADNI_123_S_4567",
  "patient_info": {
    "age": 72,
    "gender": "Male",
    "education_years": 16,
    "medical_history": ["enrolled in ADNI study"]
  },
  "symptoms": [
    "Mild memory complaints",
    "Slight difficulty with complex tasks",
    "Minor difficulties with recall"
  ],
  "cognitive_tests": {
    "MMSE": "26/30",
    "ADAS-Cog 13": "12.3",
    "CDR Sum of Boxes": "1.5"
  },
  "imaging_notes": "MRI brain volumetric analysis: Hippocampal volume: 6200 mm³ (reduced); Total brain volume: 1050000 mm³",
  "diagnosis": {
    "primary": "Mild Cognitive Impairment",
    "confidence": 0.85,
    "reasoning": "Patient age (72) is consistent with risk for cognitive decline. MMSE score of 26 suggests mild impairment. MRI shows hippocampal atrophy consistent with neurodegenerative process."
  }
}
```

### Training with Generated Data

Simply run your existing BioGPT training:

```bash
python training/train_biogpt.py \
    --data_dir data/diagnostic_text \
    --epochs 20 \
    --batch_size 8 \
    --learning_rate 0.00001
```

The `ClinicalTextDataset` in [data_loaders.py](../training/data_loaders.py) will automatically load the JSONL files.

### Advantages

- **Rich clinical context**: Real patient demographics and test scores
- **Diagnostic reasoning**: Generated explanations based on evidence
- **Balanced dataset**: Stratified by diagnosis (CN, MCI, AD)
- **Longitudinal data**: Multiple visits per patient available

---

## Use Case 2: MRI Training with Metadata

### Metadata Format

The `adni_metadata.csv` contains:

| Column | Description |
|--------|-------------|
| subject_id | ADNI subject ID (e.g., "123_S_4567") |
| visit_code | Visit code (e.g., "bl", "m06", "m12") |
| age | Patient age at visit |
| gender | M/F |
| education_years | Years of education |
| diagnosis | CN/MCI/AD |
| mmse | Mini-Mental State Examination score |
| adas_cog | ADAS-Cog 13 score |
| hippocampus_vol | Hippocampal volume (mm³) |
| ventricles_vol | Ventricular volume (mm³) |
| expected_mri_filename | Expected MRI file name |

### Integrating with MRI Training

#### Step 1: Match MRI Files with Metadata

You need to link your downloaded MRI scans with the metadata. ADNI MRI files typically have complex naming, so you'll need to create a mapping:

```python
# Example: preprocessing/match_mri_with_metadata.py
import pandas as pd
from pathlib import Path

# Load metadata
metadata = pd.read_csv('data/mri_segmentation/adni_metadata.csv')

# Your MRI directory structure (adjust based on how you downloaded ADNI MRIs)
mri_dir = Path('data/mri_segmentation/raw/')

# Create mapping
mapping = []
for mri_file in mri_dir.rglob('*.nii.gz'):
    # Extract subject ID from filename (adjust based on your naming)
    # ADNI files often have format: ADNI_123_S_4567_MR_*
    subject_id = extract_subject_id(mri_file.name)  # You need to implement this

    # Find matching metadata
    match = metadata[metadata['subject_id'] == subject_id]
    if not match.empty:
        # Copy or link file to standardized location
        new_name = f"sub-{subject_id}_T1w.nii.gz"
        # ... copy file ...
```

#### Step 2: Update MRISegmentationDataset

Modify the dataset to use metadata for filtering or classification:

```python
# Add to training/data_loaders.py

class MRISegmentationDatasetWithMetadata(MRISegmentationDataset):
    """MRI dataset with ADNI metadata."""

    def __init__(self, data_dir, split='train', metadata_csv=None, **kwargs):
        super().__init__(data_dir, split, **kwargs)

        if metadata_csv:
            self.metadata = pd.read_csv(metadata_csv)
            # Filter to only subjects in this split
            split_subjects = self._load_split_subjects(data_dir, split)
            self.metadata = self.metadata[
                self.metadata['subject_id'].isin(split_subjects)
            ]
        else:
            self.metadata = None

    def _load_split_subjects(self, data_dir, split):
        """Load subject IDs for this split."""
        split_file = Path(data_dir) / f'{split}_subjects.txt'
        if split_file.exists():
            with open(split_file, 'r') as f:
                return [line.strip() for line in f]
        return []

    def __getitem__(self, idx):
        image, mask = super().__getitem__(idx)

        # Add metadata if available
        if self.metadata is not None:
            image_name = self.image_files[idx].name
            subject_id = self._extract_subject_id(image_name)

            meta_row = self.metadata[
                self.metadata['subject_id'] == subject_id
            ]

            if not meta_row.empty:
                metadata = {
                    'diagnosis': meta_row.iloc[0]['diagnosis'],
                    'age': meta_row.iloc[0]['age'],
                    'mmse': meta_row.iloc[0]['mmse']
                }
                return image, mask, metadata

        return image, mask

    def _extract_subject_id(self, filename):
        """Extract subject ID from filename."""
        # Adjust based on your naming convention
        # e.g., "sub-123_S_4567_T1w.nii.gz" -> "123_S_4567"
        return filename.split('_T1w')[0].replace('sub-', '')
```

#### Step 3: Use Metadata for Diagnosis Classification

Add a classification head to your UNet3D for diagnosis prediction:

```python
# Example training configuration
config = {
    'data_dir': 'data/mri_segmentation',
    'metadata_csv': 'data/mri_segmentation/adni_metadata.csv',
    'task': 'segmentation_and_classification',  # New multi-task option
    'diagnosis_classes': ['CN', 'MCI', 'AD']
}
```

---

## Advanced Usage

### Filter by Diagnosis

Generate training data for only specific diagnoses:

```python
# In adnimerge_processor.py, add filtering:
processor = ADNIMERGEProcessor('data/raw/ADNIMERGE.csv')

# Filter to only AD and CN (for binary classification)
processor.df = processor.df[processor.df['DX'].isin(['AD', 'CN'])]

processor.process_for_clinical_text('data/diagnostic_text_binary')
```

### Generate More Clinical Text Samples

```bash
# Limit samples (for testing)
python preprocessing/adnimerge_processor.py \
    --input data/raw/ADNIMERGE.csv \
    --output_dir data/diagnostic_text \
    --mode clinical \
    --num_samples 500
```

### Use Longitudinal Data

ADNIMERGE contains multiple visits per patient. You can:

1. **Track disease progression**:
   - Filter for patients with multiple visits
   - Create sequences of clinical cases showing progression

2. **Augment training data**:
   - Each visit becomes a separate training example
   - Include visit timeline in clinical cases

---

## Data Quality Tips

### 1. Handle Missing Values

ADNIMERGE may have missing values for some fields:

```python
# The processor automatically handles missing values:
# - Skips cases with missing diagnosis
# - Uses "Unknown" for missing demographics
# - Excludes missing test scores from generated text
```

### 2. Diagnosis Codes

ADNIMERGE uses various diagnosis codes:
- **CN**: Cognitively Normal
- **MCI**: Mild Cognitive Impairment (includes EMCI, LMCI)
- **AD**: Alzheimer's Disease
- **SMC**: Significant Memory Concern (treated as CN)

The processor standardizes these to CN/MCI/AD.

### 3. Baseline vs. Follow-up

- **Baseline visits** (VISCODE='bl'): Use for cross-sectional studies
- **Follow-up visits**: Use for longitudinal studies

---

## Example Workflows

### Workflow 1: Train BioGPT on ADNI Clinical Data

```bash
# Step 1: Process ADNIMERGE
python preprocessing/adnimerge_processor.py \
    --input data/raw/ADNIMERGE.csv \
    --output_dir data/diagnostic_text \
    --mode clinical

# Step 2: Validate data
python training/validate_data.py --type clinical

# Step 3: Train BioGPT
python training/train_biogpt.py \
    --data_dir data/diagnostic_text \
    --epochs 20 \
    --batch_size 8 \
    --experiment_name biogpt_adni

# Step 4: Monitor training
tensorboard --logdir logs/training/
```

### Workflow 2: MRI Classification with Clinical Metadata

```bash
# Step 1: Process ADNIMERGE for metadata
python preprocessing/adnimerge_processor.py \
    --input data/raw/ADNIMERGE.csv \
    --output_dir data/mri_segmentation \
    --mode mri

# Step 2: Match your MRI files (manual step - see above)
# ... organize your downloaded ADNI MRI files ...

# Step 3: Train UNet3D with metadata
python training/train_unet3d.py \
    --data_dir data/mri_segmentation \
    --metadata_csv data/mri_segmentation/adni_metadata.csv \
    --use_metadata
```

---

## Troubleshooting

### Issue: "No diagnosis found"

Some ADNIMERGE rows may have missing diagnosis. The processor filters these out automatically.

### Issue: "Column not found"

ADNIMERGE format varies by download date. Check available columns:

```python
import pandas as pd
df = pd.read_csv('data/raw/ADNIMERGE.csv')
print(df.columns.tolist())
```

Common column name variations:
- Diagnosis: `DX`, `DX_bl`, `DIAGNOSIS`
- Age: `AGE`, `AGE_bl`
- MMSE: `MMSE`, `MMSCORE`

Update the processor if needed.

### Issue: "MRI files don't match metadata"

ADNI MRI files have complex naming. You need to:
1. Understand your MRI download structure
2. Create a custom mapping script
3. Rename files to match `expected_mri_filename`

---

## Next Steps

1. **Process your ADNIMERGE.csv** using the processor
2. **Validate the generated data** to ensure quality
3. **Train your models** using the processed data
4. **Monitor performance** and iterate

For questions or issues, refer to:
- [DATA_COLLECTION_GUIDE.md](DATA_COLLECTION_GUIDE.md) - General data collection
- ADNI documentation at https://adni.loni.usc.edu/
- Processor source code: [preprocessing/adnimerge_processor.py](../preprocessing/adnimerge_processor.py)

---

## Citation

If you use ADNI data in publications, please cite:

```
Data used in preparation of this article were obtained from the Alzheimer's
Disease Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu). As such,
the investigators within the ADNI contributed to the design and implementation
of ADNI and/or provided data but did not participate in analysis or writing of
this report. A complete listing of ADNI investigators can be found at:
http://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf
```
