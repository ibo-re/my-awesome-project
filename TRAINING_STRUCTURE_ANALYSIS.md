# Training Structure Analysis
## Complete Agent-Model-Training Mapping

This document provides a comprehensive analysis of the agents, models, and training infrastructure to ensure consistency and completeness.

---

## 1. Agent Overview

### 1.1 ImagingAgent
**Location**: `agents/imaging/agent.py`
**Purpose**: Process and analyze MRI scans for neurological assessment
**Model Used**: `unet3d-epilepsy`
**Code Reference**: `agents/imaging/segmentation.py:16`
```python
self.model = get_model("unet3d-epilepsy").to(self.device)
```

**Processing Pipeline**:
- Load MRI data (NIfTI/DICOM)
- Preprocess (skull stripping, normalization)
- Segment brain regions (hippocampus, cortex, ventricles)
- Detect abnormalities
- Generate 3D visualizations

---

### 1.2 DiagnosticAgent
**Location**: `agents/diagnostic/agent.py`
**Purpose**: Analyze clinical data and provide diagnostic insights
**Model Used**: `biogpt-epilepsy-v1`
**Code Reference**: `agents/diagnostic/inference.py:35-36`
```python
self.model = load_checkpoint(
    "biogpt-epilepsy-v1",
    Path("models/checkpoints/diagnostic/biogpt/epilepsy_v1.pt"),
    map_device=True
)
```

**Processing Pipeline**:
- Preprocess clinical text (symptoms, medical history)
- Extract key medical terms
- Generate diagnostic hypotheses
- Provide confidence scores
- Recommend follow-up tests

---

### 1.3 EEGAgent
**Location**: `agents/eeg/agent.py`
**Purpose**: Process and analyze EEG signals for seizure detection
**Models Used**:
- **Primary**: Signal processing algorithms (spike detection, feature extraction)
- **Potential ML Models**: `eeg_ct_epilepsy`, `eeg_vae_epilepsy` (NOT currently integrated)

**⚠️ ISSUE IDENTIFIED**: EEG agent currently uses traditional signal processing, not the trained ML models!

**Processing Pipeline**:
- Load EEG data (EDF format)
- Apply filtering (bandpass, notch)
- Remove artifacts (ICA-based)
- Detect spikes (amplitude thresholding)
- Extract features (band powers, asymmetry)
- Assess seizure risk

---

### 1.4 SimulationAgent
**Location**: `agents/simulation/agent.py`
**Purpose**: Run neural simulations using biophysical models
**Model Used**: `NeuralMassModel` (mathematical ODE model)
**Trainable**: ❌ NO - Uses mathematical equations, not ML

**Processing Pipeline**:
- Set model parameters (Jansen-Rit model)
- Solve ODEs numerically
- Generate synthetic EEG signals
- Run parameter sweeps

---

## 2. Registered Models

### 2.1 Imaging Models
| Model Name | Registration | Model File | Status |
|------------|--------------|------------|---------|
| `unet3d-epilepsy` | ✅ | `models/imaging/unet3d.py:7` | Active |
| `hippocampus-segmentation` | ✅ | `models/imaging/__init__.py:18` | Available |

### 2.2 Diagnostic Models
| Model Name | Registration | Model File | Status |
|------------|--------------|------------|---------|
| `biogpt-epilepsy-v1` | ✅ | `models/diagnostic/biogpt.py:8` | Active |
| `clinical_bert_epilepsy` | ✅ | `models/diagnostic/clinical_bert.py:9` | Available |

### 2.3 EEG Models
| Model Name | Registration | Model File | Status |
|------------|--------------|------------|---------|
| `eeg_ct_epilepsy` | ✅ | `models/eeg/cnn_transformer.py:85` | **NOT USED** ⚠️ |
| `eeg_vae_epilepsy` | ✅ | `models/eeg/anomaly_detector.py:70` | **NOT USED** ⚠️ |

---

## 3. Training Scripts

### 3.1 MRI Segmentation Training
**Script**: `training/train_unet3d.py`
**Model**: `unet3d-epilepsy`
**Data**: `data/mri_segmentation/`
**Status**: ✅ Correctly configured

```bash
python training/train_unet3d.py \
    --data_dir data/mri_segmentation \
    --checkpoint_dir models/checkpoints/imaging \
    --epochs 100 \
    --batch_size 4
```

**Output**: `models/checkpoints/imaging/unet3d/`

---

### 3.2 Clinical Diagnosis Training
**Script**: `training/train_biogpt.py`
**Model**: `biogpt-epilepsy-v1`
**Data**: `data/diagnostic_text/`
**Status**: ✅ Correctly configured

```bash
python training/train_biogpt.py \
    --data_dir data/diagnostic_text \
    --checkpoint_dir models/checkpoints/diagnostic \
    --epochs 20 \
    --batch_size 8
```

**Output**: `models/checkpoints/diagnostic/biogpt/`

---

### 3.3 EEG Seizure Detection Training
**Script**: `training/train_eeg_cnn_transformer.py`
**Model**: `eeg_ct_epilepsy`
**Data**: `data/eeg/seizure/`
**Status**: ⚠️ Model trained but NOT integrated into EEG agent

```bash
python training/train_eeg_cnn_transformer.py \
    --data_dir data/eeg/seizure \
    --checkpoint_dir models/checkpoints/eeg \
    --epochs 50 \
    --batch_size 32
```

**Output**: `models/checkpoints/eeg/cnn_transformer/`

---

### 3.4 EEG Anomaly Detection Training
**Script**: `training/train_eeg_vae.py`
**Model**: `eeg_vae_epilepsy`
**Data**: `data/eeg/normal/`
**Status**: ⚠️ Model trained but NOT integrated into EEG agent

```bash
python training/train_eeg_vae.py \
    --data_dir data/eeg/normal \
    --checkpoint_dir models/checkpoints/eeg \
    --epochs 100 \
    --batch_size 64
```

**Output**: `models/checkpoints/eeg/vae/`

---

## 4. Data Structure

```
data/
├── mri_segmentation/           ✅ Created
│   ├── train/ (images/, masks/)
│   ├── val/ (images/, masks/)
│   └── test/ (images/, masks/)
│
├── diagnostic_text/            ✅ Created
│   ├── train/ (*.jsonl)
│   ├── val/ (*.jsonl)
│   └── test/ (*.jsonl)
│
└── eeg/                        ✅ Created
    ├── seizure/                # For CNN-Transformer
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── normal/                 # For VAE
        ├── train/
        ├── val/
        └── test/
```

---

## 5. Issues Identified

### 🔴 CRITICAL: EEG Models Not Integrated

**Problem**: The EEG agent (`agents/eeg/agent.py`) uses traditional signal processing methods instead of the trained ML models (`eeg_ct_epilepsy` and `eeg_vae_epilepsy`).

**Current Behavior**:
- `SpikeDetector` uses amplitude thresholding (line 7-26 in `spike_detection.py`)
- `EEGFeatureExtractor` uses manual feature engineering
- No integration with CNN-Transformer or VAE models

**Impact**:
- Training scripts create models that are never used
- Missing benefit of deep learning for seizure detection
- Inconsistent with other agents (Imaging and Diagnostic use ML models)

**Files Affected**:
- `agents/eeg/spike_detection.py`
- `agents/eeg/feature_extraction.py`
- `agents/eeg/agent.py`

---

### 🟡 MEDIUM: Multiple Model Variants Not Utilized

**Problem**: Some registered models have no training scripts or agent integration:
- `hippocampus-segmentation`: Registered but no training script
- `clinical_bert_epilepsy`: Registered but DiagnosticAgent uses BioGPT

**Impact**: Code complexity without benefit

---

### 🟢 MINOR: Naming Inconsistencies

**Problem**: Inconsistent naming conventions:
- Imaging: `unet3d-epilepsy` (kebab-case)
- Diagnostic: `biogpt-epilepsy-v1` (kebab-case with version)
- EEG: `eeg_ct_epilepsy` (snake_case)

**Recommendation**: Standardize to kebab-case with versions: `model-name-purpose-v1`

---

## 6. Recommendations

### Priority 1: Integrate EEG ML Models into Agent

**Action Items**:
1. Create `EEGMLInference` class similar to `BioGPTInferer`
2. Update `SpikeDetector` to use `eeg_ct_epilepsy` model
3. Add anomaly detection using `eeg_vae_epilepsy` model
4. Update `EEGAgent.process()` to use ML-based detection

**Estimated Changes**:
- New file: `agents/eeg/ml_inference.py`
- Update: `agents/eeg/agent.py` (add ML model loading)
- Update: `agents/eeg/spike_detection.py` (add ML-based detection option)

**Benefits**:
- Consistent ML usage across all agents
- Improved seizure detection accuracy
- Utilize trained models

---

### Priority 2: Standardize Model Naming

**Proposed Standard**:
```
{domain}-{architecture}-{purpose}-v{version}
```

**Examples**:
- `imaging-unet3d-epilepsy-v1`
- `diagnostic-biogpt-epilepsy-v1`
- `eeg-cnn-transformer-seizure-v1`
- `eeg-vae-anomaly-v1`

---

### Priority 3: Document Model Checkpoints

**Action**: Create `models/checkpoints/README.md` documenting:
- Checkpoint structure
- Model metadata (architecture, training date, performance)
- How to load checkpoints
- Version history

---

### Priority 4: Remove Unused Models

**Options**:
1. **Keep but document**: Mark `hippocampus-segmentation` and `clinical_bert_epilepsy` as "experimental"
2. **Create training scripts**: Add training infrastructure
3. **Remove**: Clean up unused registrations

---

## 7. Complete Agent-Model-Training Matrix

| Agent | Model Used | Model Registered | Training Script | Status |
|-------|------------|------------------|-----------------|---------|
| ImagingAgent | `unet3d-epilepsy` | ✅ Yes | `train_unet3d.py` | ✅ Complete |
| DiagnosticAgent | `biogpt-epilepsy-v1` | ✅ Yes | `train_biogpt.py` | ✅ Complete |
| EEGAgent | Signal Processing | ❌ No ML | N/A | ⚠️ Incomplete |
| EEGAgent (Should Use) | `eeg_ct_epilepsy` | ✅ Yes | `train_eeg_cnn_transformer.py` | ⚠️ Not Integrated |
| EEGAgent (Should Use) | `eeg_vae_epilepsy` | ✅ Yes | `train_eeg_vae.py` | ⚠️ Not Integrated |
| SimulationAgent | `NeuralMassModel` | N/A | N/A (Mathematical) | ✅ Complete |

---

## 8. Action Plan

### Phase 1: EEG Model Integration (High Priority)
1. Create ML inference module for EEG
2. Update EEG agent to use trained models
3. Add model loading in agent initialization
4. Test end-to-end with trained checkpoints

### Phase 2: Standardization (Medium Priority)
1. Rename models to follow consistent convention
2. Update all references in code
3. Update training scripts
4. Update documentation

### Phase 3: Documentation (Low Priority)
1. Document checkpoint structure
2. Add model cards for each trained model
3. Create usage examples
4. Add performance benchmarks

---

## 9. Summary

### ✅ What's Working
- **ImagingAgent**: Fully integrated with UNet3D training
- **DiagnosticAgent**: Fully integrated with BioGPT training
- **Training Infrastructure**: All 4 training scripts functional
- **Data Structure**: Complete directory structure created
- **Synthetic Data Generation**: Working for all modalities

### ⚠️ What Needs Attention
- **EEG Agent**: Needs ML model integration
- **Model Naming**: Inconsistent conventions
- **Unused Models**: Some registered models not utilized

### 🎯 Next Steps
1. **Immediate**: Integrate EEG ML models into EEG agent
2. **Short-term**: Standardize naming conventions
3. **Long-term**: Add model cards and documentation
