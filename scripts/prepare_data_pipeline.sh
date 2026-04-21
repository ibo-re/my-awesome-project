#!/bin/bash

# TUH Seizure Data Preparation Pipeline
# This script automates the complete data preparation workflow

set -e  # Exit on error

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
# Get the project root directory (parent of scripts/)
PROJECT_ROOT="$( cd "${SCRIPT_DIR}/.." && pwd )"

# Change to project root to ensure relative paths work
cd "${PROJECT_ROOT}"
echo "Working directory: ${PROJECT_ROOT}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Configuration
# Paths for Vega (using absolute paths)
INPUT_DIR="$HOME/tuh-preparer/tuh seizure -train"
OUTPUT_DIR="$HOME/tuh-training/tuh_seizure_processed"
REPORT_DIR="$HOME/tuh-training/reports/tuh_analysis"
SAMPLING_RATE=256
SEGMENT_DURATION=5.0  # Changed from 10.0 to 5.0 to handle short files
N_CHANNELS=21
OVERLAP=0.0  # Changed from 0.5 to 0.0 to reduce data size (no overlap)
WORKERS=8
MAX_FILES=""  # Empty for all files, set to number for testing
MAX_SIZE_GB=35  # Maximum output size in GB
USE_FLOAT16="--use_float16"  # Use float16 to reduce size by ~50% (remove flag to use float32)

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --test)
            MAX_FILES="100"
            OUTPUT_DIR="$HOME/tuh-training/tuh_seizure_test"
            REPORT_DIR="$HOME/tuh-training/reports/tuh_analysis_test"
            print_info "Running in TEST mode (100 files)"
            shift
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --help)
            echo "TUH Seizure Data Preparation Pipeline"
            echo ""
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --test              Run in test mode (process only 100 files)"
            echo "  --workers N         Number of parallel workers (default: 8)"
            echo "  --output DIR        Output directory (default: data/tuh_seizure_processed)"
            echo "  --help              Show this help message"
            echo ""
            echo "Example:"
            echo "  $0                  # Full preprocessing"
            echo "  $0 --test           # Test with 100 files"
            echo "  $0 --workers 16     # Use 16 workers"
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            echo "Run '$0 --help' for usage information"
            exit 1
            ;;
    esac
done

# Print configuration
echo "======================================"
echo "TUH Seizure Data Preparation Pipeline"
echo "======================================"
echo ""
print_info "Configuration:"
echo "  Input directory:    ${INPUT_DIR}"
echo "  Output directory:   ${OUTPUT_DIR}"
echo "  Sampling rate:      ${SAMPLING_RATE} Hz"
echo "  Segment duration:   ${SEGMENT_DURATION} seconds"
echo "  Number of channels: ${N_CHANNELS}"
echo "  Overlap:            ${OVERLAP}"
echo "  Workers:            ${WORKERS}"
echo "  Max output size:    ${MAX_SIZE_GB} GB"
if [ -n "$MAX_FILES" ]; then
    echo "  Max files:          ${MAX_FILES} (TEST MODE)"
fi
echo ""

# Check if input directory exists
if [ ! -d "$INPUT_DIR" ]; then
    print_error "Input directory not found: ${INPUT_DIR}"
    print_info "Please update INPUT_DIR in this script to point to your TUH Seizure data"
    exit 1
fi

# Check for required Python packages
print_info "Checking dependencies..."
# Temporarily disable exit on error for dependency check
set +e
python3 -c "import mne, numpy, pandas, torch, sklearn" 2>/dev/null
DEPS_STATUS=$?
set -e

if [ $DEPS_STATUS -ne 0 ]; then
    print_error "Missing required Python packages"
    print_info "Installing dependencies..."
    pip install mne numpy pandas torch scikit-learn matplotlib seaborn tqdm
fi
print_success "Dependencies OK"

# Create output directories
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${REPORT_DIR}"

# Step 1: Preprocessing
echo ""
echo "======================================"
echo "Step 1: Data Preprocessing"
echo "======================================"
print_info "Starting preprocessing pipeline..."
print_info "This may take several hours depending on dataset size"

PREPROCESS_CMD="python data_preparation/prepare_tuh_seizure.py \
    --input_dir \"${INPUT_DIR}\" \
    --output_dir \"${OUTPUT_DIR}\" \
    --sampling_rate ${SAMPLING_RATE} \
    --segment_duration ${SEGMENT_DURATION} \
    --n_channels ${N_CHANNELS} \
    --overlap ${OVERLAP} \
    --workers ${WORKERS} \
    --max_size_gb ${MAX_SIZE_GB}"

if [ -n "$MAX_FILES" ]; then
    PREPROCESS_CMD="${PREPROCESS_CMD} --max_files ${MAX_FILES}"
fi

if [ -n "$USE_FLOAT16" ]; then
    PREPROCESS_CMD="${PREPROCESS_CMD} ${USE_FLOAT16}"
fi

print_info "Running: ${PREPROCESS_CMD}"
# Removed tee to save disk space - output only to console
eval ${PREPROCESS_CMD}

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    print_error "Preprocessing failed! Check logs for details"
    exit 1
fi

print_success "Preprocessing completed!"

# Check if manifest was created
if [ ! -f "${OUTPUT_DIR}/manifest.jsonl" ]; then
    print_error "Manifest file not created: ${OUTPUT_DIR}/manifest.jsonl"
    exit 1
fi

# Print preprocessing statistics
if [ -f "${OUTPUT_DIR}/statistics.json" ]; then
    echo ""
    print_info "Preprocessing Statistics:"
    python3 << EOF
import json
with open('${OUTPUT_DIR}/statistics.json', 'r') as f:
    stats = json.load(f)
print(f"  Files processed:    {stats['n_files']:,}")
print(f"  Unique patients:    {stats['n_patients']:,}")
print(f"  Total segments:     {stats['total_segments']:,}")
print(f"  Total duration:     {stats['total_duration_hours']:.2f} hours")
print(f"  Normal segments:    {stats['label_distribution']['normal']:,} ({stats['label_distribution_pct']['normal']:.1f}%)")
print(f"  Seizure segments:   {stats['label_distribution']['seizure']:,} ({stats['label_distribution_pct']['seizure']:.1f}%)")
EOF
fi

# Step 2: Data Validation and Analysis
echo ""
echo "======================================"
echo "Step 2: Data Validation and Analysis"
echo "======================================"
print_info "Analyzing dataset and validating data quality..."

python data_preparation/analyze_tuh_dataset.py \
    --manifest "${OUTPUT_DIR}/manifest.jsonl" \
    --output "${REPORT_DIR}/analysis_report.html" \
    --n_validation_samples 100 \
    --n_eeg_samples 5

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    print_warning "Analysis completed with warnings"
else
    print_success "Analysis completed!"
    print_info "View report at: ${REPORT_DIR}/analysis_report.html"
fi

# Step 3: Test Dataset Loader
echo ""
echo "======================================"
echo "Step 3: Testing Dataset Loader"
echo "======================================"
print_info "Testing PyTorch dataset loader..."

python3 << EOF
import sys
from data_preparation.tuh_seizure_dataset import create_dataloaders

try:
    print("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        manifest_path='${OUTPUT_DIR}/manifest.jsonl',
        batch_size=8,
        num_workers=2,
        patient_split=True
    )

    print(f"✓ Train loader: {len(train_loader)} batches")
    print(f"✓ Val loader: {len(val_loader)} batches")
    print(f"✓ Test loader: {len(test_loader)} batches")

    # Test loading a batch
    print("\nTesting batch loading...")
    batch = next(iter(train_loader))
    print(f"✓ Batch EEG shape: {batch['eeg'].shape}")
    print(f"✓ Batch labels shape: {batch['label'].shape}")
    print(f"✓ Sample labels: {batch['label'][:5].tolist()}")

    print("\n✓ Dataset loader test PASSED")
    sys.exit(0)

except Exception as e:
    print(f"\n✗ Dataset loader test FAILED: {e}")
    sys.exit(1)
EOF

if [ $? -ne 0 ]; then
    print_error "Dataset loader test failed!"
    exit 1
fi

print_success "Dataset loader test passed!"

# Step 4: Generate Summary
echo ""
echo "======================================"
echo "Pipeline Summary"
echo "======================================"
print_success "Data preparation pipeline completed successfully!"
echo ""
print_info "Generated Files:"
echo "  📁 Processed data:    ${OUTPUT_DIR}/"
echo "  📄 Manifest:          ${OUTPUT_DIR}/manifest.jsonl"
echo "  📊 Statistics:        ${OUTPUT_DIR}/statistics.json"
echo "  📈 Analysis report:   ${REPORT_DIR}/analysis_report.html"
echo "  📝 Logs:              logs/"
echo ""
print_info "Next Steps:"
echo "  1. Review the analysis report:"
echo "     Open: ${REPORT_DIR}/analysis_report.html"
echo ""
echo "  2. For local training:"
echo "     python training/train_multimodal_epilepsy.py \\"
echo "       --text_dir data/clinical_notes \\"
echo "       --eeg_dir ${OUTPUT_DIR}/segments \\"
echo "       --epochs 50 --batch_size 32"
echo ""
echo "  3. For Vega infrastructure:"
echo "     a. Update paths in configs/vega_training_config.yaml"
echo "     b. Transfer data: rsync -avz ${OUTPUT_DIR}/ user@vega:/path/"
echo "     c. Submit job: sbatch scripts/vega_train.sh"
echo ""

# Create a README in output directory
cat > "${OUTPUT_DIR}/README.md" << 'EOREADME'
# Preprocessed TUH Seizure Dataset

This directory contains preprocessed TUH Seizure Corpus data ready for training.

## Files

- `manifest.jsonl`: Dataset manifest with file paths and metadata
- `statistics.json`: Dataset statistics and label distribution
- `segments/`: Preprocessed EEG segments (NPZ format)

## Usage

### PyTorch DataLoader

```python
from data_preparation.tuh_seizure_dataset import create_dataloaders

train_loader, val_loader, test_loader = create_dataloaders(
    manifest_path='manifest.jsonl',
    batch_size=32,
    num_workers=8
)

for batch in train_loader:
    eeg = batch['eeg']      # (batch, channels, samples)
    labels = batch['label']  # (batch,)
    # Your training code
```

### Training

```bash
python training/train_multimodal_epilepsy.py \
    --eeg_dir segments/ \
    --epochs 50 \
    --batch_size 32
```

## Data Format

Each NPZ file contains:
- `segments`: EEG data (n_segments, 21 channels, 2560 samples)
- `labels`: Binary labels (0=normal, 1=seizure)
- `segment_info`: Metadata for each segment
- `metadata`: Processing parameters

## Preprocessing Parameters

- Sampling rate: 256 Hz
- Segment duration: 10 seconds
- Number of channels: 21 (10-20 system)
- Overlap: 50%
- Bandpass filter: 0.5-40 Hz

For more information, see: docs/TUH_DATA_PREPARATION_GUIDE.md
EOREADME

print_success "README created in output directory"

echo ""
print_success "All done! 🎉"
