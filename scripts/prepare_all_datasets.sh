#!/bin/bash
# Master script to download and prepare all datasets for training

echo "========================================"
echo "Neurological Diagnostic Platform"
echo "Dataset Preparation Script"
echo "========================================"
echo ""

# Make scripts executable
chmod +x scripts/download_*.py
chmod +x scripts/preprocess_*.py 2>/dev/null

echo "Available datasets to download:"
echo ""
echo "1. PMC-Patients (167,000+ medical case reports) - EASY, ~500MB"
echo "2. CHB-MIT EEG (Seizure detection) - FREE, ~42.6GB"
echo "3. OASIS MRI (Brain scans) - REQUIRES REGISTRATION"
echo "4. TUH EEG Corpus - REQUIRES REGISTRATION"
echo "5. ADNI - ALREADY DOWNLOADED"
echo ""
echo "========================================"
echo ""

# Function to ask yes/no
ask_yes_no() {
    while true; do
        read -p "$1 (y/n): " yn
        case $yn in
            [Yy]* ) return 0;;
            [Nn]* ) return 1;;
            * ) echo "Please answer yes or no.";;
        esac
    done
}

# 1. PMC-Patients (easiest)
if ask_yes_no "Download PMC-Patients dataset?"; then
    echo "Downloading PMC-Patients..."
    python3 scripts/download_pmc_patients.py
    echo ""
fi

# 2. CHB-MIT EEG
if ask_yes_no "Download CHB-MIT EEG dataset? (42.6GB, may take hours)"; then
    echo "Downloading CHB-MIT EEG..."
    python3 scripts/download_chbmit_eeg.py
    echo ""
fi

# 3. OASIS MRI
if ask_yes_no "Show OASIS download instructions?"; then
    python3 scripts/download_oasis_mri.py
    echo ""
fi

echo "========================================"
echo "Download Summary"
echo "========================================"
echo "Check data/eeg/raw/ for EEG data"
echo "Check data/diagnostic_text/raw/ for text data"
echo "Check data/mri_segmentation/raw/ for MRI data"
echo ""
echo "Next steps:"
echo "1. Run preprocessing scripts"
echo "2. Train models on Vega GPU"
echo "========================================"
