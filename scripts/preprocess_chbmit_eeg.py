#!/usr/bin/env python3
"""
Preprocess CHB-MIT EEG data:
1. Parse seizure annotations from summary files
2. Extract segments and label them (interictal=0, preictal=1, ictal=2)
3. Split into train/val/test
4. Convert EDF to NumPy arrays
"""

import os
import re
import numpy as np
from pathlib import Path
from typing import Dict
import json

try:
    import mne
except ImportError:
    print("ERROR: MNE not installed")
    print("Install with: pip install mne")
    exit(1)

# Configuration
RAW_DIR = Path("/media/ubuntu/38897C8201702E6D/chbmit_eeg/physionet.org/files/chbmit/1.0.0")
OUTPUT_DIR = Path("data/eeg/seizure")
SEGMENT_DURATION = 1.0  # seconds
TARGET_SR = 256  # Hz
TARGET_CHANNELS = 21  # Standard 10-20 system
PREICTAL_DURATION = 300  # 5 minutes before seizure
INTERICTAL_GAP = 3600  # 1 hour gap from seizures

# Use CHB-MIT's actual bipolar channels (23 channels)
# We'll use first 21 to match our model
CHBMIT_CHANNELS = [
    'FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1',
    'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1',
    'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
    'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
    'FZ-CZ', 'CZ-PZ', 'P7-T7', 'T7-FT9',
    'FT9-FT10'
]

class CHBMITPreprocessor:
    def __init__(self):
        self.patients = []
        self.seizure_annotations = {}

    def parse_summary_file(self, summary_path: Path) -> Dict:
        """Parse patient summary file to extract seizure annotations"""

        print(f"Parsing {summary_path.name}...")

        with open(summary_path, 'r') as f:
            content = f.read()

        # Extract patient info
        patient_id = summary_path.parent.name

        # Find all files mentioned
        file_pattern = r'File Name: (\S+\.edf)'
        files = re.findall(file_pattern, content)

        # Extract seizure information for each file
        seizures = {}

        # Split by file sections
        sections = re.split(r'File Name:', content)

        for section in sections[1:]:  # Skip first empty section
            # Get filename
            filename_match = re.search(r'(\S+\.edf)', section)
            if not filename_match:
                continue
            filename = filename_match.group(1)

            # Get number of seizures
            num_seizures_match = re.search(r'Number of Seizures in File: (\d+)', section)
            if not num_seizures_match:
                seizures[filename] = []
                continue

            num_seizures = int(num_seizures_match.group(1))

            if num_seizures == 0:
                seizures[filename] = []
                continue

            # Extract seizure times
            file_seizures = []
            for i in range(1, num_seizures + 1):
                start_match = re.search(f'Seizure {i}? Start Time: (\\d+) seconds', section)
                end_match = re.search(f'Seizure {i}? End Time: (\\d+) seconds', section)

                if start_match and end_match:
                    file_seizures.append({
                        'start': int(start_match.group(1)),
                        'end': int(end_match.group(1))
                    })

            seizures[filename] = file_seizures

        return {
            'patient_id': patient_id,
            'files': files,
            'seizures': seizures
        }

    def load_all_annotations(self):
        """Load annotations for all patients"""

        print("=" * 60)
        print("Loading CHB-MIT Seizure Annotations")
        print("=" * 60)

        # Find all patient directories
        patient_dirs = sorted(RAW_DIR.glob("chb*"))

        for patient_dir in patient_dirs:
            if not patient_dir.is_dir():
                continue

            # Find summary file
            summary_files = list(patient_dir.glob("*-summary.txt"))
            if not summary_files:
                print(f"WARNING: No summary file for {patient_dir.name}")
                continue

            summary_path = summary_files[0]
            annotations = self.parse_summary_file(summary_path)

            self.patients.append(patient_dir.name)
            self.seizure_annotations[patient_dir.name] = annotations

            # Count seizures
            total_seizures = sum(len(s) for s in annotations['seizures'].values())
            print(f"  {patient_dir.name}: {len(annotations['files'])} files, {total_seizures} seizures")

        print(f"\nTotal: {len(self.patients)} patients")
        print("=" * 60)

    def select_channels(self, raw):
        """Select first 21 channels from CHB-MIT data"""

        # Get all channel names
        current_channels = [ch.upper() for ch in raw.ch_names]

        # Select first 21 channels (or less if file has fewer)
        n_channels = min(TARGET_CHANNELS, len(current_channels))

        return list(range(n_channels))

    def extract_and_save_segments(self, edf_path: Path, patient_id: str, output_dir: Path) -> Dict:
        """Extract labeled segments from EDF file and save immediately to avoid OOM"""

        filename = edf_path.name

        # Get seizure annotations for this file
        if patient_id not in self.seizure_annotations:
            return {'interictal': 0, 'preictal': 0, 'ictal': 0}

        annotations = self.seizure_annotations[patient_id]
        if filename not in annotations['seizures']:
            return {'interictal': 0, 'preictal': 0, 'ictal': 0}

        seizure_times = annotations['seizures'][filename]

        # Load EDF file WITHOUT preloading entire file
        try:
            raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose=False)
        except Exception as e:
            print(f"ERROR: {e}")
            return {'interictal': 0, 'preictal': 0, 'ictal': 0}

        # Get file info
        sfreq = raw.info['sfreq']
        n_samples = raw.n_times
        duration = n_samples / sfreq

        # Select channels
        channel_picks = self.select_channels(raw)
        n_channels_actual = len(channel_picks)

        # Calculate segment parameters
        samples_per_segment = int(SEGMENT_DURATION * sfreq)
        n_segments_total = int(duration / SEGMENT_DURATION)

        counts = {'interictal': 0, 'preictal': 0, 'ictal': 0}

        # Process in chunks to avoid memory issues
        chunk_duration = 60  # Process 60 seconds at a time
        chunk_samples = int(chunk_duration * sfreq)

        for chunk_start in range(0, n_samples, chunk_samples):
            chunk_end = min(chunk_start + chunk_samples, n_samples)

            # Load only this chunk
            try:
                chunk_data, times = raw[:, chunk_start:chunk_end]
                chunk_data = chunk_data[channel_picks, :]  # Select channels

                # Resample if needed
                if sfreq != TARGET_SR:
                    from scipy import signal
                    chunk_data = signal.resample(chunk_data, int(chunk_data.shape[1] * TARGET_SR / sfreq), axis=1)
                    chunk_sfreq = TARGET_SR
                else:
                    chunk_sfreq = sfreq

            except Exception as e:
                print(f"ERROR loading chunk: {e}")
                continue

            # Pad channels if needed
            if chunk_data.shape[0] < TARGET_CHANNELS:
                padded = np.zeros((TARGET_CHANNELS, chunk_data.shape[1]), dtype=np.float32)
                padded[:chunk_data.shape[0], :] = chunk_data
                chunk_data = padded

            # Extract segments from this chunk
            chunk_segment_samples = int(SEGMENT_DURATION * chunk_sfreq)

            for seg_start in range(0, chunk_data.shape[1] - chunk_segment_samples, chunk_segment_samples):
                seg_end = seg_start + chunk_segment_samples

                # Calculate time in original file
                start_time = (chunk_start + seg_start * sfreq / chunk_sfreq) / sfreq
                end_time = (chunk_start + seg_end * sfreq / chunk_sfreq) / sfreq

                # Determine label
                label = 0  # Default: interictal

                # Check if in seizure (ictal)
                for seizure in seizure_times:
                    if start_time >= seizure['start'] and end_time <= seizure['end']:
                        label = 2  # Ictal
                        break
                    # Check if in preictal (before seizure)
                    elif start_time >= seizure['start'] - PREICTAL_DURATION and start_time < seizure['start']:
                        label = 1  # Preictal
                        break

                # Skip segments too close to seizures for interictal
                if label == 0:
                    too_close = False
                    for seizure in seizure_times:
                        if abs(start_time - seizure['start']) < INTERICTAL_GAP:
                            too_close = True
                            break
                        if abs(start_time - seizure['end']) < INTERICTAL_GAP:
                            too_close = True
                            break

                    if too_close:
                        continue

                # Extract segment
                segment_data = chunk_data[:, seg_start:seg_end].astype(np.float32)

                # Save immediately
                label_name = ['interictal', 'preictal', 'ictal'][label]
                counts[label_name] += 1

                segment_id = f"{patient_id}_{filename[:-4]}_{int(start_time):06d}"

                # Save data
                data_path = output_dir / f"{segment_id}.npy"
                np.save(data_path, segment_data)

                # Save label
                label_path = output_dir / f"{segment_id}_label.npy"
                np.save(label_path, np.array(label, dtype=np.int64))

        return counts

    def process_all_data(self):
        """Process all EEG files and extract segments, saving to temp dir"""

        print("\n" + "=" * 60)
        print("Extracting Segments from EEG Files")
        print("=" * 60)

        # Create temporary directory for all segments
        temp_dir = OUTPUT_DIR / "temp_all_segments"
        temp_dir.mkdir(parents=True, exist_ok=True)

        total_counts = {'interictal': 0, 'preictal': 0, 'ictal': 0}
        patient_counts = {}

        for patient_id in self.patients:
            print(f"\nProcessing {patient_id}...")

            patient_dir = RAW_DIR / patient_id
            edf_files = sorted(patient_dir.glob("*.edf"))

            patient_counts[patient_id] = {'interictal': 0, 'preictal': 0, 'ictal': 0}

            for edf_file in edf_files:
                print(f"  {edf_file.name}...", end=" ", flush=True)

                counts = self.extract_and_save_segments(edf_file, patient_id, temp_dir)

                # Update counts
                for label_name in counts:
                    patient_counts[patient_id][label_name] += counts[label_name]
                    total_counts[label_name] += counts[label_name]

                total = sum(counts.values())
                print(f"{total} (I:{counts['interictal']}, P:{counts['preictal']}, C:{counts['ictal']})")

            patient_total = sum(patient_counts[patient_id].values())
            print(f"  Patient total: {patient_total} segments")

        print(f"\n{'='*60}")
        total_segments = sum(total_counts.values())
        print(f"Total segments extracted: {total_segments}")
        print(f"  Interictal (0): {total_counts['interictal']}")
        print(f"  Preictal (1): {total_counts['preictal']}")
        print(f"  Ictal (2): {total_counts['ictal']}")
        print("=" * 60)

        return temp_dir, patient_counts

    def split_and_save(self, temp_dir: Path, patient_counts: Dict):
        """Split segments into train/val/test by moving files"""

        print("\n" + "=" * 60)
        print("Splitting Data by Patient")
        print("=" * 60)

        # Split by patient to avoid data leakage
        # 70% train, 15% val, 15% test

        np.random.shuffle(self.patients)
        n_patients = len(self.patients)

        train_patients = self.patients[:int(0.7 * n_patients)]
        val_patients = self.patients[int(0.7 * n_patients):int(0.85 * n_patients)]
        test_patients = self.patients[int(0.85 * n_patients):]

        print(f"Train patients ({len(train_patients)}): {train_patients[:3]}...")
        print(f"Val patients ({len(val_patients)}): {val_patients}")
        print(f"Test patients ({len(test_patients)}): {test_patients}")

        # Create split directories
        for split_name in ['train', 'val', 'test']:
            (OUTPUT_DIR / split_name).mkdir(parents=True, exist_ok=True)

        # Move files to appropriate splits
        import shutil

        split_counts = {'train': {'interictal': 0, 'preictal': 0, 'ictal': 0},
                       'val': {'interictal': 0, 'preictal': 0, 'ictal': 0},
                       'test': {'interictal': 0, 'preictal': 0, 'ictal': 0}}

        print("\nMoving files to splits...")

        for npy_file in temp_dir.glob("*.npy"):
            if npy_file.name.endswith('_label.npy'):
                continue

            # Determine patient from filename
            patient_id = npy_file.stem.split('_')[0]  # e.g., chb01

            # Determine split
            if patient_id in train_patients:
                split_name = 'train'
            elif patient_id in val_patients:
                split_name = 'val'
            elif patient_id in test_patients:
                split_name = 'test'
            else:
                continue

            # Read label to count
            label_file = npy_file.parent / f"{npy_file.stem}_label.npy"
            if label_file.exists():
                label = int(np.load(label_file))
                label_name = ['interictal', 'preictal', 'ictal'][label]
                split_counts[split_name][label_name] += 1

            # Move both data and label files
            shutil.move(str(npy_file), str(OUTPUT_DIR / split_name / npy_file.name))
            if label_file.exists():
                shutil.move(str(label_file), str(OUTPUT_DIR / split_name / label_file.name))

        # Remove temp directory
        shutil.rmtree(temp_dir)

        # Save metadata for each split
        for split_name in ['train', 'val', 'test']:
            split_patients = train_patients if split_name == 'train' else (val_patients if split_name == 'val' else test_patients)

            metadata = {
                'patients': split_patients,
                'num_segments': sum(split_counts[split_name].values()),
                'label_counts': split_counts[split_name]
            }

            with open(OUTPUT_DIR / split_name / 'metadata.json', 'w') as f:
                json.dump(metadata, f, indent=2)

            print(f"\n{split_name.upper()}:")
            print(f"  Patients: {len(split_patients)}")
            print(f"  Segments: {metadata['num_segments']}")
            print(f"  Interictal: {split_counts[split_name]['interictal']}")
            print(f"  Preictal: {split_counts[split_name]['preictal']}")
            print(f"  Ictal: {split_counts[split_name]['ictal']}")

        print("\n" + "=" * 60)
        print(f"✓ Data saved to: {OUTPUT_DIR}")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Train CNN-Transformer: python training/train_eeg_seizure.py")
        print("=" * 60)

def main():
    preprocessor = CHBMITPreprocessor()

    # Load annotations
    preprocessor.load_all_annotations()

    # Process all data (saves to temp directory)
    temp_dir, patient_counts = preprocessor.process_all_data()

    if sum(sum(counts.values()) for counts in patient_counts.values()) == 0:
        print("\nERROR: No segments extracted!")
        return

    # Split and save
    preprocessor.split_and_save(temp_dir, patient_counts)

if __name__ == "__main__":
    main()
