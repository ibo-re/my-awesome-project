#!/usr/bin/env python3
"""
Preprocess TUH TUSZ Dataset with 8 Seizure Type Labels

Creates properly labeled dataset for diagnostic seizure classification:
- 8 seizure types (FNSZ, GNSZ, SPSZ, CPSZ, ABSZ, TNSZ, TCSZ, MYSZ)
- Background/non-seizure class
- Balanced dataset with proper train/val/test splits
"""

import os
import sys
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path
sys.path.append(str(Path(__file__).parent))
from tuh_annotation_parser import TUHAnnotationParser, SEIZURE_TYPE_NAMES

try:
    import mne
except ImportError:
    print("ERROR: MNE not installed. Install with: pip install mne")
    exit(1)

# Configuration
RAW_DIR = Path("/media/ubuntu/38897C8201702E6D/tuh_seizure/v2.0.3")
OUTPUT_DIR = Path("data/eeg/tuh_seizure")
SEGMENT_DURATION = 4.0  # seconds
TARGET_SR = 256  # Hz
TARGET_CHANNELS = 19  # Standard 10-20 system

# Standard 10-20 EEG channels (most common in TUH)
STANDARD_CHANNELS = [
    'FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
    'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6',
    'FZ', 'CZ', 'PZ'
]

# Background/non-seizure ratio (to balance dataset)
BACKGROUND_SAMPLE_RATE = 0.05  # 5% of background segments


class TUHSeizurePreprocessor:
    """Preprocess TUH TUSZ dataset with proper seizure type labels"""

    def __init__(self, raw_dir: Path = RAW_DIR):
        self.raw_dir = Path(raw_dir)
        self.parser = TUHAnnotationParser()
        self.seizure_type_counts = {i: 0 for i in range(9)}  # 0-7: seizure types, 8: background

    def find_all_edf_files(self, subset: str = None) -> List[Path]:
        """
        Find all EDF files in dataset

        Args:
            subset: 'train', 'dev', 'eval', or None for all
        """

        if subset:
            search_dir = self.raw_dir / subset
        else:
            search_dir = self.raw_dir

        if not search_dir.exists():
            print(f"ERROR: Directory not found: {search_dir}")
            return []

        edf_files = list(search_dir.rglob("*.edf"))
        print(f"Found {len(edf_files)} EDF files in {search_dir}")

        return sorted(edf_files)

    def standardize_channels(self, raw: mne.io.BaseRaw) -> Tuple[mne.io.BaseRaw, List[int]]:
        """
        Select and standardize EEG channels to match our model

        Returns:
            raw: MNE raw object with selected channels
            channel_indices: Indices of selected channels
        """

        # Get channel names (normalized)
        channel_names = [ch.upper().replace('-', '').replace('REF', '')
                        for ch in raw.ch_names]

        # Try to find standard channels
        selected_indices = []
        selected_names = []

        for std_ch in STANDARD_CHANNELS:
            # Look for exact match or close match
            for i, ch_name in enumerate(channel_names):
                if std_ch in ch_name or ch_name in std_ch:
                    selected_indices.append(i)
                    selected_names.append(raw.ch_names[i])
                    break

        # If we don't have enough channels, use first N available
        if len(selected_indices) < 10:
            print(f"  WARNING: Only found {len(selected_indices)} standard channels, using first {min(TARGET_CHANNELS, len(raw.ch_names))} channels")
            selected_indices = list(range(min(TARGET_CHANNELS, len(raw.ch_names))))
            selected_names = [raw.ch_names[i] for i in selected_indices]

        # Pick channels
        raw_selected = raw.copy().pick_channels(selected_names)

        return raw_selected, selected_indices

    def extract_segments(self, edf_path: Path, output_dir: Path) -> Dict:
        """
        Extract labeled segments from EDF file

        Returns:
            counts: Dictionary of segment counts per class
        """

        # Get annotations
        annotations = self.parser.get_file_annotations(edf_path)

        # Load EDF file
        try:
            raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose=False)
        except Exception as e:
            print(f"  ERROR loading {edf_path.name}: {e}")
            return {i: 0 for i in range(9)}

        # Standardize channels
        try:
            raw, channel_indices = self.standardize_channels(raw)
        except Exception as e:
            print(f"  ERROR selecting channels: {e}")
            return {i: 0 for i in range(9)}

        sfreq = raw.info['sfreq']
        n_samples = raw.n_times
        duration = n_samples / sfreq

        samples_per_segment = int(SEGMENT_DURATION * sfreq)
        n_channels = len(raw.ch_names)

        counts = {i: 0 for i in range(9)}

        # Process in chunks to avoid memory issues
        chunk_duration = 60  # seconds
        chunk_samples = int(chunk_duration * sfreq)

        for chunk_start in range(0, n_samples, chunk_samples):
            chunk_end = min(chunk_start + chunk_samples, n_samples)

            try:
                # Load chunk
                chunk_data, _ = raw[:, chunk_start:chunk_end]

                # Resample if needed
                if sfreq != TARGET_SR:
                    from scipy import signal as scipy_signal
                    chunk_data = scipy_signal.resample(
                        chunk_data,
                        int(chunk_data.shape[1] * TARGET_SR / sfreq),
                        axis=1
                    )
                    chunk_sfreq = TARGET_SR
                else:
                    chunk_sfreq = sfreq

            except Exception as e:
                print(f"  ERROR loading chunk: {e}")
                continue

            # Pad channels if needed
            if chunk_data.shape[0] < TARGET_CHANNELS:
                padded = np.zeros((TARGET_CHANNELS, chunk_data.shape[1]), dtype=np.float32)
                padded[:chunk_data.shape[0], :] = chunk_data
                chunk_data = padded

            # Extract segments
            chunk_segment_samples = int(SEGMENT_DURATION * chunk_sfreq)

            for seg_start in range(0, chunk_data.shape[1] - chunk_segment_samples, chunk_segment_samples):
                seg_end = seg_start + chunk_segment_samples

                # Calculate time in original file
                start_time = (chunk_start + seg_start * sfreq / chunk_sfreq) / sfreq
                end_time = (chunk_start + seg_end * sfreq / chunk_sfreq) / sfreq

                # Determine label - check if segment overlaps with any seizure
                label = 8  # Default: background
                seizure_type_str = 'bckg'

                for ann in annotations:
                    # Check for overlap
                    overlap_start = max(start_time, ann.start_time)
                    overlap_end = min(end_time, ann.end_time)

                    if overlap_end > overlap_start:
                        # Segment overlaps with seizure
                        overlap_duration = overlap_end - overlap_start

                        # If >50% of segment is in seizure, label as seizure
                        if overlap_duration > (SEGMENT_DURATION * 0.5):
                            label = ann.seizure_label  # 0-7
                            seizure_type_str = ann.seizure_type
                            break

                # Sample background at lower rate to balance dataset
                if label == 8 and np.random.random() > BACKGROUND_SAMPLE_RATE:
                    continue

                # Extract segment
                segment_data = chunk_data[:, seg_start:seg_end].astype(np.float32)

                # Create segment ID
                patient_session = edf_path.relative_to(self.raw_dir).parent
                file_id = edf_path.stem
                segment_id = f"{patient_session}_{file_id}_{int(start_time):06d}".replace('/', '_')

                # Save data
                data_path = output_dir / f"{segment_id}.npy"
                np.save(data_path, segment_data)

                # Save label
                label_info = {
                    'label': int(label),
                    'seizure_type': seizure_type_str,
                    'seizure_name': SEIZURE_TYPE_NAMES.get(label, 'Background'),
                    'start_time': float(start_time),
                    'end_time': float(end_time),
                    'duration': float(SEGMENT_DURATION),
                    'source_file': str(edf_path.name),
                }

                label_path = output_dir / f"{segment_id}_label.json"
                with open(label_path, 'w') as f:
                    json.dump(label_info, f)

                counts[label] += 1

        return counts

    def process_dataset(self, subset: str = 'train'):
        """
        Process entire dataset subset

        Args:
            subset: 'train', 'dev', or 'eval'
        """

        print(f"\n{'=' * 70}")
        print(f"  Processing TUH TUSZ - {subset.upper()} Set")
        print(f"{'=' * 70}")

        # Create output directory
        output_dir = OUTPUT_DIR / subset
        output_dir.mkdir(parents=True, exist_ok=True)

        # Find all EDF files
        edf_files = self.find_all_edf_files(subset=subset)

        if not edf_files:
            print(f"No EDF files found in {subset} set!")
            return

        # Process each file
        total_counts = {i: 0 for i in range(9)}

        for edf_file in tqdm(edf_files, desc=f"Processing {subset}"):
            counts = self.extract_segments(edf_file, output_dir)

            for label, count in counts.items():
                total_counts[label] += count

        # Print summary
        print(f"\n{'=' * 70}")
        print(f"  {subset.upper()} Set Summary")
        print(f"{'=' * 70}")

        total_segments = sum(total_counts.values())
        print(f"Total segments: {total_segments}\n")

        # Seizure types
        print("Seizure Types:")
        for label in range(8):
            count = total_counts[label]
            pct = 100 * count / total_segments if total_segments > 0 else 0
            print(f"  [{label}] {SEIZURE_TYPE_NAMES[label]}: {count} ({pct:.1f}%)")

        # Background
        bg_count = total_counts[8]
        bg_pct = 100 * bg_count / total_segments if total_segments > 0 else 0
        print(f"\n  [8] Background (non-seizure): {bg_count} ({bg_pct:.1f}%)")

        print(f"{'=' * 70}")

        # Save metadata
        metadata = {
            'subset': subset,
            'total_segments': total_segments,
            'label_counts': total_counts,
            'label_names': {
                **{str(k): v for k, v in SEIZURE_TYPE_NAMES.items()},
                '8': 'Background'
            },
            'segment_duration': SEGMENT_DURATION,
            'sampling_rate': TARGET_SR,
            'num_channels': TARGET_CHANNELS,
        }

        metadata_path = output_dir / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"\n✓ Metadata saved to: {metadata_path}")
        print(f"✓ Data saved to: {output_dir}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Preprocess TUH TUSZ Dataset with 8 Seizure Type Labels'
    )
    parser.add_argument('raw_dir', nargs='?',
                       default='/media/ubuntu/38897C8201702E6D/tuh_seizure/v2.0.3',
                       help='Path to raw TUH TUSZ dataset')
    parser.add_argument('--subset', choices=['train', 'dev', 'eval', 'all'],
                       default='all',
                       help='Which subset to process')
    parser.add_argument('--output', default='data/eeg/tuh_seizure',
                       help='Output directory')

    args = parser.parse_args()

    # Update global paths
    global RAW_DIR, OUTPUT_DIR
    RAW_DIR = Path(args.raw_dir)
    OUTPUT_DIR = Path(args.output)

    preprocessor = TUHSeizurePreprocessor(raw_dir=RAW_DIR)

    # Process subsets
    if args.subset == 'all':
        for subset in ['train', 'dev', 'eval']:
            preprocessor.process_dataset(subset=subset)
    else:
        preprocessor.process_dataset(subset=args.subset)

    print(f"\n{'=' * 70}")
    print("  ✓ Preprocessing Complete!")
    print(f"{'=' * 70}")
    print("\nNext Steps:")
    print("1. Train multi-class seizure classifier:")
    print("   python training/train_seizure_classifier.py")
    print("\n2. Your model will classify 9 classes:")
    print("   - 8 seizure types (FNSZ, GNSZ, SPSZ, CPSZ, ABSZ, TNSZ, TCSZ, MYSZ)")
    print("   - 1 background class (non-seizure)")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
