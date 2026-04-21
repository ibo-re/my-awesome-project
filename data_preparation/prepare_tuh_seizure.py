#!/usr/bin/env python3
"""
TUH Seizure Dataset Preparation Script

This script prepares the TUH Seizure Corpus for training on the Vega infrastructure.
It handles:
- EDF file parsing and preprocessing
- Seizure annotation extraction from CSV files
- Data quality validation
- Train/val/test split generation
- Metadata creation

TUH Seizure Dataset Structure:
/media/ubuntu/Lexar/tuh seizure -train/
├── {patient_id}/
│   ├── {session_id}/
│   │   ├── {montage}/
│   │   │   ├── {patient_id}_{session_id}_t{segment}.edf  # EEG recording
│   │   │   ├── {patient_id}_{session_id}_t{segment}.csv  # Detailed annotations
│   │   │   └── {patient_id}_{session_id}_t{segment}.csv_bi  # Binary seizure labels

Labels:
- bckg: Background (normal EEG)
- seiz: Seizure activity (ictal)
- cpsz: Complex partial seizure
- gnsz: Generalized seizure
- fnsz: Focal seizure
- tnsz: Tonic seizure
- absz: Absence seizure
- tcsz: Tonic-clonic seizure
- mysz: Myoclonic seizure

Usage:
    python data_preparation/prepare_tuh_seizure.py \
        --input_dir "/media/ubuntu/Lexar/tuh seizure -train" \
        --output_dir data/tuh_seizure_processed \
        --sampling_rate 256 \
        --segment_duration 10.0 \
        --workers 8
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict, Counter
from datetime import datetime
import multiprocessing as mp
from tqdm import tqdm

import numpy as np
import pandas as pd

try:
    import mne
    mne.set_log_level('ERROR')
except ImportError:
    print("ERROR: MNE not installed. Install with: pip install mne")
    exit(1)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Label mapping for seizure types
SEIZURE_TYPES = {
    'bckg': 'normal',       # Background (no seizure)
    'seiz': 'seizure',      # Generic seizure
    'cpsz': 'seizure',      # Complex partial seizure
    'gnsz': 'seizure',      # Generalized seizure
    'fnsz': 'seizure',      # Focal seizure
    'tnsz': 'seizure',      # Tonic seizure
    'absz': 'seizure',      # Absence seizure
    'tcsz': 'seizure',      # Tonic-clonic seizure
    'mysz': 'seizure',      # Myoclonic seizure
}

LABEL_MAP = {'normal': 0, 'seizure': 1}


class TUHSeizurePreprocessor:
    """
    Preprocessor for TUH Seizure Corpus.

    Handles:
    - EDF file loading and preprocessing
    - Annotation parsing from CSV files
    - Segmentation with seizure labels
    - Data quality checks
    """

    def __init__(
        self,
        sampling_rate: int = 256,
        segment_duration: float = 10.0,
        n_channels: int = 21,
        overlap: float = 0.5,
        min_seizure_duration: float = 1.0,
        bandpass_filter: Tuple[float, float] = (0.5, 40.0)
    ):
        self.sampling_rate = sampling_rate
        self.segment_duration = segment_duration
        self.n_channels = n_channels
        self.overlap = overlap
        self.min_seizure_duration = min_seizure_duration
        self.bandpass_filter = bandpass_filter

        # Standard 10-20 EEG channels
        self.standard_channels = [
            'FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
            'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'FZ', 'CZ', 'PZ', 'A1', 'A2'
        ]

    def load_annotations(self, csv_bi_path: Path) -> List[Dict]:
        """
        Load seizure annotations from CSV_BI file.

        Args:
            csv_bi_path: Path to .csv_bi annotation file

        Returns:
            List of annotation dictionaries with start_time, stop_time, label
        """
        annotations = []

        try:
            with open(csv_bi_path, 'r') as f:
                lines = f.readlines()

            # Skip header lines (start with #)
            data_lines = [line for line in lines if not line.startswith('#')]

            if not data_lines:
                return annotations

            # First line after header is column names
            for line in data_lines[1:]:
                parts = line.strip().split(',')
                if len(parts) >= 4:
                    channel, start_time, stop_time, label = parts[:4]

                    # Map seizure type to binary label
                    label_normalized = SEIZURE_TYPES.get(label.lower(), 'normal')

                    annotations.append({
                        'start_time': float(start_time),
                        'stop_time': float(stop_time),
                        'label': label_normalized,
                        'original_label': label.lower()
                    })

        except Exception as e:
            logger.warning(f"Error loading annotations from {csv_bi_path}: {e}")

        return annotations

    def get_label_for_segment(
        self,
        start_time: float,
        end_time: float,
        annotations: List[Dict]
    ) -> str:
        """
        Determine label for a time segment based on annotations.

        If any part of the segment contains seizure activity, label as 'seizure'.

        Args:
            start_time: Segment start time (seconds)
            end_time: Segment end time (seconds)
            annotations: List of annotation dicts

        Returns:
            'seizure' or 'normal'
        """
        for ann in annotations:
            # Check if annotation overlaps with segment
            overlap_start = max(start_time, ann['start_time'])
            overlap_end = min(end_time, ann['stop_time'])
            overlap_duration = overlap_end - overlap_start

            if overlap_duration > 0 and ann['label'] == 'seizure':
                # If seizure overlaps with segment for minimum duration
                if overlap_duration >= self.min_seizure_duration:
                    return 'seizure'

        return 'normal'

    def load_and_preprocess_edf(
        self,
        edf_path: Path,
        annotations: List[Dict]
    ) -> Tuple[np.ndarray, List[Dict], Dict]:
        """
        Load and preprocess EEG data from EDF file.

        Args:
            edf_path: Path to EDF file
            annotations: Seizure annotations

        Returns:
            Tuple of (preprocessed_data, segment_labels, metadata)
            - preprocessed_data: Shape (n_segments, n_channels, n_samples)
            - segment_labels: List of label dicts for each segment
            - metadata: Dict with preprocessing info
        """
        try:
            # Load EDF file
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)

            # Get original sampling rate
            original_sfreq = raw.info['sfreq']

            # Resample if needed
            if original_sfreq != self.sampling_rate:
                raw.resample(self.sampling_rate, verbose=False)

            # Select channels (prefer standard 10-20 system)
            available_channels = raw.ch_names
            selected_channels = []

            # Try to select standard channels
            for ch in self.standard_channels[:self.n_channels]:
                if ch in available_channels:
                    selected_channels.append(ch)
                # Try alternative naming conventions
                elif ch.upper() in available_channels:
                    selected_channels.append(ch.upper())
                elif ch.lower() in available_channels:
                    selected_channels.append(ch.lower())

            # If not enough standard channels, use any available
            if len(selected_channels) < self.n_channels:
                for ch in available_channels:
                    if ch not in selected_channels:
                        selected_channels.append(ch)
                        if len(selected_channels) >= self.n_channels:
                            break

            # Check if we have any channels
            if len(selected_channels) == 0:
                logger.warning(f"No compatible channels found in {edf_path}")
                return None, None, None

            # Pick channels
            raw.pick_channels(selected_channels[:self.n_channels], verbose=False)

            # Apply bandpass filter
            raw.filter(
                self.bandpass_filter[0],
                self.bandpass_filter[1],
                verbose=False
            )

            # Get data
            data = raw.get_data()  # Shape: (n_channels, n_samples)

            # Segment data with overlap
            segment_samples = int(self.segment_duration * self.sampling_rate)
            hop_samples = int(segment_samples * (1 - self.overlap))

            segments = []
            segment_labels = []

            n_samples = data.shape[1]
            n_segments = (n_samples - segment_samples) // hop_samples + 1

            for i in range(n_segments):
                start_idx = i * hop_samples
                end_idx = start_idx + segment_samples

                if end_idx > n_samples:
                    break

                segment = data[:, start_idx:end_idx]

                # Ensure correct shape
                if segment.shape[0] < self.n_channels:
                    # Pad with zeros
                    pad_width = ((0, self.n_channels - segment.shape[0]), (0, 0))
                    segment = np.pad(segment, pad_width, mode='constant')
                elif segment.shape[0] > self.n_channels:
                    segment = segment[:self.n_channels, :]

                if segment.shape[1] != segment_samples:
                    # Pad or crop temporal dimension
                    if segment.shape[1] < segment_samples:
                        pad_width = ((0, 0), (0, segment_samples - segment.shape[1]))
                        segment = np.pad(segment, pad_width, mode='constant')
                    else:
                        segment = segment[:, :segment_samples]

                # Normalize segment (z-score)
                segment_mean = segment.mean()
                segment_std = segment.std()
                if segment_std > 0:
                    segment = (segment - segment_mean) / segment_std

                # Get label for this segment
                start_time = start_idx / self.sampling_rate
                end_time = end_idx / self.sampling_rate
                label = self.get_label_for_segment(start_time, end_time, annotations)

                segments.append(segment)
                segment_labels.append({
                    'label': label,
                    'start_time': start_time,
                    'end_time': end_time,
                    'label_idx': LABEL_MAP[label]
                })

            # Check if we have any segments
            if len(segments) == 0:
                logger.warning(f"No segments created from {edf_path} (file too short: {n_samples / self.sampling_rate:.2f}s)")
                return None, None, None

            segments_array = np.stack(segments, axis=0)  # (n_segments, n_channels, n_samples)

            metadata = {
                'original_sfreq': original_sfreq,
                'n_channels': len(selected_channels),
                'selected_channels': selected_channels,
                'duration': n_samples / self.sampling_rate,
                'n_segments': len(segments)
            }

            return segments_array, segment_labels, metadata

        except Exception as e:
            logger.error(f"Error processing EDF {edf_path}: {e}")
            return None, None, None


def process_single_file(args: Tuple) -> Optional[Dict]:
    """
    Process a single EDF file with its annotations.

    Args:
        args: Tuple of (edf_path, csv_bi_path, output_dir, preprocessor_config)

    Returns:
        Dictionary with processing results or None if failed
    """
    edf_path, csv_bi_path, output_dir, config = args
    use_float16 = config.get('use_float16', False)

    # Create preprocessor
    preprocessor = TUHSeizurePreprocessor(
        sampling_rate=config['sampling_rate'],
        segment_duration=config['segment_duration'],
        n_channels=config['n_channels'],
        overlap=config['overlap'],
        min_seizure_duration=config['min_seizure_duration']
    )

    # Load annotations
    annotations = preprocessor.load_annotations(csv_bi_path)

    # Process EDF
    segments, labels, metadata = preprocessor.load_and_preprocess_edf(
        edf_path,
        annotations
    )

    if segments is None or len(segments) == 0:
        return None

    # Extract patient and session info from path
    # Format: /path/to/{patient_id}/{session_id}/{montage}/{filename}.edf
    path_parts = edf_path.parts
    patient_id = path_parts[-4]
    session_id = path_parts[-3]
    filename = edf_path.stem

    # Save segments and labels
    output_patient_dir = output_dir / patient_id
    output_patient_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_patient_dir / f"{filename}.npz"

    # Convert to float16 if requested to save space (reduces size by 50%)
    segments_to_save = segments.astype(np.float16) if use_float16 else segments

    # Store only essential segment info to reduce metadata overhead
    essential_segment_info = [
        {
            'label': l['label'],
            'start_time': round(l['start_time'], 2),
            'end_time': round(l['end_time'], 2),
            'label_idx': l['label_idx']
        }
        for l in labels
    ]

    np.savez_compressed(
        output_file,
        segments=segments_to_save,
        labels=np.array([l['label_idx'] for l in labels], dtype=np.uint8),
        segment_info=essential_segment_info,
        metadata=metadata
    )

    # Return statistics
    label_counts = Counter([l['label'] for l in labels])

    return {
        'patient_id': patient_id,
        'session_id': session_id,
        'filename': filename,
        'n_segments': len(segments),
        'n_seizure': label_counts['seizure'],
        'n_normal': label_counts['normal'],
        'duration': metadata['duration'],
        'output_file': str(output_file.relative_to(output_dir))
    }


def prepare_tuh_seizure_dataset(
    input_dir: Path,
    output_dir: Path,
    sampling_rate: int = 256,
    segment_duration: float = 10.0,
    n_channels: int = 21,
    overlap: float = 0.5,
    min_seizure_duration: float = 1.0,
    workers: int = 8,
    max_files: Optional[int] = None,
    max_size_gb: Optional[float] = None,
    use_float16: bool = False
):
    """
    Prepare TUH Seizure dataset for training.

    Args:
        input_dir: Path to TUH Seizure raw data
        output_dir: Path to save processed data
        sampling_rate: Target sampling rate (Hz)
        segment_duration: Duration of each segment (seconds)
        n_channels: Number of EEG channels to extract
        overlap: Overlap between segments (0.0-1.0)
        min_seizure_duration: Minimum seizure duration to label as seizure (seconds)
        workers: Number of parallel workers
        max_files: Maximum number of files to process (for testing)
        max_size_gb: Maximum output size in GB (stops when reached)
        use_float16: Use float16 instead of float32 to reduce file size by ~50%
    """
    logger.info("Starting TUH Seizure dataset preparation...")
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    if max_size_gb:
        logger.info(f"Max output size: {max_size_gb} GB")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all EDF files with corresponding CSV_BI files
    logger.info("Scanning for EDF files...")

    edf_files = list(input_dir.glob("*/*/*/*.edf"))

    # Find matching CSV_BI files
    file_pairs = []
    for edf_path in edf_files:
        csv_bi_path = edf_path.parent / f"{edf_path.stem}.csv_bi"
        if csv_bi_path.exists():
            file_pairs.append((edf_path, csv_bi_path))

    logger.info(f"Found {len(file_pairs)} EDF files with annotations")

    if max_files:
        file_pairs = file_pairs[:max_files]
        logger.info(f"Processing first {max_files} files (test mode)")

    # Prepare arguments for parallel processing
    preprocessor_config = {
        'sampling_rate': sampling_rate,
        'segment_duration': segment_duration,
        'n_channels': n_channels,
        'overlap': overlap,
        'min_seizure_duration': min_seizure_duration,
        'use_float16': use_float16
    }

    args_list = [
        (edf, csv_bi, output_dir / "segments", preprocessor_config)
        for edf, csv_bi in file_pairs
    ]

    # Process files in parallel
    logger.info(f"Processing files with {workers} workers...")

    results = []
    total_size_bytes = 0
    max_size_bytes = max_size_gb * 1024**3 if max_size_gb else None

    with mp.Pool(workers) as pool:
        for result in tqdm(
            pool.imap_unordered(process_single_file, args_list),
            total=len(args_list),
            desc="Processing files"
        ):
            if result is not None:
                results.append(result)

                # Check output size if limit is set
                if max_size_bytes:
                    segments_dir = output_dir / "segments"
                    if segments_dir.exists():
                        # Get current size of output directory (recursively check all subdirectories)
                        import os
                        current_size = 0
                        for dirpath, dirnames, filenames in os.walk(segments_dir):
                            for filename in filenames:
                                filepath = os.path.join(dirpath, filename)
                                if os.path.isfile(filepath):
                                    current_size += os.path.getsize(filepath)

                        if current_size >= max_size_bytes:
                            logger.info(f"Reached size limit: {current_size / 1024**3:.2f} GB")
                            logger.info(f"Stopping processing (processed {len(results)} files)")
                            pool.terminate()
                            break

    logger.info(f"Successfully processed {len(results)} files")

    # Create dataset manifest
    manifest_path = output_dir / "manifest.jsonl"
    with open(manifest_path, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')

    logger.info(f"Manifest saved to: {manifest_path}")

    # Generate statistics
    total_segments = sum(r['n_segments'] for r in results)
    total_seizure = sum(r['n_seizure'] for r in results)
    total_normal = sum(r['n_normal'] for r in results)
    total_duration = sum(r['duration'] for r in results)

    n_patients = len(set(r['patient_id'] for r in results))

    stats = {
        'dataset': 'TUH Seizure Corpus',
        'processed_date': datetime.now().isoformat(),
        'n_files': len(results),
        'n_patients': n_patients,
        'total_segments': total_segments,
        'total_duration_hours': total_duration / 3600,
        'label_distribution': {
            'normal': total_normal,
            'seizure': total_seizure
        },
        'label_distribution_pct': {
            'normal': 100 * total_normal / total_segments,
            'seizure': 100 * total_seizure / total_segments
        },
        'config': {
            'sampling_rate': sampling_rate,
            'segment_duration': segment_duration,
            'n_channels': n_channels,
            'overlap': overlap,
            'min_seizure_duration': min_seizure_duration
        }
    }

    stats_path = output_dir / "statistics.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    logger.info("\n" + "="*60)
    logger.info("Dataset Statistics:")
    logger.info(f"  Files processed: {stats['n_files']}")
    logger.info(f"  Unique patients: {stats['n_patients']}")
    logger.info(f"  Total segments: {stats['total_segments']:,}")
    logger.info(f"  Total duration: {stats['total_duration_hours']:.2f} hours")
    logger.info(f"  Label distribution:")
    logger.info(f"    Normal: {total_normal:,} ({stats['label_distribution_pct']['normal']:.1f}%)")
    logger.info(f"    Seizure: {total_seizure:,} ({stats['label_distribution_pct']['seizure']:.1f}%)")
    logger.info("="*60)

    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Prepare TUH Seizure dataset for training'
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Path to TUH Seizure raw data directory'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Path to output directory for processed data'
    )
    parser.add_argument(
        '--sampling_rate',
        type=int,
        default=256,
        help='Target sampling rate in Hz (default: 256)'
    )
    parser.add_argument(
        '--segment_duration',
        type=float,
        default=10.0,
        help='Duration of each segment in seconds (default: 10.0)'
    )
    parser.add_argument(
        '--n_channels',
        type=int,
        default=21,
        help='Number of EEG channels to extract (default: 21)'
    )
    parser.add_argument(
        '--overlap',
        type=float,
        default=0.5,
        help='Overlap between segments, 0.0-1.0 (default: 0.5)'
    )
    parser.add_argument(
        '--min_seizure_duration',
        type=float,
        default=1.0,
        help='Minimum seizure duration in seconds to label as seizure (default: 1.0)'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=8,
        help='Number of parallel workers (default: 8)'
    )
    parser.add_argument(
        '--max_files',
        type=int,
        default=None,
        help='Maximum number of files to process (for testing)'
    )
    parser.add_argument(
        '--max_size_gb',
        type=float,
        default=None,
        help='Maximum output size in GB (stops when limit is reached)'
    )
    parser.add_argument(
        '--use_float16',
        action='store_true',
        help='Use float16 precision to reduce file size by ~50%% (may slightly reduce precision)'
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        return

    prepare_tuh_seizure_dataset(
        input_dir=input_dir,
        output_dir=output_dir,
        sampling_rate=args.sampling_rate,
        segment_duration=args.segment_duration,
        n_channels=args.n_channels,
        overlap=args.overlap,
        min_seizure_duration=args.min_seizure_duration,
        workers=args.workers,
        max_files=args.max_files,
        max_size_gb=args.max_size_gb,
        use_float16=args.use_float16
    )

    logger.info("Dataset preparation complete!")


if __name__ == '__main__':
    main()
