#!/usr/bin/env python3
"""
Meaningful CHB-MIT EEG Preprocessing with Clinical Annotations

Instead of just time-based labels, this creates:
1. Multi-label annotations based on EEG patterns
2. Feature-rich representations
3. Seizure subtype discovery via clustering
4. Clinical interpretation labels
"""

import os
import sys
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import pickle

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))
from eeg_feature_extractor import EEGFeatureExtractor

try:
    import mne
except ImportError:
    print("ERROR: MNE not installed. Install with: pip install mne")
    exit(1)

try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
except ImportError:
    print("ERROR: scikit-learn not installed. Install with: pip install scikit-learn")
    exit(1)

# Import original preprocessor for annotation parsing
from preprocess_chbmit_eeg import CHBMITPreprocessor

# Configuration
RAW_DIR = Path("/media/ubuntu/38897C8201702E6D/chbmit_eeg/physionet.org/files/chbmit/1.0.0")
OUTPUT_DIR = Path("data/eeg/seizure_meaningful")
SEGMENT_DURATION = 4.0  # Increased to 4 seconds for better feature extraction
TARGET_SR = 256
TARGET_CHANNELS = 21
PREICTAL_DURATION = 300
INTERICTAL_GAP = 1800  # Reduced to 30 min to get more data

# Number of seizure subtypes to discover
N_SEIZURE_CLUSTERS = 3


class MeaningfulCHBMITPreprocessor(CHBMITPreprocessor):
    """Enhanced preprocessor with meaningful clinical annotations"""

    def __init__(self):
        super().__init__()
        self.feature_extractor = EEGFeatureExtractor(sampling_rate=TARGET_SR)
        self.seizure_features = []  # Store features from seizure segments for clustering
        self.feature_scaler = StandardScaler()

    def extract_and_annotate_segment(self, edf_path: Path, patient_id: str, output_dir: Path) -> dict:
        """
        Extract segments with MEANINGFUL multi-label annotations

        Returns annotations:
        - basic_label: 0=interictal, 1=preictal, 2=ictal (for compatibility)
        - has_spikes: boolean
        - has_sharp_waves: boolean
        - high_synchronization: boolean
        - seizure_subtype: 0,1,2 (discovered via clustering)
        - clinical_pattern: dict of interpretable features
        """

        filename = edf_path.name

        # Get seizure annotations
        if patient_id not in self.seizure_annotations:
            return {'interictal': 0, 'preictal': 0, 'ictal': 0}

        annotations = self.seizure_annotations[patient_id]
        if filename not in annotations['seizures']:
            return {'interictal': 0, 'preictal': 0, 'ictal': 0}

        seizure_times = annotations['seizures'][filename]

        # Load EDF file
        try:
            raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose=False)
        except Exception as e:
            print(f"ERROR: {e}")
            return {'interictal': 0, 'preictal': 0, 'ictal': 0}

        sfreq = raw.info['sfreq']
        n_samples = raw.n_times
        duration = n_samples / sfreq

        channel_picks = self.select_channels(raw)
        samples_per_segment = int(SEGMENT_DURATION * sfreq)
        counts = {'interictal': 0, 'preictal': 0, 'ictal': 0}

        # Process in chunks
        chunk_duration = 60
        chunk_samples = int(chunk_duration * sfreq)

        for chunk_start in range(0, n_samples, chunk_samples):
            chunk_end = min(chunk_start + chunk_samples, n_samples)

            try:
                chunk_data, _ = raw[:, chunk_start:chunk_end]
                chunk_data = chunk_data[channel_picks, :]

                # Resample if needed
                if sfreq != TARGET_SR:
                    from scipy import signal
                    chunk_data = signal.resample(
                        chunk_data,
                        int(chunk_data.shape[1] * TARGET_SR / sfreq),
                        axis=1
                    )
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

            # Extract segments
            chunk_segment_samples = int(SEGMENT_DURATION * chunk_sfreq)

            for seg_start in range(0, chunk_data.shape[1] - chunk_segment_samples, chunk_segment_samples):
                seg_end = seg_start + chunk_segment_samples

                # Calculate time in original file
                start_time = (chunk_start + seg_start * sfreq / chunk_sfreq) / sfreq
                end_time = (chunk_start + seg_end * sfreq / chunk_sfreq) / sfreq

                # Determine basic label (for compatibility)
                basic_label = 0  # interictal

                for seizure in seizure_times:
                    if start_time >= seizure['start'] and end_time <= seizure['end']:
                        basic_label = 2  # ictal
                        break
                    elif start_time >= seizure['start'] - PREICTAL_DURATION and start_time < seizure['start']:
                        basic_label = 1  # preictal
                        break

                # Skip interictal segments too close to seizures
                if basic_label == 0:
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

                # Sample interictal at lower rate (10%) to balance dataset
                if basic_label == 0 and np.random.random() > 0.1:
                    continue

                # Extract segment
                segment_data = chunk_data[:, seg_start:seg_end].astype(np.float32)

                # ===== MEANINGFUL ANNOTATION STARTS HERE =====

                # Extract clinical features
                features = self.feature_extractor.extract_all_features(segment_data)

                # Get clinical annotations
                clinical_annotations = self.feature_extractor.annotate_segment(
                    segment_data,
                    features
                )

                # Store seizure features for later clustering
                if basic_label == 2:  # ictal
                    feature_vector = np.array(list(features.values()))
                    self.seizure_features.append(feature_vector)

                # Create multi-label annotation
                multi_label = {
                    'basic_label': basic_label,
                    'has_spikes': clinical_annotations['has_spikes'],
                    'has_sharp_waves': clinical_annotations['has_sharp_waves'],
                    'high_synchronization': clinical_annotations['high_synchronization'],
                    'high_beta_activity': clinical_annotations['high_beta_activity'],
                    'high_delta_activity': clinical_annotations['high_delta_activity'],
                    'low_complexity': clinical_annotations['low_complexity'],
                    'high_amplitude': clinical_annotations['high_amplitude'],
                    'likely_seizure_pattern': clinical_annotations['likely_seizure_pattern'],
                    'likely_interictal_discharge': clinical_annotations['likely_interictal_discharge'],
                    'seizure_subtype': -1,  # Will be filled after clustering
                }

                # Save data
                label_name = ['interictal', 'preictal', 'ictal'][basic_label]
                counts[label_name] += 1

                segment_id = f"{patient_id}_{filename[:-4]}_{int(start_time):06d}"

                # Save EEG data
                data_path = output_dir / f"{segment_id}.npy"
                np.save(data_path, segment_data)

                # Save features (for later analysis)
                features_path = output_dir / f"{segment_id}_features.npy"
                np.save(features_path, np.array(list(features.values()), dtype=np.float32))

                # Save multi-label annotation
                label_path = output_dir / f"{segment_id}_labels.json"
                with open(label_path, 'w') as f:
                    json.dump(multi_label, f)

        return counts

    def discover_seizure_subtypes(self, output_dir: Path):
        """
        Use unsupervised clustering to discover seizure subtypes

        This groups similar seizure patterns together, which may represent:
        - Different seizure types (focal vs generalized)
        - Different severity levels
        - Different brain regions involved
        """

        print("\n" + "=" * 60)
        print("Discovering Seizure Subtypes via Clustering")
        print("=" * 60)

        if len(self.seizure_features) < N_SEIZURE_CLUSTERS:
            print(f"WARNING: Only {len(self.seizure_features)} seizure segments found")
            print("Skipping clustering...")
            return

        # Convert to array
        X = np.array(self.seizure_features)
        print(f"Clustering {X.shape[0]} seizure segments using {X.shape[1]} features...")

        # Standardize features
        X_scaled = self.feature_scaler.fit_transform(X)

        # Reduce dimensionality for visualization
        pca = PCA(n_components=min(10, X.shape[1]))
        X_pca = pca.fit_transform(X_scaled)

        print(f"PCA explained variance: {pca.explained_variance_ratio_[:3]}")

        # Cluster seizure types
        kmeans = KMeans(n_clusters=N_SEIZURE_CLUSTERS, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_pca)

        print(f"\nSeizure subtype distribution:")
        for i in range(N_SEIZURE_CLUSTERS):
            count = np.sum(clusters == i)
            pct = 100 * count / len(clusters)
            print(f"  Subtype {i}: {count} segments ({pct:.1f}%)")

        # Save clustering model
        clustering_model = {
            'kmeans': kmeans,
            'pca': pca,
            'scaler': self.feature_scaler,
            'feature_names': self.feature_extractor.get_feature_names()
        }

        model_path = output_dir / 'seizure_clustering_model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(clustering_model, f)

        print(f"✓ Clustering model saved to {model_path}")

        # Now update all ictal segments with subtype labels
        self.assign_subtypes_to_segments(output_dir, clustering_model)

    def assign_subtypes_to_segments(self, output_dir: Path, clustering_model: dict):
        """Assign subtype labels to all segments"""

        print("\nAssigning subtypes to segments...")

        # Find all label files
        label_files = list(output_dir.glob("*_labels.json"))

        ictal_count = 0
        for label_file in tqdm(label_files, desc="Updating labels"):
            with open(label_file, 'r') as f:
                labels = json.load(f)

            # Only update ictal segments
            if labels['basic_label'] == 2:
                # Load features
                segment_id = label_file.stem.replace('_labels', '')
                features_file = output_dir / f"{segment_id}_features.npy"

                if features_file.exists():
                    features = np.load(features_file)

                    # Scale and transform
                    features_scaled = clustering_model['scaler'].transform(features.reshape(1, -1))
                    features_pca = clustering_model['pca'].transform(features_scaled)

                    # Predict subtype
                    subtype = int(clustering_model['kmeans'].predict(features_pca)[0])

                    # Update label
                    labels['seizure_subtype'] = subtype
                    ictal_count += 1

                    # Save updated labels
                    with open(label_file, 'w') as f:
                        json.dump(labels, f)

        print(f"✓ Updated {ictal_count} ictal segments with subtypes")

    def process_all_data_meaningful(self):
        """Process all data with meaningful annotations"""

        print("\n" + "=" * 60)
        print("Extracting Segments with Meaningful Annotations")
        print("=" * 60)

        temp_dir = OUTPUT_DIR / "temp_all_segments"
        temp_dir.mkdir(parents=True, exist_ok=True)

        total_counts = {'interictal': 0, 'preictal': 0, 'ictal': 0}

        for patient_id in self.patients:
            print(f"\nProcessing {patient_id}...")

            patient_dir = RAW_DIR / patient_id
            edf_files = sorted(patient_dir.glob("*.edf"))

            for edf_file in edf_files:
                print(f"  {edf_file.name}...", end=" ", flush=True)

                counts = self.extract_and_annotate_segment(edf_file, patient_id, temp_dir)

                for label_name in counts:
                    total_counts[label_name] += counts[label_name]

                total = sum(counts.values())
                print(f"{total} (I:{counts['interictal']}, P:{counts['preictal']}, C:{counts['ictal']})")

        print(f"\n{'='*60}")
        print(f"Total segments: {sum(total_counts.values())}")
        print(f"  Interictal: {total_counts['interictal']}")
        print(f"  Preictal: {total_counts['preictal']}")
        print(f"  Ictal: {total_counts['ictal']}")
        print("=" * 60)

        return temp_dir

    def create_dataset_summary(self, output_dir: Path):
        """Create comprehensive summary of the dataset"""

        print("\n" + "=" * 60)
        print("Creating Dataset Summary")
        print("=" * 60)

        # Analyze all labels
        label_files = list(output_dir.glob("**/train/*_labels.json")) + \
                      list(output_dir.glob("**/val/*_labels.json")) + \
                      list(output_dir.glob("**/test/*_labels.json"))

        summary = {
            'total_segments': len(label_files),
            'basic_labels': {'interictal': 0, 'preictal': 0, 'ictal': 0},
            'clinical_patterns': {
                'has_spikes': 0,
                'has_sharp_waves': 0,
                'high_synchronization': 0,
                'likely_seizure_pattern': 0,
                'likely_interictal_discharge': 0,
            },
            'seizure_subtypes': {f'subtype_{i}': 0 for i in range(N_SEIZURE_CLUSTERS)},
        }

        for label_file in label_files:
            with open(label_file, 'r') as f:
                labels = json.load(f)

            # Count basic labels
            basic_label_name = ['interictal', 'preictal', 'ictal'][labels['basic_label']]
            summary['basic_labels'][basic_label_name] += 1

            # Count clinical patterns
            for key in summary['clinical_patterns']:
                if labels.get(key, False):
                    summary['clinical_patterns'][key] += 1

            # Count subtypes
            if labels.get('seizure_subtype', -1) >= 0:
                summary['seizure_subtypes'][f"subtype_{labels['seizure_subtype']}"] += 1

        # Save summary
        summary_path = output_dir / 'dataset_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        # Print summary
        print(f"\nDataset Summary:")
        print(f"Total segments: {summary['total_segments']}")
        print(f"\nBasic Labels:")
        for label, count in summary['basic_labels'].items():
            pct = 100 * count / summary['total_segments']
            print(f"  {label}: {count} ({pct:.1f}%)")

        print(f"\nClinical Patterns:")
        for pattern, count in summary['clinical_patterns'].items():
            pct = 100 * count / summary['total_segments']
            print(f"  {pattern}: {count} ({pct:.1f}%)")

        print(f"\nSeizure Subtypes:")
        for subtype, count in summary['seizure_subtypes'].items():
            if count > 0:
                print(f"  {subtype}: {count}")

        print(f"\n✓ Summary saved to {summary_path}")


def main():
    preprocessor = MeaningfulCHBMITPreprocessor()

    # Load annotations
    preprocessor.load_all_annotations()

    # Process all data
    temp_dir = preprocessor.process_all_data_meaningful()

    # Discover seizure subtypes via clustering
    preprocessor.discover_seizure_subtypes(temp_dir)

    # Split into train/val/test (reuse parent class method)
    from preprocess_chbmit_eeg import CHBMITPreprocessor
    base_preprocessor = CHBMITPreprocessor()
    base_preprocessor.patients = preprocessor.patients
    base_preprocessor.split_and_save(temp_dir, {})

    # Create summary
    preprocessor.create_dataset_summary(OUTPUT_DIR)

    print("\n" + "=" * 60)
    print("✓ Meaningful preprocessing complete!")
    print("=" * 60)
    print("\nYour dataset now includes:")
    print("1. Multi-label clinical annotations")
    print("2. 38 extracted EEG features per segment")
    print("3. Discovered seizure subtypes")
    print("4. Interpretable pattern labels")
    print("=" * 60)


if __name__ == "__main__":
    main()
