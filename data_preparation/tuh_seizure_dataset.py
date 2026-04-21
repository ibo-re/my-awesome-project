#!/usr/bin/env python3
"""
PyTorch Dataset Loader for Preprocessed TUH Seizure Data

This dataset loader works with the preprocessed TUH Seizure data created by
prepare_tuh_seizure.py and is compatible with the training pipeline.

Usage:
    from data_preparation.tuh_seizure_dataset import TUHSeizureDataset

    dataset = TUHSeizureDataset(
        manifest_path='data/tuh_seizure_processed/manifest.jsonl',
        split='train',
        augment=True
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4
    )
"""

import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TUHSeizureDataset(Dataset):
    """
    PyTorch Dataset for preprocessed TUH Seizure data.

    Loads preprocessed segments from NPZ files created by prepare_tuh_seizure.py.

    Args:
        manifest_path: Path to manifest.jsonl file
        data_dir: Directory containing processed NPZ files (default: parent of manifest)
        split: Dataset split - 'train', 'val', or 'test'
        train_ratio: Ratio of data to use for training (default: 0.7)
        val_ratio: Ratio of data to use for validation (default: 0.15)
        test_ratio: Ratio of data to use for testing (default: 0.15)
        patient_split: If True, split by patients (no patient overlap between splits)
        augment: Apply data augmentation (only for train split)
        balance: Balance seizure/normal samples
        seed: Random seed for reproducibility
    """

    def __init__(
        self,
        manifest_path: str,
        data_dir: Optional[str] = None,
        split: str = 'train',
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        patient_split: bool = True,
        augment: bool = False,
        balance: bool = False,
        seed: int = 42
    ):
        self.manifest_path = Path(manifest_path)
        self.data_dir = Path(data_dir) if data_dir else self.manifest_path.parent
        self.split = split
        self.augment = augment and (split == 'train')
        self.balance = balance
        self.seed = seed

        # Load manifest
        self.manifest = self._load_manifest()

        # Create splits
        self.samples = self._create_split(
            train_ratio, val_ratio, test_ratio, patient_split
        )

        # Balance dataset if requested
        if self.balance:
            self.samples = self._balance_samples()

        logger.info(f"{split} split: {len(self.samples)} samples")

        # Print label distribution
        labels = [s['label'] for s in self.samples]
        n_seizure = sum(1 for l in labels if l == 1)
        n_normal = sum(1 for l in labels if l == 0)
        logger.info(f"  Normal: {n_normal} ({100*n_normal/len(labels):.1f}%)")
        logger.info(f"  Seizure: {n_seizure} ({100*n_seizure/len(labels):.1f}%)")

    def _load_manifest(self) -> List[Dict]:
        """Load manifest file."""
        manifest = []
        with open(self.manifest_path, 'r') as f:
            for line in f:
                if line.strip():
                    manifest.append(json.loads(line))
        logger.info(f"Loaded manifest with {len(manifest)} files")
        return manifest

    def _create_split(
        self,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
        patient_split: bool
    ) -> List[Dict]:
        """
        Create train/val/test split.

        If patient_split=True, ensures no patient overlap between splits.
        Otherwise, randomly splits all segments.
        """
        random.seed(self.seed)
        np.random.seed(self.seed)

        all_samples = []

        if patient_split:
            # Group by patient
            patient_files = {}
            for item in self.manifest:
                patient_id = item['patient_id']
                if patient_id not in patient_files:
                    patient_files[patient_id] = []
                patient_files[patient_id].append(item)

            # Split patients
            patients = list(patient_files.keys())
            random.shuffle(patients)

            n_patients = len(patients)
            n_train = int(n_patients * train_ratio)
            n_val = int(n_patients * val_ratio)

            train_patients = patients[:n_train]
            val_patients = patients[n_train:n_train + n_val]
            test_patients = patients[n_train + n_val:]

            logger.info(f"Patient split: {len(train_patients)} train, "
                       f"{len(val_patients)} val, {len(test_patients)} test")

            # Select files for this split
            if self.split == 'train':
                selected_patients = train_patients
            elif self.split == 'val':
                selected_patients = val_patients
            else:  # test
                selected_patients = test_patients

            files_for_split = []
            for patient in selected_patients:
                files_for_split.extend(patient_files[patient])

        else:
            # Random split of all files
            files = self.manifest.copy()
            random.shuffle(files)

            n_files = len(files)
            n_train = int(n_files * train_ratio)
            n_val = int(n_files * val_ratio)

            if self.split == 'train':
                files_for_split = files[:n_train]
            elif self.split == 'val':
                files_for_split = files[n_train:n_train + n_val]
            else:  # test
                files_for_split = files[n_train + n_val:]

        # Load all segments from selected files
        for file_info in files_for_split:
            npz_path = self.data_dir / "segments" / file_info['output_file']

            if not npz_path.exists():
                logger.warning(f"File not found: {npz_path}")
                continue

            try:
                data = np.load(npz_path, allow_pickle=True)
                segments = data['segments']
                labels = data['labels']

                for i in range(len(segments)):
                    all_samples.append({
                        'file_path': str(npz_path),
                        'segment_idx': i,
                        'label': int(labels[i]),
                        'patient_id': file_info['patient_id']
                    })

            except Exception as e:
                logger.warning(f"Error loading {npz_path}: {e}")

        return all_samples

    def _balance_samples(self) -> List[Dict]:
        """Balance seizure and normal samples by undersampling majority class."""
        seizure_samples = [s for s in self.samples if s['label'] == 1]
        normal_samples = [s for s in self.samples if s['label'] == 0]

        n_seizure = len(seizure_samples)
        n_normal = len(normal_samples)

        logger.info(f"Before balancing: {n_normal} normal, {n_seizure} seizure")

        # Undersample majority class
        if n_normal > n_seizure:
            random.seed(self.seed)
            normal_samples = random.sample(normal_samples, n_seizure)
        elif n_seizure > n_normal:
            random.seed(self.seed)
            seizure_samples = random.sample(seizure_samples, n_normal)

        balanced = seizure_samples + normal_samples
        random.shuffle(balanced)

        logger.info(f"After balancing: {len(balanced)} total samples")

        return balanced

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.

        Returns:
            Dictionary with:
                - eeg: EEG segment (n_channels, n_samples)
                - label: Binary label (0=normal, 1=seizure)
                - patient_id: Patient ID
        """
        sample = self.samples[idx]

        # Load segment from NPZ file
        data = np.load(sample['file_path'], allow_pickle=True)
        segment = data['segments'][sample['segment_idx']]
        label = sample['label']

        # Apply augmentation if enabled
        if self.augment:
            segment = self._augment_eeg(segment)

        # Convert to tensor
        eeg = torch.from_numpy(segment).float()
        label = torch.tensor(label, dtype=torch.long)

        return {
            'eeg': eeg,
            'label': label,
            'patient_id': sample['patient_id']
        }

    def _augment_eeg(self, eeg: np.ndarray) -> np.ndarray:
        """
        Apply data augmentation to EEG signal.

        Augmentations:
        - Random amplitude scaling
        - Gaussian noise addition
        - Temporal shift
        - Channel dropout

        Args:
            eeg: EEG segment (n_channels, n_samples)

        Returns:
            Augmented EEG segment
        """
        # Random amplitude scaling (80%-120%)
        if random.random() < 0.5:
            scale = random.uniform(0.8, 1.2)
            eeg = eeg * scale

        # Add Gaussian noise
        if random.random() < 0.3:
            noise_level = random.uniform(0.01, 0.05) * np.std(eeg)
            noise = np.random.randn(*eeg.shape) * noise_level
            eeg = eeg + noise

        # Temporal shift
        if random.random() < 0.3:
            shift = random.randint(-128, 128)  # Shift up to 0.5 seconds at 256Hz
            eeg = np.roll(eeg, shift, axis=1)

        # Channel dropout (randomly zero out 1-2 channels)
        if random.random() < 0.2:
            n_dropout = random.randint(1, 2)
            channels_to_drop = random.sample(range(eeg.shape[0]), n_dropout)
            eeg[channels_to_drop, :] = 0

        return eeg


class TUHSeizureMultimodalDataset(Dataset):
    """
    Multimodal dataset combining EEG with clinical text.

    This extends TUHSeizureDataset to include clinical notes for multimodal training.

    Args:
        manifest_path: Path to manifest.jsonl
        clinical_text_path: Path to JSONL file with clinical notes
        tokenizer: HuggingFace tokenizer for text encoding
        max_length: Maximum text sequence length
        **kwargs: Additional arguments passed to TUHSeizureDataset
    """

    def __init__(
        self,
        manifest_path: str,
        clinical_text_path: str,
        tokenizer=None,
        max_length: int = 256,
        **kwargs
    ):
        # Initialize base EEG dataset
        self.eeg_dataset = TUHSeizureDataset(manifest_path, **kwargs)

        self.tokenizer = tokenizer
        self.max_length = max_length

        # Load clinical text
        self.clinical_texts = self._load_clinical_texts(clinical_text_path)

    def _load_clinical_texts(self, text_path: str) -> Dict[str, str]:
        """
        Load clinical text notes mapped by patient ID.

        Args:
            text_path: Path to JSONL file with clinical notes

        Returns:
            Dictionary mapping patient_id to clinical text
        """
        texts = {}
        text_path = Path(text_path)

        if not text_path.exists():
            logger.warning(f"Clinical text file not found: {text_path}")
            return texts

        with open(text_path, 'r') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    patient_id = data.get('patient_id')
                    text = data.get('clinical_text', 'No clinical information available.')

                    if patient_id:
                        texts[patient_id] = text

        logger.info(f"Loaded clinical text for {len(texts)} patients")
        return texts

    def __len__(self) -> int:
        return len(self.eeg_dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get multimodal sample (EEG + clinical text).

        Returns:
            Dictionary with:
                - eeg: EEG segment
                - input_ids: Tokenized text input IDs
                - attention_mask: Text attention mask
                - label: Binary label
                - patient_id: Patient ID
        """
        # Get EEG sample
        sample = self.eeg_dataset[idx]

        patient_id = sample['patient_id']

        # Get clinical text for this patient
        text = self.clinical_texts.get(
            patient_id,
            "Patient information not available."
        )

        # Tokenize text
        if self.tokenizer:
            tokens = self.tokenizer(
                text,
                padding='max_length',
                max_length=self.max_length,
                truncation=True,
                return_tensors='pt'
            )
            input_ids = tokens['input_ids'].squeeze(0)
            attention_mask = tokens['attention_mask'].squeeze(0)
        else:
            # Dummy tokens if no tokenizer
            input_ids = torch.zeros(self.max_length, dtype=torch.long)
            attention_mask = torch.zeros(self.max_length, dtype=torch.long)

        return {
            'eeg': sample['eeg'],
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'label': sample['label'],
            'patient_id': patient_id
        }


def create_dataloaders(
    manifest_path: str,
    batch_size: int = 32,
    num_workers: int = 4,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    patient_split: bool = True,
    balance_train: bool = False,
    augment_train: bool = True,
    seed: int = 42
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train/val/test dataloaders for TUH Seizure dataset.

    Args:
        manifest_path: Path to manifest.jsonl
        batch_size: Batch size
        num_workers: Number of dataloader workers
        train_ratio: Training data ratio
        val_ratio: Validation data ratio
        test_ratio: Test data ratio
        patient_split: Split by patients (avoid patient overlap)
        balance_train: Balance training set
        augment_train: Augment training data
        seed: Random seed

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    from torch.utils.data import DataLoader

    # Create datasets
    train_dataset = TUHSeizureDataset(
        manifest_path=manifest_path,
        split='train',
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        patient_split=patient_split,
        augment=augment_train,
        balance=balance_train,
        seed=seed
    )

    val_dataset = TUHSeizureDataset(
        manifest_path=manifest_path,
        split='val',
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        patient_split=patient_split,
        augment=False,
        balance=False,
        seed=seed
    )

    test_dataset = TUHSeizureDataset(
        manifest_path=manifest_path,
        split='test',
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        patient_split=patient_split,
        augment=False,
        balance=False,
        seed=seed
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description='Test TUH Seizure dataset loader')
    parser.add_argument('--manifest', type=str, required=True,
                       help='Path to manifest.jsonl')
    parser.add_argument('--batch_size', type=int, default=8)

    args = parser.parse_args()

    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        manifest_path=args.manifest,
        batch_size=args.batch_size
    )

    # Test loading a batch
    batch = next(iter(train_loader))
    print("\nSample batch:")
    print(f"  EEG shape: {batch['eeg'].shape}")
    print(f"  Labels shape: {batch['label'].shape}")
    print(f"  Labels: {batch['label']}")
