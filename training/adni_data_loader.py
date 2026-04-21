#!/usr/bin/env python3
"""
ADNI Data Loader - Direct loading from ADNI folder structure

Reads images directly from your ADNI download folder and matches with ADNIMERGE labels.
NO preprocessing or file copying needed!

Your ADNI structure:
    Clinical_T1w.../ADNI/002_S_0619/MP-RAGE.../2006-12-13.../I33170/*.dcm
                        └────┬────┘
                        Matches PTID in ADNIMERGE.csv

Usage:
    from training.adni_data_loader import create_adni_dataloader

    train_loader = create_adni_dataloader(
        image_dir='/path/to/Clinical_T1w_Imaging_Cohort',
        adnimerge_csv='data/raw/ADNIMERGE.csv',
        split='train',
        batch_size=4
    )

    for images, labels in train_loader:
        # images: (B, 1, D, H, W) tensor
        # labels: dict with 'diagnosis', 'age', 'mmse', etc.
        ...
"""

import re
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from scipy import ndimage

try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ADNIDirectDataset(Dataset):
    """
    Dataset that loads ADNI images directly from original folder structure.
    Matches with ADNIMERGE labels on-the-fly.
    """

    def __init__(
        self,
        image_dir: str,
        adnimerge_csv: str,
        split: str = 'train',
        split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        target_shape: Tuple[int, int, int] = (128, 128, 128),
        diagnosis_filter: List[str] = None,
        seed: int = 42
    ):
        """
        Args:
            image_dir: Path to ADNI image directory (e.g., Clinical_T1w_Imaging_Cohort)
            adnimerge_csv: Path to ADNIMERGE.csv
            split: 'train', 'val', or 'test'
            split_ratio: Train/val/test ratios
            target_shape: Target volume shape
            diagnosis_filter: Only include these diagnoses (e.g., ['CN', 'AD'])
            seed: Random seed for splitting
        """
        self.image_dir = Path(image_dir)
        self.target_shape = target_shape
        self.split = split

        # Load ADNIMERGE
        logger.info(f"Loading ADNIMERGE from {adnimerge_csv}")
        self.adnimerge = pd.read_csv(adnimerge_csv)

        # Create PTID -> info lookup
        self.subject_info = self._build_subject_lookup()

        # Find all subjects with images
        logger.info(f"Scanning for images in {image_dir}")
        self.subject_images = self._find_subject_images()

        # Match subjects that have both images AND labels
        self.matched_subjects = self._match_subjects(diagnosis_filter)
        logger.info(f"Found {len(self.matched_subjects)} subjects with images and labels")

        # Split into train/val/test
        self.samples = self._create_split(split, split_ratio, seed)
        logger.info(f"{split} set: {len(self.samples)} samples")

        # Show diagnosis distribution
        dx_counts = defaultdict(int)
        for s in self.samples:
            dx_counts[s['diagnosis']] += 1
        logger.info(f"Diagnosis distribution: {dict(dx_counts)}")

    def _build_subject_lookup(self) -> Dict[str, Dict]:
        """Build lookup from PTID to subject info."""
        lookup = {}

        for _, row in self.adnimerge.iterrows():
            ptid = row.get('PTID')
            if pd.isna(ptid):
                continue

            ptid = str(ptid)

            # Get diagnosis
            dx = row.get('DX', row.get('DX_bl'))
            if pd.isna(dx):
                continue
            dx = self._standardize_diagnosis(str(dx))
            if dx == 'Unknown':
                continue

            # Only keep baseline or first visit per subject
            if ptid in lookup:
                continue

            lookup[ptid] = {
                'ptid': ptid,
                'diagnosis': dx,
                'age': float(row['AGE']) if 'AGE' in row and pd.notna(row['AGE']) else None,
                'gender': self._get_gender(row),
                'mmse': float(row['MMSE']) if 'MMSE' in row and pd.notna(row['MMSE']) else None,
                'cdr': float(row['CDRSB']) if 'CDRSB' in row and pd.notna(row['CDRSB']) else None,
            }

        logger.info(f"Found {len(lookup)} subjects in ADNIMERGE")
        return lookup

    def _standardize_diagnosis(self, dx: str) -> str:
        """Standardize diagnosis to CN/MCI/AD."""
        dx = dx.strip().upper()
        if dx in ['CN', 'NORMAL', 'NL']:
            return 'CN'
        elif dx in ['MCI', 'LMCI', 'EMCI', 'SMC']:
            return 'MCI'
        elif dx in ['AD', 'DEMENTIA']:
            return 'AD'
        return 'Unknown'

    def _get_gender(self, row) -> str:
        """Get standardized gender."""
        val = row.get('PTGENDER')
        if pd.isna(val):
            return 'Unknown'
        val = str(val).strip().upper()
        if val in ['M', 'MALE', '1']:
            return 'Male'
        elif val in ['F', 'FEMALE', '2']:
            return 'Female'
        return 'Unknown'

    def _find_subject_images(self) -> Dict[str, Path]:
        """Find one image per subject in ADNI folder structure."""
        subject_images = {}
        subject_pattern = re.compile(r'(\d{3}_S_\d{4,5})')

        # Find all DICOM/NIfTI files
        for ext in ['*.dcm', '*.nii', '*.nii.gz']:
            for filepath in self.image_dir.rglob(ext):
                path_str = str(filepath)
                match = subject_pattern.search(path_str)
                if match:
                    ptid = match.group(1)
                    # Keep first found image per subject (or prefer MP-RAGE)
                    if ptid not in subject_images:
                        subject_images[ptid] = filepath
                    elif 'MPRAGE' in path_str.upper() or 'MP-RAGE' in path_str.upper():
                        subject_images[ptid] = filepath

        logger.info(f"Found images for {len(subject_images)} subjects")
        return subject_images

    def _match_subjects(self, diagnosis_filter: List[str] = None) -> List[Dict]:
        """Match subjects that have both images and ADNIMERGE labels."""
        matched = []

        for ptid, image_path in self.subject_images.items():
            if ptid in self.subject_info:
                info = self.subject_info[ptid].copy()
                info['image_path'] = image_path

                # Apply diagnosis filter
                if diagnosis_filter and info['diagnosis'] not in diagnosis_filter:
                    continue

                matched.append(info)

        return matched

    def _create_split(self, split: str, ratios: Tuple, seed: int) -> List[Dict]:
        """Create train/val/test split stratified by diagnosis."""
        np.random.seed(seed)

        # Group by diagnosis
        by_dx = defaultdict(list)
        for subject in self.matched_subjects:
            by_dx[subject['diagnosis']].append(subject)

        splits = {'train': [], 'val': [], 'test': []}

        for dx, subjects in by_dx.items():
            indices = np.random.permutation(len(subjects))
            n_train = int(len(indices) * ratios[0])
            n_val = int(len(indices) * ratios[1])

            for i, idx in enumerate(indices):
                if i < n_train:
                    splits['train'].append(subjects[idx])
                elif i < n_train + n_val:
                    splits['val'].append(subjects[idx])
                else:
                    splits['test'].append(subjects[idx])

        return splits[split]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        """
        Get a sample.

        Returns:
            image: Tensor (1, D, H, W)
            label: Dict with diagnosis, age, gender, mmse, etc.
        """
        sample = self.samples[idx]
        image_path = sample['image_path']

        # Load image
        image = self._load_image(image_path)

        # Resize
        image = self._resize(image, self.target_shape)

        # Normalize
        image = self._normalize(image)

        # To tensor
        image = torch.from_numpy(image).unsqueeze(0).float()

        # Label
        label = {
            'diagnosis': sample['diagnosis'],
            'diagnosis_idx': {'CN': 0, 'MCI': 1, 'AD': 2}.get(sample['diagnosis'], -1),
            'age': sample.get('age'),
            'gender': sample.get('gender'),
            'mmse': sample.get('mmse'),
            'ptid': sample['ptid']
        }

        return image, label

    def _load_image(self, path: Path) -> np.ndarray:
        """Load image from DICOM or NIfTI."""
        path = Path(path)

        if str(path).endswith('.dcm'):
            # DICOM - load all slices in directory
            return self._load_dicom_series(path.parent)
        else:
            # NIfTI
            if not HAS_NIBABEL:
                raise ImportError("nibabel required: pip install nibabel")
            return nib.load(str(path)).get_fdata()

    def _load_dicom_series(self, dicom_dir: Path) -> np.ndarray:
        """Load DICOM series from directory."""
        if not HAS_PYDICOM:
            raise ImportError("pydicom required: pip install pydicom")

        slices = []
        for dcm_file in sorted(dicom_dir.glob('*.dcm')):
            ds = pydicom.dcmread(str(dcm_file))
            slices.append(ds.pixel_array)

        if not slices:
            raise ValueError(f"No DICOM slices found in {dicom_dir}")

        return np.stack(slices, axis=-1).astype(np.float32)

    def _resize(self, volume: np.ndarray, target: Tuple) -> np.ndarray:
        """Resize volume to target shape."""
        if volume.shape == target:
            return volume
        zoom_factors = [t / s for t, s in zip(target, volume.shape)]
        return ndimage.zoom(volume, zoom_factors, order=1)

    def _normalize(self, image: np.ndarray) -> np.ndarray:
        """Normalize to [0, 1]."""
        image = image.astype(np.float32)
        p1, p99 = np.percentile(image, (1, 99))
        image = np.clip(image, p1, p99)
        if image.max() > image.min():
            image = (image - image.min()) / (image.max() - image.min())
        return image


def create_adni_dataloader(
    image_dir: str,
    adnimerge_csv: str,
    split: str = 'train',
    batch_size: int = 4,
    num_workers: int = 4,
    **kwargs
) -> DataLoader:
    """
    Create DataLoader for ADNI data.

    Args:
        image_dir: Path to ADNI images folder
        adnimerge_csv: Path to ADNIMERGE.csv
        split: 'train', 'val', or 'test'
        batch_size: Batch size
        num_workers: Number of data loading workers

    Returns:
        DataLoader
    """
    dataset = ADNIDirectDataset(
        image_dir=image_dir,
        adnimerge_csv=adnimerge_csv,
        split=split,
        **kwargs
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True
    )


# Simple test
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', required=True)
    parser.add_argument('--adnimerge', required=True)
    args = parser.parse_args()

    # Test loading
    loader = create_adni_dataloader(
        image_dir=args.image_dir,
        adnimerge_csv=args.adnimerge,
        split='train',
        batch_size=2
    )

    print(f"\nDataset size: {len(loader.dataset)}")
    print(f"Batches: {len(loader)}")

    # Get one batch
    images, labels = next(iter(loader))
    print(f"\nBatch shape: {images.shape}")
    print(f"Labels: {labels}")
