# training/data_loaders.py
"""
Data loaders for MRI segmentation and clinical text datasets.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import nibabel as nib
from pathlib import Path
import json
import logging
from typing import Dict, List, Tuple, Optional, Union
from scipy import ndimage
import random

logger = logging.getLogger(__name__)


class MRISegmentationDataset(Dataset):
    """Dataset for MRI brain segmentation."""

    def __init__(self,
                 data_dir: Path,
                 split: str = 'train',
                 transform: Optional[callable] = None,
                 target_shape: Tuple[int, int, int] = (128, 128, 128),
                 cache_data: bool = False):
        """
        Args:
            data_dir: Root directory containing train/val/test subdirectories
            split: Dataset split ('train', 'val', or 'test')
            transform: Optional transforms to apply
            target_shape: Target shape for MRI volumes
            cache_data: Whether to cache loaded data in memory
        """
        self.data_dir = Path(data_dir) / split
        self.image_dir = self.data_dir / 'images'
        self.mask_dir = self.data_dir / 'masks'
        self.transform = transform
        self.target_shape = target_shape
        self.cache_data = cache_data
        self.cache = {} if cache_data else None

        # Find all image files
        self.image_files = sorted(list(self.image_dir.glob('*.nii.gz')))

        if len(self.image_files) == 0:
            raise ValueError(f"No NIfTI files found in {self.image_dir}")

        logger.info(f"Found {len(self.image_files)} {split} samples in {self.image_dir}")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a sample.

        Returns:
            image: Tensor of shape (1, D, H, W)
            mask: Tensor of shape (D, H, W) with class labels
        """
        # Check cache first
        if self.cache_data and idx in self.cache:
            return self.cache[idx]

        # Load image
        image_path = self.image_files[idx]
        mask_path = self.mask_dir / image_path.name.replace('.nii.gz', '_mask.nii.gz')

        if not mask_path.exists():
            # Try without _mask suffix
            mask_path = self.mask_dir / image_path.name

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for {image_path.name}")

        # Load NIfTI files
        image = nib.load(str(image_path)).get_fdata()
        mask = nib.load(str(mask_path)).get_fdata()

        # Resize to target shape
        image = self._resize_volume(image, self.target_shape)
        mask = self._resize_volume(mask, self.target_shape, is_mask=True)

        # Normalize image
        image = self._normalize(image)

        # Apply transforms
        if self.transform:
            image, mask = self.transform(image, mask)

        # Convert to tensors
        image = torch.from_numpy(image).unsqueeze(0).float()  # Add channel dimension
        mask = torch.from_numpy(mask).long()

        # Cache if enabled
        if self.cache_data:
            self.cache[idx] = (image, mask)

        return image, mask

    def _resize_volume(self,
                       volume: np.ndarray,
                       target_shape: Tuple[int, int, int],
                       is_mask: bool = False) -> np.ndarray:
        """Resize volume to target shape."""
        if volume.shape == target_shape:
            return volume

        zoom_factors = [t / s for t, s in zip(target_shape, volume.shape)]

        if is_mask:
            # Use nearest neighbor for masks to preserve labels
            volume = ndimage.zoom(volume, zoom_factors, order=0)
        else:
            # Use cubic interpolation for images
            volume = ndimage.zoom(volume, zoom_factors, order=3)

        return volume

    def _normalize(self, image: np.ndarray) -> np.ndarray:
        """Normalize image intensity to [0, 1]."""
        image = image.astype(np.float32)

        # Clip outliers (1st and 99th percentile)
        p1, p99 = np.percentile(image, (1, 99))
        image = np.clip(image, p1, p99)

        # Normalize to [0, 1]
        if image.max() > image.min():
            image = (image - image.min()) / (image.max() - image.min())

        return image


class MRIAugmentation:
    """Data augmentation for MRI volumes."""

    def __init__(self,
                 rotation_range: float = 15.0,
                 flip_probability: float = 0.5,
                 intensity_shift: float = 0.1,
                 elastic_deform: bool = False):
        """
        Args:
            rotation_range: Maximum rotation angle in degrees
            flip_probability: Probability of random flipping
            intensity_shift: Maximum intensity shift ratio
            elastic_deform: Whether to apply elastic deformation
        """
        self.rotation_range = rotation_range
        self.flip_probability = flip_probability
        self.intensity_shift = intensity_shift
        self.elastic_deform = elastic_deform

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply augmentations."""
        # Random rotation
        if self.rotation_range > 0:
            angle = random.uniform(-self.rotation_range, self.rotation_range)
            image = ndimage.rotate(image, angle, axes=(0, 1), reshape=False, order=3)
            mask = ndimage.rotate(mask, angle, axes=(0, 1), reshape=False, order=0)

        # Random flip
        if random.random() < self.flip_probability:
            axis = random.choice([0, 1, 2])
            image = np.flip(image, axis).copy()
            mask = np.flip(mask, axis).copy()

        # Intensity shift
        if self.intensity_shift > 0:
            shift = random.uniform(-self.intensity_shift, self.intensity_shift)
            image = np.clip(image + shift, 0, 1)

        return image, mask


class ClinicalTextDataset(Dataset):
    """Dataset for clinical diagnostic text."""

    def __init__(self,
                 data_file: Path,
                 tokenizer,
                 max_length: int = 1024,
                 include_diagnosis: bool = True):
        """
        Args:
            data_file: Path to JSONL file
            tokenizer: Tokenizer for text encoding
            max_length: Maximum sequence length
            include_diagnosis: Whether to include diagnosis in training
        """
        self.data_file = Path(data_file)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.include_diagnosis = include_diagnosis

        # Load all samples
        self.samples = []
        with open(self.data_file, 'r') as f:
            for line in f:
                if line.strip():
                    self.samples.append(json.loads(line))

        logger.info(f"Loaded {len(self.samples)} samples from {self.data_file}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sample."""
        sample = self.samples[idx]

        # Format input text
        input_text = self._format_input(sample)

        # Format target text (diagnosis)
        if self.include_diagnosis:
            target_text = self._format_target(sample)
            full_text = input_text + "\n\n" + target_text
        else:
            full_text = input_text

        # Tokenize
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Create labels for causal language modeling
        labels = encoding['input_ids'].clone()

        # Mask padding tokens in labels
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': labels.squeeze(0)
        }

    def _format_input(self, sample: Dict) -> str:
        """Format input text from sample."""
        parts = []

        # Patient info
        if 'patient_info' in sample:
            info = sample['patient_info']
            parts.append(f"Patient: {info.get('age', 'unknown')} year old {info.get('gender', 'unknown')}")

            if 'medical_history' in info:
                history = info['medical_history']
                if isinstance(history, list):
                    history = ', '.join(history)
                parts.append(f"Medical History: {history}")

        # Symptoms
        if 'symptoms' in sample:
            symptoms = sample['symptoms']
            if isinstance(symptoms, list):
                symptoms = ', '.join(symptoms)
            parts.append(f"Symptoms: {symptoms}")

        # Lab results
        if 'lab_results' in sample:
            lab_parts = []
            for key, value in sample['lab_results'].items():
                lab_parts.append(f"{key}: {value}")
            parts.append(f"Lab Results: {', '.join(lab_parts)}")

        # Imaging notes
        if 'imaging_notes' in sample:
            parts.append(f"Imaging: {sample['imaging_notes']}")

        return "\n".join(parts)

    def _format_target(self, sample: Dict) -> str:
        """Format target diagnosis text."""
        if 'diagnosis' not in sample:
            return ""

        diagnosis = sample['diagnosis']

        if isinstance(diagnosis, str):
            return f"DIAGNOSIS:\n{diagnosis}"

        # If diagnosis is a structured dict
        parts = []

        if 'primary' in diagnosis:
            parts.append(f"PRIMARY DIAGNOSIS:\n{diagnosis['primary']}")

        if 'differential' in diagnosis:
            diff = diagnosis['differential']
            if isinstance(diff, list):
                diff = '\n'.join([f"- {d}" for d in diff])
            parts.append(f"\nDIFFERENTIAL DIAGNOSIS:\n{diff}")

        if 'reasoning' in diagnosis:
            parts.append(f"\nREASONING:\n{diagnosis['reasoning']}")

        return "\n".join(parts)


def collate_clinical_batch(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Collate function for clinical text batches."""
    return {
        'input_ids': torch.stack([item['input_ids'] for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        'labels': torch.stack([item['labels'] for item in batch])
    }


def create_mri_dataloader(data_dir: Path,
                          split: str,
                          batch_size: int,
                          num_workers: int = 4,
                          shuffle: bool = True,
                          augment: bool = True) -> DataLoader:
    """
    Create DataLoader for MRI segmentation.

    Args:
        data_dir: Root data directory
        split: Dataset split
        batch_size: Batch size
        num_workers: Number of data loading workers
        shuffle: Whether to shuffle data
        augment: Whether to apply augmentation

    Returns:
        DataLoader instance
    """
    transform = MRIAugmentation() if augment and split == 'train' else None

    dataset = MRISegmentationDataset(
        data_dir=data_dir,
        split=split,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == 'train')
    )

    return dataloader


def create_clinical_dataloader(data_file: Path,
                               tokenizer,
                               batch_size: int,
                               num_workers: int = 4,
                               shuffle: bool = True) -> DataLoader:
    """
    Create DataLoader for clinical text.

    Args:
        data_file: Path to JSONL file
        tokenizer: Text tokenizer
        batch_size: Batch size
        num_workers: Number of workers
        shuffle: Whether to shuffle

    Returns:
        DataLoader instance
    """
    dataset = ClinicalTextDataset(
        data_file=data_file,
        tokenizer=tokenizer
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_clinical_batch,
        pin_memory=True
    )

    return dataloader
