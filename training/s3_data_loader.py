#!/usr/bin/env python3
"""
S3 Data Loader for ADNI MRI Images

Load MRI images directly from S3 for training without downloading the entire dataset locally.

Requirements:
    pip install boto3 s3fs

Setup:
    1. Configure AWS credentials:
       - AWS_ACCESS_KEY_ID
       - AWS_SECRET_ACCESS_KEY
       - AWS_DEFAULT_REGION

    2. Upload data to S3:
       python training/s3_data_loader.py upload \
           --local_dir data/mri_segmentation \
           --bucket my-adni-bucket \
           --prefix mri_data

    3. Use in training:
       python training/train_unet3d.py \
           --data_source s3 \
           --s3_bucket my-adni-bucket \
           --s3_prefix mri_data

Usage:
    # Upload local data to S3
    python training/s3_data_loader.py upload \
        --local_dir data/mri_segmentation \
        --bucket your-bucket-name \
        --prefix adni/mri

    # Test S3 connection
    python training/s3_data_loader.py test \
        --bucket your-bucket-name \
        --prefix adni/mri
"""

import os
import io
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

try:
    import boto3
    from botocore.exceptions import ClientError
    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False

try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False

from scipy import ndimage

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class S3Client:
    """S3 client wrapper for data operations."""

    def __init__(self,
                 bucket: str,
                 prefix: str = '',
                 region: str = None,
                 access_key: str = None,
                 secret_key: str = None):
        """
        Initialize S3 client.

        Args:
            bucket: S3 bucket name
            prefix: Prefix path in bucket
            region: AWS region (optional, uses default)
            access_key: AWS access key (optional, uses env/config)
            secret_key: AWS secret key (optional, uses env/config)
        """
        if not HAS_BOTO3:
            raise ImportError("boto3 is required. Install with: pip install boto3")

        self.bucket = bucket
        self.prefix = prefix.strip('/')

        # Initialize S3 client
        session_kwargs = {}
        if region:
            session_kwargs['region_name'] = region
        if access_key and secret_key:
            session_kwargs['aws_access_key_id'] = access_key
            session_kwargs['aws_secret_access_key'] = secret_key

        self.s3 = boto3.client('s3', **session_kwargs)
        self.s3_resource = boto3.resource('s3', **session_kwargs)

        logger.info(f"Initialized S3 client for bucket: {bucket}")

    def _get_full_key(self, key: str) -> str:
        """Get full S3 key with prefix."""
        if self.prefix:
            return f"{self.prefix}/{key}"
        return key

    def list_files(self, path: str = '', extension: str = None) -> List[str]:
        """
        List files in S3 path.

        Args:
            path: Subdirectory path
            extension: Filter by file extension (e.g., '.nii.gz')

        Returns:
            List of file keys
        """
        full_prefix = self._get_full_key(path)
        if full_prefix and not full_prefix.endswith('/'):
            full_prefix += '/'

        files = []
        paginator = self.s3.get_paginator('list_objects_v2')

        for page in paginator.paginate(Bucket=self.bucket, Prefix=full_prefix):
            for obj in page.get('Contents', []):
                key = obj['Key']
                if extension is None or key.endswith(extension):
                    # Return relative path from prefix
                    rel_key = key[len(self.prefix):].lstrip('/') if self.prefix else key
                    files.append(rel_key)

        return files

    def download_file(self, key: str) -> bytes:
        """
        Download file from S3 to memory.

        Args:
            key: File key (relative to prefix)

        Returns:
            File contents as bytes
        """
        full_key = self._get_full_key(key)
        response = self.s3.get_object(Bucket=self.bucket, Key=full_key)
        return response['Body'].read()

    def download_file_to_path(self, key: str, local_path: Path) -> None:
        """Download file from S3 to local path."""
        full_key = self._get_full_key(key)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self.s3.download_file(self.bucket, full_key, str(local_path))

    def upload_file(self, local_path: Path, key: str) -> None:
        """
        Upload file to S3.

        Args:
            local_path: Local file path
            key: S3 key (relative to prefix)
        """
        full_key = self._get_full_key(key)
        self.s3.upload_file(str(local_path), self.bucket, full_key)

    def upload_directory(self,
                         local_dir: Path,
                         s3_path: str = '',
                         extensions: List[str] = None,
                         max_workers: int = 10) -> int:
        """
        Upload entire directory to S3.

        Args:
            local_dir: Local directory path
            s3_path: S3 subdirectory path
            extensions: List of file extensions to upload (None = all)
            max_workers: Number of parallel upload threads

        Returns:
            Number of files uploaded
        """
        local_dir = Path(local_dir)
        files_to_upload = []

        for file_path in local_dir.rglob('*'):
            if file_path.is_file():
                if extensions is None or any(str(file_path).endswith(ext) for ext in extensions):
                    rel_path = file_path.relative_to(local_dir)
                    s3_key = f"{s3_path}/{rel_path}" if s3_path else str(rel_path)
                    files_to_upload.append((file_path, s3_key))

        logger.info(f"Uploading {len(files_to_upload)} files to S3...")

        uploaded = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.upload_file, local_path, s3_key): (local_path, s3_key)
                for local_path, s3_key in files_to_upload
            }

            for future in as_completed(futures):
                local_path, s3_key = futures[future]
                try:
                    future.result()
                    uploaded += 1
                    if uploaded % 10 == 0:
                        logger.info(f"Uploaded {uploaded}/{len(files_to_upload)} files")
                except Exception as e:
                    logger.error(f"Failed to upload {local_path}: {e}")

        logger.info(f"Upload complete: {uploaded}/{len(files_to_upload)} files")
        return uploaded

    def file_exists(self, key: str) -> bool:
        """Check if file exists in S3."""
        try:
            full_key = self._get_full_key(key)
            self.s3.head_object(Bucket=self.bucket, Key=full_key)
            return True
        except ClientError:
            return False


class S3MRIDataset(Dataset):
    """MRI Dataset that loads images from S3."""

    def __init__(self,
                 s3_client: S3Client,
                 split: str = 'train',
                 target_shape: Tuple[int, int, int] = (128, 128, 128),
                 cache_locally: bool = True,
                 local_cache_dir: str = '/tmp/adni_cache',
                 transform=None):
        """
        Initialize S3 MRI Dataset.

        Args:
            s3_client: S3Client instance
            split: Dataset split ('train', 'val', 'test')
            target_shape: Target shape for volumes
            cache_locally: Whether to cache downloaded files locally
            local_cache_dir: Directory for local cache
            transform: Optional transforms
        """
        if not HAS_NIBABEL:
            raise ImportError("nibabel is required. Install with: pip install nibabel")

        self.s3_client = s3_client
        self.split = split
        self.target_shape = target_shape
        self.cache_locally = cache_locally
        self.local_cache_dir = Path(local_cache_dir)
        self.transform = transform

        # Find image files in S3
        image_path = f"{split}/images"
        self.image_files = [
            f for f in s3_client.list_files(image_path)
            if f.endswith('.nii.gz') or f.endswith('.nii')
        ]

        if len(self.image_files) == 0:
            raise ValueError(f"No NIfTI files found in s3://{s3_client.bucket}/{s3_client.prefix}/{image_path}")

        logger.info(f"Found {len(self.image_files)} {split} samples in S3")

        # Create local cache directory
        if cache_locally:
            self.local_cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a sample."""
        image_key = self.image_files[idx]

        # Construct mask key
        mask_key = image_key.replace('/images/', '/masks/').replace('.nii', '_mask.nii')
        if not self.s3_client.file_exists(mask_key):
            # Try without _mask suffix
            mask_key = image_key.replace('/images/', '/masks/')

        # Load image and mask
        image = self._load_nifti(image_key)
        mask = self._load_nifti(mask_key)

        # Resize
        image = self._resize_volume(image, self.target_shape)
        mask = self._resize_volume(mask, self.target_shape, is_mask=True)

        # Normalize
        image = self._normalize(image)

        # Apply transforms
        if self.transform:
            image, mask = self.transform(image, mask)

        # Convert to tensors
        image = torch.from_numpy(image).unsqueeze(0).float()
        mask = torch.from_numpy(mask).long()

        return image, mask

    def _load_nifti(self, key: str) -> np.ndarray:
        """Load NIfTI file from S3 (with local caching)."""
        if self.cache_locally:
            # Check local cache
            local_path = self.local_cache_dir / key
            if local_path.exists():
                return nib.load(str(local_path)).get_fdata()

            # Download to cache
            self.s3_client.download_file_to_path(key, local_path)
            return nib.load(str(local_path)).get_fdata()
        else:
            # Load directly from memory
            data = self.s3_client.download_file(key)
            # Use nibabel with file-like object
            fh = nib.FileHolder(fileobj=io.BytesIO(data))
            img = nib.Nifti1Image.from_file_map({'header': fh, 'image': fh})
            return img.get_fdata()

    def _resize_volume(self, volume: np.ndarray, target_shape: Tuple, is_mask: bool = False) -> np.ndarray:
        """Resize volume to target shape."""
        if volume.shape == target_shape:
            return volume

        zoom_factors = [t / s for t, s in zip(target_shape, volume.shape)]
        order = 0 if is_mask else 3
        return ndimage.zoom(volume, zoom_factors, order=order)

    def _normalize(self, image: np.ndarray) -> np.ndarray:
        """Normalize image intensity."""
        image = image.astype(np.float32)
        p1, p99 = np.percentile(image, (1, 99))
        image = np.clip(image, p1, p99)
        if image.max() > image.min():
            image = (image - image.min()) / (image.max() - image.min())
        return image


def create_s3_dataloader(bucket: str,
                         prefix: str,
                         split: str,
                         batch_size: int,
                         num_workers: int = 4,
                         cache_locally: bool = True,
                         **kwargs) -> DataLoader:
    """
    Create DataLoader for S3-based MRI data.

    Args:
        bucket: S3 bucket name
        prefix: S3 prefix path
        split: Dataset split
        batch_size: Batch size
        num_workers: Number of workers
        cache_locally: Whether to cache files locally

    Returns:
        DataLoader instance
    """
    s3_client = S3Client(bucket=bucket, prefix=prefix)

    dataset = S3MRIDataset(
        s3_client=s3_client,
        split=split,
        cache_locally=cache_locally,
        **kwargs
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True
    )


def upload_to_s3(local_dir: str, bucket: str, prefix: str):
    """Upload local data directory to S3."""
    s3_client = S3Client(bucket=bucket, prefix=prefix)

    extensions = ['.nii', '.nii.gz', '.csv', '.json', '.txt', '.jsonl']
    uploaded = s3_client.upload_directory(
        local_dir=Path(local_dir),
        extensions=extensions
    )

    logger.info(f"Uploaded {uploaded} files to s3://{bucket}/{prefix}/")


def test_s3_connection(bucket: str, prefix: str):
    """Test S3 connection and list files."""
    s3_client = S3Client(bucket=bucket, prefix=prefix)

    logger.info(f"Testing connection to s3://{bucket}/{prefix}/")

    # List files
    files = s3_client.list_files()
    logger.info(f"Found {len(files)} files:")

    for f in files[:20]:
        logger.info(f"  - {f}")

    if len(files) > 20:
        logger.info(f"  ... and {len(files) - 20} more")

    # Check for expected structure
    for split in ['train', 'val', 'test']:
        images = [f for f in files if f'{split}/images' in f]
        masks = [f for f in files if f'{split}/masks' in f]
        logger.info(f"\n{split}:")
        logger.info(f"  Images: {len(images)}")
        logger.info(f"  Masks: {len(masks)}")


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(description='S3 Data Loader for ADNI')
    subparsers = parser.add_subparsers(dest='command', help='Command')

    # Upload command
    upload_parser = subparsers.add_parser('upload', help='Upload data to S3')
    upload_parser.add_argument('--local_dir', required=True, help='Local directory to upload')
    upload_parser.add_argument('--bucket', required=True, help='S3 bucket name')
    upload_parser.add_argument('--prefix', default='', help='S3 prefix path')

    # Test command
    test_parser = subparsers.add_parser('test', help='Test S3 connection')
    test_parser.add_argument('--bucket', required=True, help='S3 bucket name')
    test_parser.add_argument('--prefix', default='', help='S3 prefix path')

    args = parser.parse_args()

    if args.command == 'upload':
        upload_to_s3(args.local_dir, args.bucket, args.prefix)
    elif args.command == 'test':
        test_s3_connection(args.bucket, args.prefix)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
