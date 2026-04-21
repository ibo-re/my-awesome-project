#!/usr/bin/env python3
# training/generate_synthetic_data.py
"""
Generate synthetic training data for testing the training pipeline.

This creates:
1. Synthetic MRI volumes with segmentation masks
2. Synthetic clinical diagnostic text data
3. Synthetic EEG signals for seizure detection and anomaly detection

Usage:
    # Generate all data types
    python training/generate_synthetic_data.py --all

    # Generate only MRI data
    python training/generate_synthetic_data.py --mri --num_samples 100

    # Generate only clinical data
    python training/generate_synthetic_data.py --clinical --num_samples 1000

    # Generate only EEG data
    python training/generate_synthetic_data.py --eeg --num_samples 200
"""

import argparse
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from tqdm import tqdm
import random
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SyntheticMRIGenerator:
    """Generate synthetic 3D MRI volumes with segmentation masks."""

    def __init__(self, volume_shape=(128, 128, 128)):
        self.volume_shape = volume_shape

    def generate_volume(self) -> tuple:
        """
        Generate a synthetic MRI volume and corresponding segmentation mask.

        Returns:
            image: 3D numpy array (D, H, W)
            mask: 3D numpy array with class labels (D, H, W)
        """
        d, h, w = self.volume_shape

        # Create base image with smooth intensity variations
        image = np.zeros((d, h, w), dtype=np.float32)

        # Add Gaussian blobs to simulate brain tissue
        for _ in range(20):
            center = (
                np.random.randint(d//4, 3*d//4),
                np.random.randint(h//4, 3*h//4),
                np.random.randint(w//4, 3*w//4)
            )
            sigma = np.random.uniform(5, 15)
            intensity = np.random.uniform(0.3, 0.9)

            # Create meshgrid
            z, y, x = np.ogrid[:d, :h, :w]
            gaussian = np.exp(-((z-center[0])**2 + (y-center[1])**2 + (x-center[2])**2) / (2*sigma**2))
            image += intensity * gaussian

        # Add noise
        noise = np.random.normal(0, 0.05, (d, h, w))
        image += noise

        # Clip and normalize
        image = np.clip(image, 0, 1)

        # Create segmentation mask
        mask = self._create_segmentation_mask(image)

        return image, mask

    def _create_segmentation_mask(self, image: np.ndarray) -> np.ndarray:
        """Create a synthetic segmentation mask based on image intensities."""
        d, h, w = image.shape
        mask = np.zeros((d, h, w), dtype=np.uint8)

        # Background (class 0) - low intensity regions
        mask[image < 0.2] = 0

        # Create synthetic brain regions based on location and intensity

        # Hippocampus (class 1) - small bilateral regions
        left_hippo_center = (d//2, h//3, w//4)
        right_hippo_center = (d//2, h//3, 3*w//4)

        for center in [left_hippo_center, right_hippo_center]:
            z, y, x = np.ogrid[:d, :h, :w]
            dist = np.sqrt((z-center[0])**2 + (y-center[1])**2 + (x-center[2])**2)
            mask[(dist < 8) & (image > 0.4)] = 1

        # Cortex (class 2) - outer shell
        center = (d//2, h//2, w//2)
        z, y, x = np.ogrid[:d, :h, :w]
        dist = np.sqrt((z-center[0])**2 + (y-center[1])**2 + (x-center[2])**2)
        mask[(dist > 25) & (dist < 45) & (image > 0.3) & (mask == 0)] = 2

        # Ventricles (class 3) - central dark regions
        mask[(dist < 15) & (image < 0.3)] = 3

        return mask

    def save_nifti(self, image: np.ndarray, mask: np.ndarray,
                   image_path: Path, mask_path: Path):
        """Save image and mask as NIfTI files."""
        # Create NIfTI images with identity affine
        affine = np.eye(4)

        image_nii = nib.Nifti1Image(image, affine)
        mask_nii = nib.Nifti1Image(mask, affine)

        # Save
        nib.save(image_nii, str(image_path))
        nib.save(mask_nii, str(mask_path))


class SyntheticClinicalDataGenerator:
    """Generate synthetic clinical diagnostic text data."""

    def __init__(self):
        # Medical terms for synthetic data generation
        self.symptoms = [
            "headache", "dizziness", "nausea", "vomiting", "fever",
            "fatigue", "weakness", "numbness", "tingling", "seizures",
            "confusion", "memory loss", "vision changes", "difficulty walking",
            "tremor", "muscle weakness", "loss of consciousness", "chest pain"
        ]

        self.conditions = [
            "Epilepsy", "Migraine", "Stroke", "Multiple Sclerosis",
            "Parkinson's Disease", "Alzheimer's Disease", "Brain Tumor",
            "Meningitis", "Encephalitis", "Traumatic Brain Injury"
        ]

        self.medical_history = [
            "hypertension", "diabetes", "hyperlipidemia", "smoking",
            "family history of stroke", "heart disease", "asthma", "arthritis"
        ]

    def generate_sample(self) -> dict:
        """Generate a synthetic clinical case."""
        # Random patient demographics
        age = random.randint(20, 85)
        gender = random.choice(["M", "F"])

        # Random symptoms (2-5)
        num_symptoms = random.randint(2, 5)
        selected_symptoms = random.sample(self.symptoms, num_symptoms)

        # Random medical history (0-3)
        num_history = random.randint(0, 3)
        selected_history = random.sample(self.medical_history, num_history)

        # Random lab results
        lab_results = {
            "blood_pressure": f"{random.randint(110, 180)}/{random.randint(70, 110)} mmHg",
            "glucose": f"{random.randint(70, 200)} mg/dL",
            "wbc": f"{random.uniform(4, 15):.1f} k/µL"
        }

        # Primary diagnosis
        primary_diagnosis = random.choice(self.conditions)

        # Differential diagnoses (2-3 alternatives)
        differentials = random.sample(
            [c for c in self.conditions if c != primary_diagnosis],
            random.randint(2, 3)
        )

        # Generate reasoning
        reasoning = self._generate_reasoning(
            selected_symptoms, primary_diagnosis, age
        )

        # Create sample
        sample = {
            "patient_id": f"P{random.randint(1000, 9999)}",
            "patient_info": {
                "age": age,
                "gender": gender,
                "medical_history": selected_history
            },
            "symptoms": selected_symptoms,
            "lab_results": lab_results,
            "imaging_notes": f"MRI shows changes consistent with {primary_diagnosis.lower()}",
            "diagnosis": {
                "primary": primary_diagnosis,
                "differential": differentials,
                "icd_codes": [f"G{random.randint(10, 99)}.{random.randint(0, 9)}"],
                "confidence": round(random.uniform(0.75, 0.95), 2),
                "reasoning": reasoning
            },
            "treatment_plan": f"Initiate treatment for {primary_diagnosis}. Monitor symptoms closely.",
            "follow_up": "Follow-up appointment in 2-4 weeks"
        }

        return sample

    def _generate_reasoning(self, symptoms: list, diagnosis: str, age: int) -> str:
        """Generate clinical reasoning text."""
        reasoning_parts = [
            f"Patient presents with {', '.join(symptoms[:2])}.",
            f"Clinical presentation is consistent with {diagnosis}.",
            f"Age and symptom pattern support this diagnosis."
        ]

        if age > 65:
            reasoning_parts.append("Age-related factors increase likelihood.")

        return " ".join(reasoning_parts)


class SyntheticEEGGenerator:
    """Generate synthetic EEG signals for seizure detection and anomaly detection."""

    def __init__(self, num_channels=21, sampling_rate=256, duration=1.0):
        """
        Args:
            num_channels: Number of EEG channels (default 21 for 10-20 system)
            sampling_rate: Sampling rate in Hz
            duration: Duration of each segment in seconds
        """
        self.num_channels = num_channels
        self.sampling_rate = sampling_rate
        self.duration = duration
        self.num_samples = int(sampling_rate * duration)

    def generate_normal_eeg(self) -> np.ndarray:
        """Generate normal (interictal) EEG signal."""
        t = np.linspace(0, self.duration, self.num_samples)
        eeg = np.zeros((self.num_channels, self.num_samples))

        for ch in range(self.num_channels):
            # Alpha rhythm (8-13 Hz) - dominant in normal EEG
            alpha_freq = np.random.uniform(8, 13)
            alpha_amp = np.random.uniform(20, 50)
            alpha = alpha_amp * np.sin(2 * np.pi * alpha_freq * t)

            # Beta rhythm (13-30 Hz)
            beta_freq = np.random.uniform(13, 30)
            beta_amp = np.random.uniform(5, 15)
            beta = beta_amp * np.sin(2 * np.pi * beta_freq * t)

            # Theta rhythm (4-8 Hz)
            theta_freq = np.random.uniform(4, 8)
            theta_amp = np.random.uniform(10, 20)
            theta = theta_amp * np.sin(2 * np.pi * theta_freq * t)

            # Add noise
            noise = np.random.normal(0, 5, self.num_samples)

            eeg[ch] = alpha + beta + theta + noise

        return eeg.astype(np.float32)

    def generate_ictal_eeg(self) -> np.ndarray:
        """Generate ictal (seizure) EEG signal."""
        t = np.linspace(0, self.duration, self.num_samples)
        eeg = np.zeros((self.num_channels, self.num_samples))

        for ch in range(self.num_channels):
            # High amplitude rhythmic spikes
            spike_freq = np.random.uniform(2, 4)  # 2-4 Hz spike frequency
            spike_amp = np.random.uniform(100, 200)  # High amplitude
            spikes = spike_amp * np.sin(2 * np.pi * spike_freq * t)

            # High frequency component
            hf_freq = np.random.uniform(15, 25)
            hf_amp = np.random.uniform(30, 60)
            hf = hf_amp * np.sin(2 * np.pi * hf_freq * t)

            # Add some variability between channels
            phase_shift = np.random.uniform(0, 2 * np.pi)
            spikes = spikes * np.sin(2 * np.pi * spike_freq * t + phase_shift)

            # Noise
            noise = np.random.normal(0, 10, self.num_samples)

            eeg[ch] = spikes + hf + noise

        return eeg.astype(np.float32)

    def generate_preictal_eeg(self) -> np.ndarray:
        """Generate preictal (pre-seizure) EEG signal."""
        t = np.linspace(0, self.duration, self.num_samples)
        eeg = np.zeros((self.num_channels, self.num_samples))

        for ch in range(self.num_channels):
            # Slightly elevated amplitude and frequency
            freq = np.random.uniform(10, 15)
            amp = np.random.uniform(40, 70)
            signal = amp * np.sin(2 * np.pi * freq * t)

            # Add some irregular spikes
            num_spikes = random.randint(1, 3)
            for _ in range(num_spikes):
                spike_time = np.random.uniform(0, self.duration)
                spike_idx = int(spike_time * self.sampling_rate)
                spike_width = 20
                if spike_idx + spike_width < self.num_samples:
                    signal[spike_idx:spike_idx+spike_width] += np.random.uniform(50, 100)

            # Noise
            noise = np.random.normal(0, 7, self.num_samples)

            eeg[ch] = signal + noise

        return eeg.astype(np.float32)


def generate_eeg_data(output_dir: Path, num_train: int, num_val: int, num_test: int):
    """Generate synthetic EEG data for seizure detection."""
    logger.info("Generating synthetic EEG data...")

    generator = SyntheticEEGGenerator()

    splits = {
        'train': num_train,
        'val': num_val,
        'test': num_test
    }

    # Generate for seizure detection (CNN-Transformer)
    seizure_dir = output_dir / 'seizure'
    for split, num_samples in splits.items():
        logger.info(f"Generating {num_samples} {split} EEG samples for seizure detection...")

        split_dir = seizure_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        # Generate balanced dataset: interictal (0), preictal (1), ictal (2)
        samples_per_class = num_samples // 3

        for i in tqdm(range(samples_per_class), desc=f"{split} interictal"):
            eeg = generator.generate_normal_eeg()
            label = 0  # Interictal
            np.save(split_dir / f"sample_{i:04d}_interictal.npy", eeg)
            np.save(split_dir / f"sample_{i:04d}_interictal_label.npy", label)

        for i in tqdm(range(samples_per_class), desc=f"{split} preictal"):
            eeg = generator.generate_preictal_eeg()
            label = 1  # Preictal
            idx = i + samples_per_class
            np.save(split_dir / f"sample_{idx:04d}_preictal.npy", eeg)
            np.save(split_dir / f"sample_{idx:04d}_preictal_label.npy", label)

        for i in tqdm(range(samples_per_class), desc=f"{split} ictal"):
            eeg = generator.generate_ictal_eeg()
            label = 2  # Ictal
            idx = i + 2 * samples_per_class
            np.save(split_dir / f"sample_{idx:04d}_ictal.npy", eeg)
            np.save(split_dir / f"sample_{idx:04d}_ictal_label.npy", label)

    # Generate for anomaly detection (VAE) - normal data only
    normal_dir = output_dir / 'normal'
    for split, num_samples in splits.items():
        logger.info(f"Generating {num_samples} {split} normal EEG samples for anomaly detection...")

        split_dir = normal_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        for i in tqdm(range(num_samples), desc=f"{split} normal"):
            eeg = generator.generate_normal_eeg()
            np.save(split_dir / f"sample_{i:04d}_normal.npy", eeg)

    logger.info(f"✓ Synthetic EEG data saved to {output_dir}")


def generate_mri_data(output_dir: Path, num_train: int, num_val: int, num_test: int):
    """Generate synthetic MRI segmentation data."""
    logger.info("Generating synthetic MRI data...")

    generator = SyntheticMRIGenerator()

    splits = {
        'train': num_train,
        'val': num_val,
        'test': num_test
    }

    for split, num_samples in splits.items():
        logger.info(f"Generating {num_samples} {split} samples...")

        # Create directories
        image_dir = output_dir / split / 'images'
        mask_dir = output_dir / split / 'masks'
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        # Generate samples
        for i in tqdm(range(num_samples), desc=f"{split} samples"):
            # Generate volume and mask
            image, mask = generator.generate_volume()

            # Save as NIfTI
            image_path = image_dir / f"sub-{i:04d}_T1w.nii.gz"
            mask_path = mask_dir / f"sub-{i:04d}_T1w_mask.nii.gz"

            generator.save_nifti(image, mask, image_path, mask_path)

    logger.info(f"✓ Synthetic MRI data saved to {output_dir}")


def generate_clinical_data(output_dir: Path, num_train: int, num_val: int, num_test: int):
    """Generate synthetic clinical diagnostic text data."""
    logger.info("Generating synthetic clinical data...")

    generator = SyntheticClinicalDataGenerator()

    splits = {
        'train.jsonl': num_train,
        'val.jsonl': num_val,
        'test.jsonl': num_test
    }

    for filename, num_samples in splits.items():
        logger.info(f"Generating {num_samples} samples for {filename}...")

        output_path = output_dir / filename

        # Generate and save samples
        with open(output_path, 'w') as f:
            for _ in tqdm(range(num_samples), desc=filename):
                sample = generator.generate_sample()
                f.write(json.dumps(sample) + '\n')

        logger.info(f"✓ Saved {num_samples} samples to {output_path}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Generate synthetic training data')

    # Data types
    parser.add_argument('--all', action='store_true',
                       help='Generate all data types (MRI, clinical, EEG)')
    parser.add_argument('--mri', action='store_true',
                       help='Generate MRI segmentation data')
    parser.add_argument('--clinical', action='store_true',
                       help='Generate clinical text data')
    parser.add_argument('--eeg', action='store_true',
                       help='Generate EEG seizure data')

    # Output directories
    parser.add_argument('--mri_output_dir', type=str,
                       default='data/mri_segmentation',
                       help='Output directory for MRI data')
    parser.add_argument('--clinical_output_dir', type=str,
                       default='data/diagnostic_text',
                       help='Output directory for clinical data')
    parser.add_argument('--eeg_output_dir', type=str,
                       default='data/eeg',
                       help='Output directory for EEG data')

    # Sample counts
    parser.add_argument('--num_mri_train', type=int, default=80,
                       help='Number of MRI training samples')
    parser.add_argument('--num_mri_val', type=int, default=10,
                       help='Number of MRI validation samples')
    parser.add_argument('--num_mri_test', type=int, default=10,
                       help='Number of MRI test samples')

    parser.add_argument('--num_clinical_train', type=int, default=800,
                       help='Number of clinical training samples')
    parser.add_argument('--num_clinical_val', type=int, default=100,
                       help='Number of clinical validation samples')
    parser.add_argument('--num_clinical_test', type=int, default=100,
                       help='Number of clinical test samples')

    parser.add_argument('--num_eeg_train', type=int, default=150,
                       help='Number of EEG training samples')
    parser.add_argument('--num_eeg_val', type=int, default=30,
                       help='Number of EEG validation samples')
    parser.add_argument('--num_eeg_test', type=int, default=30,
                       help='Number of EEG test samples')

    return parser.parse_args()


def main():
    """Main function."""
    args = parse_args()

    # Determine what to generate
    generate_mri_flag = args.all or args.mri
    generate_clinical_flag = args.all or args.clinical
    generate_eeg_flag = args.all or args.eeg

    if not (generate_mri_flag or generate_clinical_flag or generate_eeg_flag):
        logger.error("Please specify --all, --mri, --clinical, or --eeg")
        return

    # Generate MRI data
    if generate_mri_flag:
        mri_output = Path(args.mri_output_dir)
        generate_mri_data(
            output_dir=mri_output,
            num_train=args.num_mri_train,
            num_val=args.num_mri_val,
            num_test=args.num_mri_test
        )

    # Generate clinical data
    if generate_clinical_flag:
        clinical_output = Path(args.clinical_output_dir)
        clinical_output.mkdir(parents=True, exist_ok=True)
        generate_clinical_data(
            output_dir=clinical_output,
            num_train=args.num_clinical_train,
            num_val=args.num_clinical_val,
            num_test=args.num_clinical_test
        )

    # Generate EEG data
    if generate_eeg_flag:
        eeg_output = Path(args.eeg_output_dir)
        generate_eeg_data(
            output_dir=eeg_output,
            num_train=args.num_eeg_train,
            num_val=args.num_eeg_val,
            num_test=args.num_eeg_test
        )

    logger.info("\n" + "="*60)
    logger.info("✓ Synthetic data generation complete!")
    logger.info("="*60)

    if generate_mri_flag:
        logger.info(f"\nMRI data: {args.mri_output_dir}")
        logger.info(f"  Train: {args.num_mri_train} samples")
        logger.info(f"  Val:   {args.num_mri_val} samples")
        logger.info(f"  Test:  {args.num_mri_test} samples")

    if generate_clinical_flag:
        logger.info(f"\nClinical data: {args.clinical_output_dir}")
        logger.info(f"  Train: {args.num_clinical_train} samples")
        logger.info(f"  Val:   {args.num_clinical_val} samples")
        logger.info(f"  Test:  {args.num_clinical_test} samples")

    if generate_eeg_flag:
        logger.info(f"\nEEG data: {args.eeg_output_dir}")
        logger.info(f"  Train: {args.num_eeg_train} samples per class")
        logger.info(f"  Val:   {args.num_eeg_val} samples per class")
        logger.info(f"  Test:  {args.num_eeg_test} samples per class")
        logger.info(f"  Seizure detection: {args.eeg_output_dir}/seizure/")
        logger.info(f"  Anomaly detection: {args.eeg_output_dir}/normal/")

    logger.info("\n" + "="*60)
    logger.info("Next steps:")
    if generate_mri_flag:
        logger.info("  1. Train UNet3D model:")
        logger.info(f"     python training/train_unet3d.py --data_dir {args.mri_output_dir}")
    if generate_clinical_flag:
        logger.info("  2. Train BioGPT model:")
        logger.info(f"     python training/train_biogpt.py --data_dir {args.clinical_output_dir}")
    logger.info("="*60)


if __name__ == '__main__':
    main()
