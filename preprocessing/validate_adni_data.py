#!/usr/bin/env python3
"""
Validate processed ADNI data before training.

Usage:
    # Validate clinical text data
    python preprocessing/validate_adni_data.py --type clinical --data_dir data/diagnostic_text_adni

    # Validate MRI metadata
    python preprocessing/validate_adni_data.py --type mri --data_dir data/mri_segmentation_adni
"""

import argparse
import json
import pandas as pd
from pathlib import Path
import logging
from typing import Dict, List, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ADNIDataValidator:
    """Validator for processed ADNI data."""

    def __init__(self, data_dir: Path):
        """Initialize validator."""
        self.data_dir = Path(data_dir)
        self.errors = []
        self.warnings = []

    def validate_clinical_text(self) -> bool:
        """
        Validate clinical text data for BioGPT training.

        Returns:
            True if validation passes, False otherwise
        """
        logger.info("="*60)
        logger.info("Validating Clinical Text Data")
        logger.info("="*60)

        # Check required files
        required_files = ['train.jsonl', 'val.jsonl', 'test.jsonl']
        for filename in required_files:
            filepath = self.data_dir / filename
            if not filepath.exists():
                self.errors.append(f"Missing required file: {filename}")
            else:
                logger.info(f"✓ Found {filename}")

        if self.errors:
            return False

        # Validate each split
        for split in ['train', 'val', 'test']:
            filepath = self.data_dir / f'{split}.jsonl'
            self._validate_jsonl_file(filepath, split)

        # Print summary
        self._print_validation_summary()

        return len(self.errors) == 0

    def validate_mri_metadata(self) -> bool:
        """
        Validate MRI metadata for UNet3D training.

        Returns:
            True if validation passes, False otherwise
        """
        logger.info("="*60)
        logger.info("Validating MRI Metadata")
        logger.info("="*60)

        # Check required files
        metadata_file = self.data_dir / 'adni_metadata.csv'
        if not metadata_file.exists():
            self.errors.append(f"Missing metadata file: adni_metadata.csv")
            self._print_validation_summary()
            return False

        logger.info(f"✓ Found adni_metadata.csv")

        # Load and validate metadata
        df = pd.read_csv(metadata_file)
        self._validate_metadata_df(df)

        # Check split files
        for split in ['train', 'val', 'test']:
            split_file = self.data_dir / f'{split}_subjects.txt'
            if not split_file.exists():
                self.warnings.append(f"Missing split file: {split}_subjects.txt")
            else:
                logger.info(f"✓ Found {split}_subjects.txt")

                # Validate subject IDs exist in metadata
                with open(split_file, 'r') as f:
                    subject_ids = [line.strip() for line in f if line.strip()]

                # Check if subjects exist in metadata
                missing = set(subject_ids) - set(df['subject_id'].unique())
                if missing:
                    self.warnings.append(
                        f"{split}_subjects.txt contains {len(missing)} subjects "
                        f"not found in metadata"
                    )

        # Print summary
        self._print_validation_summary()

        return len(self.errors) == 0

    def _validate_jsonl_file(self, filepath: Path, split: str) -> None:
        """Validate a JSONL file."""
        logger.info(f"\nValidating {split} data...")

        cases = []
        line_num = 0
        required_fields = ['patient_id', 'patient_info', 'symptoms', 'diagnosis']

        try:
            with open(filepath, 'r') as f:
                for line in f:
                    line_num += 1
                    if not line.strip():
                        continue

                    try:
                        case = json.loads(line)
                        cases.append(case)

                        # Validate required fields
                        for field in required_fields:
                            if field not in case:
                                self.errors.append(
                                    f"{split}.jsonl line {line_num}: Missing field '{field}'"
                                )

                        # Validate patient_info structure
                        if 'patient_info' in case:
                            patient_info = case['patient_info']
                            if not isinstance(patient_info, dict):
                                self.errors.append(
                                    f"{split}.jsonl line {line_num}: "
                                    f"patient_info must be a dict"
                                )
                            elif 'age' not in patient_info:
                                self.warnings.append(
                                    f"{split}.jsonl line {line_num}: "
                                    f"patient_info missing 'age'"
                                )

                        # Validate diagnosis structure
                        if 'diagnosis' in case:
                            diagnosis = case['diagnosis']
                            if not isinstance(diagnosis, dict):
                                self.errors.append(
                                    f"{split}.jsonl line {line_num}: "
                                    f"diagnosis must be a dict"
                                )
                            elif 'primary' not in diagnosis:
                                self.errors.append(
                                    f"{split}.jsonl line {line_num}: "
                                    f"diagnosis missing 'primary'"
                                )

                    except json.JSONDecodeError as e:
                        self.errors.append(
                            f"{split}.jsonl line {line_num}: Invalid JSON - {str(e)}"
                        )

        except Exception as e:
            self.errors.append(f"Error reading {filepath}: {str(e)}")
            return

        # Statistics
        logger.info(f"  Total cases: {len(cases)}")

        if cases:
            # Diagnosis distribution
            diagnoses = [case['diagnosis']['primary'] for case in cases
                        if 'diagnosis' in case and 'primary' in case['diagnosis']]
            if diagnoses:
                from collections import Counter
                dx_counts = Counter(diagnoses)
                logger.info(f"  Diagnosis distribution:")
                for dx, count in dx_counts.items():
                    logger.info(f"    - {dx}: {count} ({count/len(cases)*100:.1f}%)")

            # Check for imbalance
            if len(dx_counts) > 1:
                max_count = max(dx_counts.values())
                min_count = min(dx_counts.values())
                imbalance_ratio = max_count / min_count
                if imbalance_ratio > 3:
                    self.warnings.append(
                        f"{split} data is imbalanced (ratio: {imbalance_ratio:.1f}:1). "
                        f"Consider using class weights or oversampling."
                    )

        # Check minimum samples
        min_samples = {'train': 100, 'val': 20, 'test': 20}
        if len(cases) < min_samples.get(split, 0):
            self.warnings.append(
                f"{split} has only {len(cases)} samples. "
                f"Recommended: {min_samples.get(split, 0)}+"
            )

    def _validate_metadata_df(self, df: pd.DataFrame) -> None:
        """Validate metadata DataFrame."""
        logger.info(f"\nValidating metadata CSV...")
        logger.info(f"  Total rows: {len(df)}")
        logger.info(f"  Total subjects: {df['subject_id'].nunique()}")

        # Required columns
        required_cols = ['subject_id', 'diagnosis', 'age']
        for col in required_cols:
            if col not in df.columns:
                self.errors.append(f"Missing required column: {col}")

        # Check for missing values in key columns
        for col in ['subject_id', 'diagnosis']:
            if col in df.columns:
                missing = df[col].isna().sum()
                if missing > 0:
                    self.errors.append(
                        f"Column '{col}' has {missing} missing values"
                    )

        # Diagnosis distribution
        if 'diagnosis' in df.columns:
            logger.info(f"\n  Diagnosis distribution:")
            dx_counts = df['diagnosis'].value_counts()
            for dx, count in dx_counts.items():
                logger.info(f"    - {dx}: {count} ({count/len(df)*100:.1f}%)")

        # Age statistics
        if 'age' in df.columns:
            logger.info(f"\n  Age statistics:")
            logger.info(f"    - Mean: {df['age'].mean():.1f}")
            logger.info(f"    - Median: {df['age'].median():.1f}")
            logger.info(f"    - Range: {df['age'].min():.1f} - {df['age'].max():.1f}")

        # Gender distribution
        if 'gender' in df.columns:
            logger.info(f"\n  Gender distribution:")
            gender_counts = df['gender'].value_counts()
            for gender, count in gender_counts.items():
                logger.info(f"    - {gender}: {count} ({count/len(df)*100:.1f}%)")

        # Cognitive scores availability
        cognitive_cols = ['mmse', 'adas_cog', 'cdr']
        logger.info(f"\n  Cognitive scores availability:")
        for col in cognitive_cols:
            if col in df.columns:
                available = df[col].notna().sum()
                logger.info(f"    - {col}: {available}/{len(df)} ({available/len(df)*100:.1f}%)")

        # Imaging biomarkers availability
        imaging_cols = ['hippocampus_vol', 'ventricles_vol', 'whole_brain_vol']
        logger.info(f"\n  Imaging biomarkers availability:")
        for col in imaging_cols:
            if col in df.columns:
                available = df[col].notna().sum()
                logger.info(f"    - {col}: {available}/{len(df)} ({available/len(df)*100:.1f}%)")

    def _print_validation_summary(self) -> None:
        """Print validation summary."""
        logger.info("\n" + "="*60)
        logger.info("Validation Summary")
        logger.info("="*60)

        if not self.errors and not self.warnings:
            logger.info("✓ All validations passed!")
        else:
            if self.errors:
                logger.error(f"\n❌ Found {len(self.errors)} error(s):")
                for error in self.errors:
                    logger.error(f"  - {error}")

            if self.warnings:
                logger.warning(f"\n⚠ Found {len(self.warnings)} warning(s):")
                for warning in self.warnings:
                    logger.warning(f"  - {warning}")

        if not self.errors:
            logger.info("\n✓ Data is ready for training!")
        else:
            logger.error("\n❌ Please fix errors before training.")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Validate processed ADNI data')

    parser.add_argument('--type', type=str, required=True,
                       choices=['clinical', 'mri'],
                       help='Type of data to validate')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing processed data')

    args = parser.parse_args()

    # Create validator
    validator = ADNIDataValidator(Path(args.data_dir))

    # Validate based on type
    if args.type == 'clinical':
        success = validator.validate_clinical_text()
    else:  # mri
        success = validator.validate_mri_metadata()

    # Exit with appropriate code
    exit(0 if success else 1)


if __name__ == '__main__':
    main()
