#!/usr/bin/env python3
"""
ADNIMERGE CSV Processor for ADNI Dataset

This script processes the ADNIMERGE.csv file from ADNI and prepares it for:
1. MRI segmentation training (linking scans with diagnosis labels)
2. Clinical diagnostic text training (generating clinical cases)

Usage:
    # For MRI training metadata
    python preprocessing/adnimerge_processor.py \
        --input ADNIMERGE.csv \
        --output_dir data/mri_segmentation \
        --mode mri

    # For clinical text generation
    python preprocessing/adnimerge_processor.py \
        --input ADNIMERGE.csv \
        --output_dir data/diagnostic_text \
        --mode clinical
"""

import pandas as pd
import numpy as np
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ADNIMERGEProcessor:
    """Process ADNIMERGE CSV file for training."""

    # Possible column name variations in ADNIMERGE
    COLUMN_ALIASES = {
        'gender': ['PTGENDER', 'Gender', 'SEX', 'GENDER', 'sex', 'gender'],
        'age': ['AGE', 'Age', 'AGE_bl', 'age'],
        'education': ['PTEDUCAT', 'EDUCAT', 'Education', 'education'],
        'subject_id': ['PTID', 'RID', 'Subject', 'SubjectID', 'subject_id'],
        'diagnosis': ['DX', 'DX_bl', 'Diagnosis', 'DIAGNOSIS', 'diagnosis'],
        'visit': ['VISCODE', 'VISCODE2', 'Visit', 'visit'],
        'mmse': ['MMSE', 'MMSCORE', 'mmse'],
        'adas': ['ADAS13', 'ADAS11', 'ADAS', 'adas13'],
        'cdr': ['CDRSB', 'CDR', 'cdr'],
    }

    def __init__(self, csv_path: Path):
        """
        Initialize the processor.

        Args:
            csv_path: Path to ADNIMERGE.csv file
        """
        logger.info(f"Loading ADNIMERGE data from: {csv_path}")
        self.df = pd.read_csv(csv_path)
        logger.info(f"Loaded {len(self.df)} rows with {len(self.df.columns)} columns")

        # Print available columns
        logger.info("Available columns:")
        for col in sorted(self.df.columns):
            logger.info(f"  - {col}")

        # Detect column mappings
        self.column_map = self._detect_columns()
        logger.info(f"Detected column mappings: {self.column_map}")

    def _detect_columns(self) -> Dict[str, str]:
        """Detect which column names are used in this ADNIMERGE file."""
        column_map = {}
        available_cols = set(self.df.columns)

        for field, aliases in self.COLUMN_ALIASES.items():
            for alias in aliases:
                if alias in available_cols:
                    column_map[field] = alias
                    break

        return column_map

    def _get_value(self, row: pd.Series, field: str, default=None):
        """Get value from row using detected column mapping."""
        col_name = self.column_map.get(field)
        if col_name and col_name in row.index:
            value = row[col_name]
            if pd.notna(value):
                return value
        return default

    def _get_gender(self, row: pd.Series) -> str:
        """Get standardized gender from row."""
        value = self._get_value(row, 'gender')

        if value is None:
            return 'Unknown'

        # Convert to string and standardize
        value = str(value).strip().upper()

        # Handle various formats
        if value in ['M', 'MALE', '1', '1.0']:
            return 'Male'
        elif value in ['F', 'FEMALE', '2', '2.0']:
            return 'Female'
        else:
            return 'Unknown'

    def process_for_mri_training(self, output_dir: Path) -> None:
        """
        Process ADNIMERGE for MRI segmentation training.

        Creates a metadata file that links MRI scans with diagnosis labels
        and patient information.

        Args:
            output_dir: Directory to save processed data
        """
        logger.info("Processing ADNIMERGE for MRI training...")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Select relevant columns for MRI training
        metadata_records = []

        # Group by subject and visit
        for idx, row in self.df.iterrows():
            # Extract key information
            record = {
                'subject_id': row.get('PTID', row.get('RID', f'SUB{idx}')),
                'visit_code': row.get('VISCODE', row.get('VISCODE2', 'bl')),
                'age': float(row['AGE']) if 'AGE' in row and pd.notna(row['AGE']) else None,
                'gender': self._get_gender(row),
                'education_years': int(row['PTEDUCAT']) if 'PTEDUCAT' in row and pd.notna(row['PTEDUCAT']) else None,

                # Diagnosis
                'diagnosis': self._standardize_diagnosis(row.get('DX', row.get('DX_bl', 'Unknown'))),
                'diagnosis_code': row.get('DX', row.get('DX_bl', 'Unknown')),

                # Cognitive scores
                'mmse': float(row['MMSE']) if 'MMSE' in row and pd.notna(row['MMSE']) else None,
                'adas_cog': float(row['ADAS13']) if 'ADAS13' in row and pd.notna(row['ADAS13']) else None,
                'cdr': float(row['CDRSB']) if 'CDRSB' in row and pd.notna(row['CDRSB']) else None,

                # Imaging biomarkers (if available)
                'hippocampus_vol': float(row['Hippocampus']) if 'Hippocampus' in row and pd.notna(row['Hippocampus']) else None,
                'ventricles_vol': float(row['Ventricles']) if 'Ventricles' in row and pd.notna(row['Ventricles']) else None,
                'whole_brain_vol': float(row['WholeBrain']) if 'WholeBrain' in row and pd.notna(row['WholeBrain']) else None,
                'entorhinal_vol': float(row['Entorhinal']) if 'Entorhinal' in row and pd.notna(row['Entorhinal']) else None,

                # MRI identifier (you'll need to match this with your actual MRI files)
                'expected_mri_filename': self._generate_mri_filename(row),
            }

            metadata_records.append(record)

        # Create DataFrame
        metadata_df = pd.DataFrame(metadata_records)

        # Remove duplicates (keep latest visit if multiple)
        metadata_df = metadata_df.drop_duplicates(subset=['subject_id', 'visit_code'], keep='last')

        # Save metadata
        csv_path = output_dir / 'adni_metadata.csv'
        metadata_df.to_csv(csv_path, index=False)
        logger.info(f"Saved MRI metadata to: {csv_path}")
        logger.info(f"Total subjects: {metadata_df['subject_id'].nunique()}")
        logger.info(f"Total scans: {len(metadata_df)}")

        # Print diagnosis distribution
        logger.info("\nDiagnosis distribution:")
        diagnosis_counts = metadata_df['diagnosis'].value_counts()
        for dx, count in diagnosis_counts.items():
            logger.info(f"  {dx}: {count}")

        # Save diagnosis-stratified lists for train/val/test splitting
        self._create_stratified_splits(metadata_df, output_dir)

        # Create a mapping guide
        mapping_guide = output_dir / 'README_MRI_MAPPING.txt'
        with open(mapping_guide, 'w') as f:
            f.write("ADNI MRI Metadata Mapping Guide\n")
            f.write("=" * 50 + "\n\n")
            f.write("This metadata file links ADNI subjects with their clinical information.\n\n")
            f.write("To use this with your MRI training:\n\n")
            f.write("1. Match your MRI files with the 'expected_mri_filename' column\n")
            f.write("2. Use the 'diagnosis' field for classification tasks\n")
            f.write("3. Use cognitive scores (mmse, adas_cog, cdr) for regression tasks\n")
            f.write("4. Use imaging biomarkers for quality control or auxiliary tasks\n\n")
            f.write("Example MRI filename format:\n")
            f.write("  sub-{subject_id}_ses-{visit_code}_T1w.nii.gz\n\n")
            f.write("Diagnosis codes:\n")
            f.write("  CN = Cognitively Normal\n")
            f.write("  MCI = Mild Cognitive Impairment\n")
            f.write("  AD = Alzheimer's Disease\n")

        logger.info(f"Saved mapping guide to: {mapping_guide}")

    def process_for_clinical_text(self, output_dir: Path, num_samples: Optional[int] = None) -> None:
        """
        Process ADNIMERGE for clinical diagnostic text training.

        Generates clinical case reports in JSONL format for BioGPT training.

        Args:
            output_dir: Directory to save processed data
            num_samples: Optional limit on number of samples to generate
        """
        logger.info("Processing ADNIMERGE for clinical text training...")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Select samples
        df = self.df.copy()
        if num_samples:
            df = df.sample(min(num_samples, len(df)), random_state=42)

        clinical_cases = []

        for idx, row in df.iterrows():
            # Generate clinical case
            case = self._generate_clinical_case(row, idx)
            if case:
                clinical_cases.append(case)

        logger.info(f"Generated {len(clinical_cases)} clinical cases")

        # Split into train/val/test (80/10/10)
        np.random.seed(42)
        indices = np.random.permutation(len(clinical_cases))

        train_size = int(0.8 * len(clinical_cases))
        val_size = int(0.1 * len(clinical_cases))

        train_cases = [clinical_cases[i] for i in indices[:train_size]]
        val_cases = [clinical_cases[i] for i in indices[train_size:train_size + val_size]]
        test_cases = [clinical_cases[i] for i in indices[train_size + val_size:]]

        # Save JSONL files
        self._save_jsonl(train_cases, output_dir / 'train.jsonl')
        self._save_jsonl(val_cases, output_dir / 'val.jsonl')
        self._save_jsonl(test_cases, output_dir / 'test.jsonl')

        logger.info(f"Train cases: {len(train_cases)}")
        logger.info(f"Val cases: {len(val_cases)}")
        logger.info(f"Test cases: {len(test_cases)}")

        # Save statistics
        stats_file = output_dir / 'dataset_stats.json'
        stats = {
            'total_cases': len(clinical_cases),
            'train_cases': len(train_cases),
            'val_cases': len(val_cases),
            'test_cases': len(test_cases),
            'diagnosis_distribution': self._get_diagnosis_distribution(clinical_cases),
            'generated_at': datetime.now().isoformat()
        }

        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)

        logger.info(f"Saved statistics to: {stats_file}")

    def _generate_clinical_case(self, row: pd.Series, idx: int) -> Optional[Dict]:
        """
        Generate a clinical case from an ADNIMERGE row.

        Args:
            row: DataFrame row
            idx: Row index

        Returns:
            Clinical case dictionary or None if insufficient data
        """
        # Extract diagnosis
        diagnosis = self._standardize_diagnosis(row.get('DX', row.get('DX_bl')))
        if not diagnosis or diagnosis == 'Unknown':
            return None

        # Patient info
        age = int(row['AGE']) if 'AGE' in row and pd.notna(row['AGE']) else None
        gender_full = self._get_gender(row)  # Returns 'Male', 'Female', or 'Unknown'
        education = int(row['PTEDUCAT']) if 'PTEDUCAT' in row and pd.notna(row['PTEDUCAT']) else None

        if age is None:
            return None

        # Build symptoms based on diagnosis and cognitive scores
        symptoms = self._generate_symptoms(row, diagnosis)

        # Lab/test results (cognitive assessments)
        test_results = {}
        if 'MMSE' in row and pd.notna(row['MMSE']):
            test_results['MMSE'] = f"{int(row['MMSE'])}/30"
        if 'ADAS13' in row and pd.notna(row['ADAS13']):
            test_results['ADAS-Cog 13'] = f"{float(row['ADAS13']):.1f}"
        if 'CDRSB' in row and pd.notna(row['CDRSB']):
            test_results['CDR Sum of Boxes'] = f"{float(row['CDRSB']):.1f}"

        # Imaging notes (if volumetric data available)
        imaging_notes = self._generate_imaging_notes(row, diagnosis)

        # Generate diagnosis reasoning
        reasoning = self._generate_diagnosis_reasoning(row, diagnosis)

        # Create case
        case = {
            'patient_id': f"ADNI_{row.get('PTID', idx)}",
            'patient_info': {
                'age': age,
                'gender': gender_full,
                'education_years': education,
                'medical_history': ['enrolled in ADNI study']
            },
            'symptoms': symptoms,
            'cognitive_tests': test_results,
            'imaging_notes': imaging_notes,
            'diagnosis': {
                'primary': self._get_full_diagnosis_name(diagnosis),
                'confidence': self._estimate_confidence(row, diagnosis),
                'reasoning': reasoning
            }
        }

        return case

    def _generate_symptoms(self, row: pd.Series, diagnosis: str) -> List[str]:
        """Generate symptom list based on diagnosis and scores."""
        symptoms = []

        mmse = row.get('MMSE')
        adas = row.get('ADAS13')

        if diagnosis == 'CN':
            symptoms.append("No significant cognitive complaints")
            symptoms.append("Normal daily functioning")
        elif diagnosis == 'MCI':
            symptoms.append("Mild memory complaints")
            symptoms.append("Slight difficulty with complex tasks")
            if pd.notna(mmse) and mmse < 28:
                symptoms.append("Minor difficulties with recall")
        elif diagnosis == 'AD':
            symptoms.append("Progressive memory loss")
            symptoms.append("Difficulty with daily activities")
            if pd.notna(mmse) and mmse < 24:
                symptoms.append("Significant cognitive impairment")
            if pd.notna(adas) and adas > 20:
                symptoms.append("Impaired language and executive function")

        return symptoms

    def _generate_imaging_notes(self, row: pd.Series, diagnosis: str) -> str:
        """Generate imaging notes from volumetric data."""
        notes = []

        if 'Hippocampus' in row and pd.notna(row['Hippocampus']):
            hippo_vol = float(row['Hippocampus'])
            if diagnosis in ['MCI', 'AD']:
                notes.append(f"Hippocampal volume: {hippo_vol:.0f} mm³ (reduced)")
            else:
                notes.append(f"Hippocampal volume: {hippo_vol:.0f} mm³ (within normal limits)")

        if 'Ventricles' in row and pd.notna(row['Ventricles']):
            vent_vol = float(row['Ventricles'])
            if diagnosis == 'AD':
                notes.append(f"Ventricular enlargement: {vent_vol:.0f} mm³")

        if 'WholeBrain' in row and pd.notna(row['WholeBrain']):
            brain_vol = float(row['WholeBrain'])
            notes.append(f"Total brain volume: {brain_vol:.0f} mm³")

        if notes:
            return "MRI brain volumetric analysis: " + "; ".join(notes)
        else:
            return "MRI brain imaging completed"

    def _generate_diagnosis_reasoning(self, row: pd.Series, diagnosis: str) -> str:
        """Generate clinical reasoning for diagnosis."""
        reasoning_parts = []

        # Age-based reasoning
        age = row.get('AGE')
        if pd.notna(age):
            if age > 65 and diagnosis in ['MCI', 'AD']:
                reasoning_parts.append(f"Patient age ({int(age)}) is consistent with risk for cognitive decline")

        # Cognitive test reasoning
        mmse = row.get('MMSE')
        if pd.notna(mmse):
            if mmse >= 27:
                reasoning_parts.append(f"MMSE score of {int(mmse)} indicates normal cognition")
            elif mmse >= 24:
                reasoning_parts.append(f"MMSE score of {int(mmse)} suggests mild impairment")
            else:
                reasoning_parts.append(f"MMSE score of {int(mmse)} indicates significant impairment")

        # ADAS reasoning
        adas = row.get('ADAS13')
        if pd.notna(adas):
            if adas > 18:
                reasoning_parts.append(f"Elevated ADAS-Cog score ({adas:.1f}) confirms cognitive dysfunction")

        # Volumetric reasoning
        if 'Hippocampus' in row and pd.notna(row['Hippocampus']) and diagnosis in ['MCI', 'AD']:
            reasoning_parts.append("MRI shows hippocampal atrophy consistent with neurodegenerative process")

        if reasoning_parts:
            return ". ".join(reasoning_parts) + "."
        else:
            return f"Clinical presentation and assessment consistent with {diagnosis} diagnosis."

    def _estimate_confidence(self, row: pd.Series, diagnosis: str) -> float:
        """Estimate diagnostic confidence based on available data."""
        confidence = 0.7  # Base confidence

        # Higher confidence if multiple tests available
        if 'MMSE' in row and pd.notna(row['MMSE']):
            confidence += 0.1
        if 'ADAS13' in row and pd.notna(row['ADAS13']):
            confidence += 0.1
        if 'Hippocampus' in row and pd.notna(row['Hippocampus']):
            confidence += 0.05

        return min(confidence, 0.95)

    def _standardize_diagnosis(self, dx: str) -> str:
        """Standardize diagnosis codes."""
        if pd.isna(dx):
            return 'Unknown'

        dx = str(dx).strip().upper()

        # Map various codes to standard
        dx_map = {
            'CN': 'CN',
            'NORMAL': 'CN',
            'MCI': 'MCI',
            'LMCI': 'MCI',
            'EMCI': 'MCI',
            'AD': 'AD',
            'DEMENTIA': 'AD',
            'ALZHEIMER': 'AD'
        }

        return dx_map.get(dx, 'Unknown')

    def _get_full_diagnosis_name(self, dx: str) -> str:
        """Get full diagnosis name."""
        names = {
            'CN': 'Cognitively Normal',
            'MCI': 'Mild Cognitive Impairment',
            'AD': "Alzheimer's Disease"
        }
        return names.get(dx, dx)

    def _generate_mri_filename(self, row: pd.Series) -> str:
        """Generate expected MRI filename."""
        subject_id = row.get('PTID', row.get('RID', 'unknown'))
        visit_code = row.get('VISCODE', row.get('VISCODE2', 'bl'))
        return f"sub-{subject_id}_ses-{visit_code}_T1w.nii.gz"

    def _create_stratified_splits(self, df: pd.DataFrame, output_dir: Path) -> None:
        """Create stratified train/val/test splits by diagnosis."""
        from sklearn.model_selection import train_test_split

        # Group by diagnosis
        splits = {'train': [], 'val': [], 'test': []}

        for diagnosis in df['diagnosis'].unique():
            if diagnosis == 'Unknown':
                continue

            dx_df = df[df['diagnosis'] == diagnosis]

            # Split 80/10/10
            train_val, test = train_test_split(dx_df, test_size=0.1, random_state=42)
            train, val = train_test_split(train_val, test_size=0.111, random_state=42)  # 0.111 of 0.9 = 0.1

            splits['train'].extend(train['subject_id'].tolist())
            splits['val'].extend(val['subject_id'].tolist())
            splits['test'].extend(test['subject_id'].tolist())

        # Save split files
        for split_name, subject_ids in splits.items():
            split_file = output_dir / f'{split_name}_subjects.txt'
            with open(split_file, 'w') as f:
                for subject_id in subject_ids:
                    f.write(f"{subject_id}\n")
            logger.info(f"Saved {split_name} subjects ({len(subject_ids)}) to: {split_file}")

    def _save_jsonl(self, cases: List[Dict], output_file: Path) -> None:
        """Save cases to JSONL file."""
        with open(output_file, 'w') as f:
            for case in cases:
                f.write(json.dumps(case) + '\n')
        logger.info(f"Saved {len(cases)} cases to: {output_file}")

    def _get_diagnosis_distribution(self, cases: List[Dict]) -> Dict[str, int]:
        """Get diagnosis distribution."""
        distribution = {}
        for case in cases:
            dx = case['diagnosis']['primary']
            distribution[dx] = distribution.get(dx, 0) + 1
        return distribution


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Process ADNIMERGE CSV for training')

    parser.add_argument('--input', type=str, required=True,
                       help='Path to ADNIMERGE.csv file')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--mode', type=str, choices=['mri', 'clinical', 'both'],
                       default='both',
                       help='Processing mode')
    parser.add_argument('--num_samples', type=int,
                       help='Limit number of samples for clinical text generation')

    args = parser.parse_args()

    # Create processor
    processor = ADNIMERGEProcessor(Path(args.input))

    # Process based on mode
    if args.mode in ['mri', 'both']:
        processor.process_for_mri_training(Path(args.output_dir))

    if args.mode in ['clinical', 'both']:
        processor.process_for_clinical_text(
            Path(args.output_dir),
            num_samples=args.num_samples
        )

    logger.info("Processing complete!")


if __name__ == '__main__':
    main()
