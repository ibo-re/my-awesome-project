#!/usr/bin/env python3
"""
Example: Processing ADNI ADNIMERGE data

This script demonstrates how to process ADNIMERGE.csv and integrate it
into your training pipeline.

Prerequisites:
    1. Downloaded ADNIMERGE.csv from ADNI LONI IDA
    2. Saved to data/raw/ADNIMERGE.csv

Usage:
    python examples/process_adni_example.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from preprocessing.adnimerge_processor import ADNIMERGEProcessor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Main example function."""

    # Path to your ADNIMERGE.csv file
    adnimerge_path = Path('data/raw/ADNIMERGE.csv')

    # Check if file exists
    if not adnimerge_path.exists():
        logger.error(f"ADNIMERGE.csv not found at: {adnimerge_path}")
        logger.error("Please download ADNIMERGE.csv from ADNI and place it in data/raw/")
        logger.error("Visit: https://ida.loni.usc.edu/")
        return

    logger.info("="*60)
    logger.info("ADNI ADNIMERGE Processing Example")
    logger.info("="*60)

    # Initialize processor
    processor = ADNIMERGEProcessor(adnimerge_path)

    # Show basic statistics
    logger.info("\n" + "="*60)
    logger.info("Dataset Overview")
    logger.info("="*60)
    logger.info(f"Total rows: {len(processor.df)}")
    logger.info(f"Columns: {len(processor.df.columns)}")

    # Show diagnosis distribution
    if 'DX' in processor.df.columns:
        logger.info("\nDiagnosis distribution:")
        dx_counts = processor.df['DX'].value_counts()
        for dx, count in dx_counts.items():
            logger.info(f"  {dx}: {count}")

    # ========================================
    # Example 1: Generate Clinical Text Data
    # ========================================
    logger.info("\n" + "="*60)
    logger.info("Example 1: Generate Clinical Text for BioGPT Training")
    logger.info("="*60)

    clinical_output_dir = Path('data/diagnostic_text_adni')
    logger.info(f"Output directory: {clinical_output_dir}")

    # Generate limited number of samples for testing (remove limit for full dataset)
    processor.process_for_clinical_text(
        output_dir=clinical_output_dir,
        num_samples=100  # Remove this parameter to process all samples
    )

    logger.info("\nGenerated files:")
    for file in clinical_output_dir.glob('*.jsonl'):
        logger.info(f"  - {file.name}")

    # Show example case
    logger.info("\nExample generated clinical case:")
    import json
    train_file = clinical_output_dir / 'train.jsonl'
    if train_file.exists():
        with open(train_file, 'r') as f:
            first_case = json.loads(f.readline())
            logger.info(json.dumps(first_case, indent=2))

    # ========================================
    # Example 2: Generate MRI Metadata
    # ========================================
    logger.info("\n" + "="*60)
    logger.info("Example 2: Generate MRI Metadata")
    logger.info("="*60)

    mri_output_dir = Path('data/mri_segmentation_adni')
    logger.info(f"Output directory: {mri_output_dir}")

    processor.process_for_mri_training(output_dir=mri_output_dir)

    logger.info("\nGenerated files:")
    for file in mri_output_dir.glob('*'):
        logger.info(f"  - {file.name}")

    # Show metadata preview
    logger.info("\nMetadata preview:")
    import pandas as pd
    metadata_file = mri_output_dir / 'adni_metadata.csv'
    if metadata_file.exists():
        metadata = pd.read_csv(metadata_file)
        logger.info(f"\n{metadata.head().to_string()}")
        logger.info(f"\nTotal subjects: {metadata['subject_id'].nunique()}")
        logger.info(f"Total scans: {len(metadata)}")

    # ========================================
    # Next Steps
    # ========================================
    logger.info("\n" + "="*60)
    logger.info("Next Steps")
    logger.info("="*60)
    logger.info("""
1. Review the generated data in:
   - {clinical_output_dir}
   - {mri_output_dir}

2. For clinical text training:
   python training/train_biogpt.py \\
       --data_dir {clinical_output_dir} \\
       --epochs 20 \\
       --batch_size 8

3. For MRI training (after organizing your MRI files):
   python training/train_unet3d.py \\
       --data_dir {mri_output_dir} \\
       --epochs 50

4. Read the integration guide:
   cat data/ADNI_INTEGRATION_GUIDE.md

Enjoy training with ADNI data!
    """.format(
        clinical_output_dir=clinical_output_dir,
        mri_output_dir=mri_output_dir
    ))


if __name__ == '__main__':
    main()
