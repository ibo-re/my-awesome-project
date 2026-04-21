#!/usr/bin/env python3
"""
Download OASIS MRI dataset
Note: Requires registration at https://www.oasis-brains.org/
"""

from pathlib import Path

def download_oasis():
    """Instructions for downloading OASIS dataset"""

    print("=" * 60)
    print("OASIS MRI Dataset Download Instructions")
    print("=" * 60)
    print()
    print("OASIS requires registration before download.")
    print()
    print("Steps:")
    print("1. Go to: https://www.oasis-brains.org/")
    print("2. Create an account (free)")
    print("3. Sign the Data Use Agreement")
    print("4. Choose a dataset:")
    print("   - OASIS-1: Cross-sectional (young, middle, old adults)")
    print("   - OASIS-3: Longitudinal (1000+ participants)")
    print("5. Download via their web interface or AWS S3")
    print()
    print("AWS S3 Download (faster):")
    print("  aws s3 sync s3://oasis-brains/oasis1 data/mri_segmentation/raw/oasis/ --no-sign-request")
    print()
    print("Or use their download scripts:")
    print("  https://github.com/NrgXnat/oasis-scripts")
    print()
    print("=" * 60)
    print("Alternative: Use FreeSurfer to segment ADNI data")
    print("You already have ADNI MRI scans!")
    print("Run FreeSurfer segmentation on ADNI images to create training masks")
    print("=" * 60)

if __name__ == "__main__":
    download_oasis()
