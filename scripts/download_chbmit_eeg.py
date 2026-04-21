#!/usr/bin/env python3
"""
Download CHB-MIT Scalp EEG Database from PhysioNet
Dataset: 42.6GB, 24 patients, 198 seizure events
"""

import os
import subprocess
from pathlib import Path

# Configuration
BASE_URL = "https://physionet.org/files/chbmit/1.0.0/"
OUTPUT_DIR = Path("/media/ubuntu/38897C8201702E6D/chbmit_eeg")

def download_chbmit():
    """Download CHB-MIT dataset using wget"""

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CHB-MIT Scalp EEG Database Download")
    print("=" * 60)
    print(f"URL: {BASE_URL}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Size: ~42.6 GB")
    print("=" * 60)

    # Check if wget is installed
    try:
        subprocess.run(["wget", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ERROR: wget not installed")
        print("Install with: sudo apt-get install wget")
        return

    # Download with wget
    print("\nStarting download...")
    print("This will take a while (42.6 GB)...")

    cmd = [
        "wget",
        "-r",  # Recursive
        "-N",  # Only download newer files
        "-c",  # Continue partial downloads
        "-np", # No parent directories
        "--reject", "index.html*",  # Skip index files
        "-P", str(OUTPUT_DIR),
        BASE_URL
    ]

    try:
        subprocess.run(cmd, check=True)
        print("\n✓ Download completed successfully!")
        print(f"Data saved to: {OUTPUT_DIR}")

        # Show directory structure
        print("\nDirectory structure:")
        subprocess.run(["tree", "-L", "2", str(OUTPUT_DIR)], check=False)

    except subprocess.CalledProcessError as e:
        print(f"\n✗ Download failed: {e}")
        return

    print("\n" + "=" * 60)
    print("Next steps:")
    print("1. Run: python scripts/preprocess_chbmit_eeg.py")
    print("2. This will convert EDF files to NumPy arrays")
    print("=" * 60)

if __name__ == "__main__":
    download_chbmit()
