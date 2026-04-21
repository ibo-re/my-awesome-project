#!/usr/bin/env python3
"""
Download PMC-Patients dataset (167,000+ medical case reports)
Dataset: PubMed Central Case Reports
"""

import os
import subprocess
from pathlib import Path
import json

# Configuration
REPO_URL = "https://github.com/zhao-zy15/PMC-Patients.git"
OUTPUT_DIR = Path("data/diagnostic_text/raw/pmc-patients")
FINAL_DIR = Path("data/diagnostic_text")

def download_pmc_patients():
    """Clone PMC-Patients repository"""

    print("=" * 60)
    print("PMC-Patients Dataset Download")
    print("=" * 60)
    print(f"Repository: {REPO_URL}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Content: 167,000+ patient case reports")
    print("=" * 60)

    # Create output directory
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

    # Check if already exists
    if OUTPUT_DIR.exists():
        print(f"\n✓ Directory already exists: {OUTPUT_DIR}")
        print("Pulling latest changes...")
        try:
            subprocess.run(["git", "-C", str(OUTPUT_DIR), "pull"], check=True)
        except subprocess.CalledProcessError:
            print("Failed to pull. Directory might not be a git repo.")
    else:
        # Clone repository
        print("\nCloning repository...")
        try:
            subprocess.run(["git", "clone", REPO_URL, str(OUTPUT_DIR)], check=True)
            print(f"\n✓ Repository cloned successfully!")
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Clone failed: {e}")
            return

    # Check what files we have
    print("\nChecking downloaded files...")
    data_dir = OUTPUT_DIR / "data"
    if data_dir.exists():
        files = list(data_dir.glob("*.json"))
        print(f"Found {len(files)} JSON files")
        for f in files[:5]:
            print(f"  - {f.name}")
        if len(files) > 5:
            print(f"  ... and {len(files) - 5} more")

    print("\n" + "=" * 60)
    print("Next steps:")
    print("1. Run: python scripts/convert_pmc_to_training.py")
    print("2. This will convert PMC format to our training JSONL format")
    print("=" * 60)

if __name__ == "__main__":
    download_pmc_patients()
