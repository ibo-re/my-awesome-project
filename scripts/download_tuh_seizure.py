#!/usr/bin/env python3
"""
Download TUH TUSZ (Temple University Hospital Seizure Corpus)
Dataset with 8 seizure types for diagnostic classification

Requirements:
1. Register at https://isip.piconepress.com/projects/tuh_eeg/
2. Fill out data access form and email to help@nedcdata.org
3. Receive username and password
4. Run this script with your credentials
"""

import os
import subprocess
import argparse
from pathlib import Path
import getpass


# TUH TUSZ Dataset Information
DATASET_INFO = {
    'name': 'TUH Seizure Corpus (TUSZ)',
    'version': 'v2.0.3',
    'release_date': 'March 2024',
    'patients': '300+',
    'seizures': '3,050+',
    'seizure_types': [
        'FNSZ - Focal non-specific seizure',
        'GNSZ - Generalized non-specific seizure',
        'SPSZ - Simple partial seizure',
        'CPSZ - Complex partial seizure',
        'ABSZ - Absence seizure',
        'TNSZ - Tonic seizure',
        'TCSZ - Tonic-clonic seizure',
        'MYSZ - Myoclonic seizure'
    ],
    'size': '~150 GB',
    'format': 'EDF (European Data Format)',
    'annotations': '.tse (time-synchronous events), .lbl (label files)',
}


def print_dataset_info():
    """Print information about the TUH TUSZ dataset"""
    print("=" * 70)
    print(f"  {DATASET_INFO['name']} - {DATASET_INFO['version']}")
    print("=" * 70)
    print(f"Released: {DATASET_INFO['release_date']}")
    print(f"Patients: {DATASET_INFO['patients']}")
    print(f"Seizures: {DATASET_INFO['seizures']}")
    print(f"Dataset Size: {DATASET_INFO['size']}")
    print(f"\nSeizure Types ({len(DATASET_INFO['seizure_types'])}):")
    for st in DATASET_INFO['seizure_types']:
        print(f"  • {st}")
    print("=" * 70)


def print_access_instructions():
    """Print instructions for getting access to TUH dataset"""
    print("\n📋 HOW TO GET ACCESS:")
    print("=" * 70)
    print("1. Go to: https://isip.piconepress.com/projects/tuh_eeg/")
    print("2. Click on 'Downloads' or go to resources page")
    print("3. Fill out the data access request form")
    print("4. Email the signed form to: help@nedcdata.org")
    print("   Subject: 'Download The TUH EEG Corpus'")
    print("5. Wait for approval (usually 1-3 business days)")
    print("6. You'll receive:")
    print("   • Username: nedc-eeg")
    print("   • Password: (sent via email)")
    print("=" * 70)
    print("\n⚠️  NOTE: Data sharing or IRB agreements are NOT needed!")
    print("=" * 70)


def check_rsync():
    """Check if rsync is installed"""
    try:
        result = subprocess.run(['rsync', '--version'],
                              capture_output=True,
                              text=True)
        if result.returncode == 0:
            print("✓ rsync is installed")
            return True
    except FileNotFoundError:
        print("✗ rsync is NOT installed")
        print("\nInstall rsync:")
        print("  Ubuntu/Debian: sudo apt-get install rsync")
        print("  macOS: brew install rsync")
        print("  Windows: Use WSL or Cygwin")
        return False
    return False


def download_tuh_seizure(output_dir: Path, version: str = "v2.0.3",
                         subset: str = None, username: str = None,
                         password: str = None, dry_run: bool = False):
    """
    Download TUH TUSZ dataset using rsync

    Args:
        output_dir: Directory to save dataset
        version: Dataset version (v2.0.0, v2.0.1, v2.0.2, v2.0.3)
        subset: Optional subset (train, dev, eval) or None for all
        username: TUH username (default: nedc-eeg)
        password: TUH password (from email)
        dry_run: If True, show what would be downloaded without downloading
    """

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Default username
    if username is None:
        username = "nedc-eeg"

    # Get password if not provided
    if password is None:
        password = getpass.getpass(f"Enter password for {username}: ")

    # Base rsync URL
    base_url = f"{username}@www.isip.piconepress.com:data/eeg/tuh_eeg_seizure/{version}/"

    # Add subset if specified
    if subset:
        if subset not in ['train', 'dev', 'eval']:
            print(f"ERROR: Invalid subset '{subset}'. Must be: train, dev, or eval")
            return False
        base_url += f"{subset}/"

    # rsync command
    rsync_cmd = [
        'rsync',
        '-auxvL',  # archive, update, compress, verbose, follow symlinks
        '--progress',  # show progress
        '--stats',  # show transfer statistics
    ]

    if dry_run:
        rsync_cmd.append('--dry-run')
        print("\n🔍 DRY RUN MODE - No files will be downloaded\n")

    rsync_cmd.extend([
        base_url,
        str(output_dir)
    ])

    print("\n" + "=" * 70)
    print("  Starting Download")
    print("=" * 70)
    print(f"Source: {base_url}")
    print(f"Destination: {output_dir}")
    print(f"Subset: {'All' if not subset else subset}")
    print("=" * 70)

    # Set password as environment variable for rsync
    env = os.environ.copy()
    env['RSYNC_PASSWORD'] = password

    try:
        # Run rsync
        print("\n⏳ Downloading... (This may take several hours for full dataset)")
        print("=" * 70)

        result = subprocess.run(
            rsync_cmd,
            env=env,
            text=True
        )

        if result.returncode == 0:
            print("\n" + "=" * 70)
            print("✓ Download completed successfully!")
            print("=" * 70)
            return True
        else:
            print("\n" + "=" * 70)
            print(f"✗ Download failed with code {result.returncode}")
            print("=" * 70)
            return False

    except KeyboardInterrupt:
        print("\n\n⚠️  Download interrupted by user")
        print("You can resume by running this script again")
        return False
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        return False


def verify_download(dataset_dir: Path):
    """Verify the downloaded dataset structure"""

    dataset_dir = Path(dataset_dir)

    print("\n" + "=" * 70)
    print("  Verifying Dataset")
    print("=" * 70)

    # Check for main directories
    expected_dirs = ['train', 'dev', 'eval']

    found_dirs = []
    for d in expected_dirs:
        if (dataset_dir / d).exists():
            found_dirs.append(d)
            print(f"✓ Found: {d}/")

    if not found_dirs:
        print("✗ No expected directories found")
        print(f"  Expected: {expected_dirs}")
        print(f"  In: {dataset_dir}")
        return False

    # Count files
    print(f"\nCounting files...")

    edf_count = len(list(dataset_dir.rglob("*.edf")))
    tse_count = len(list(dataset_dir.rglob("*.tse*")))
    lbl_count = len(list(dataset_dir.rglob("*.lbl*")))

    print(f"  EDF files (EEG data): {edf_count}")
    print(f"  TSE files (annotations): {tse_count}")
    print(f"  LBL files (labels): {lbl_count}")

    if edf_count > 0 and tse_count > 0:
        print("\n✓ Dataset appears valid!")
        print("=" * 70)
        return True
    else:
        print("\n✗ Dataset incomplete - missing files")
        print("=" * 70)
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Download TUH TUSZ Seizure Dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Show dataset info and access instructions
  python download_tuh_seizure.py --info

  # Dry run - see what would be downloaded
  python download_tuh_seizure.py --dry-run /path/to/save

  # Download only training set
  python download_tuh_seizure.py --subset train /path/to/save

  # Download full dataset (default)
  python download_tuh_seizure.py /data/tuh_seizure

  # Download with custom credentials
  python download_tuh_seizure.py --username myuser --password mypass /data/tuh_seizure
        """
    )

    parser.add_argument('output_dir', nargs='?', default=None,
                       help='Directory to save dataset')
    parser.add_argument('--version', default='v2.0.3',
                       help='Dataset version (default: v2.0.3)')
    parser.add_argument('--subset', choices=['train', 'dev', 'eval'],
                       help='Download only specific subset')
    parser.add_argument('--username', default='nedc-eeg',
                       help='TUH username (default: nedc-eeg)')
    parser.add_argument('--password',
                       help='TUH password (will prompt if not provided)')
    parser.add_argument('--dry-run', action='store_true',
                       help='Show what would be downloaded without downloading')
    parser.add_argument('--info', action='store_true',
                       help='Show dataset information and exit')
    parser.add_argument('--verify', action='store_true',
                       help='Verify existing download')

    args = parser.parse_args()

    # Show info
    print_dataset_info()

    if args.info:
        print_access_instructions()
        return

    # Check output directory
    if args.output_dir is None and not args.info:
        print("\n⚠️  No output directory specified!")
        print("\nUsage:")
        print("  python download_tuh_seizure.py /path/to/save/dataset")
        print("\nOr for more info:")
        print("  python download_tuh_seizure.py --info")
        return

    output_dir = Path(args.output_dir)

    # Verify existing download
    if args.verify:
        verify_download(output_dir)
        return

    # Check rsync
    if not check_rsync():
        return

    # Show access instructions if first time
    if not output_dir.exists() or len(list(output_dir.iterdir())) == 0:
        print_access_instructions()
        print("\n")
        response = input("Do you have TUH access credentials? (y/n): ")
        if response.lower() != 'y':
            print("\n⚠️  Please request access first (see instructions above)")
            return

    # Download
    success = download_tuh_seizure(
        output_dir=output_dir,
        version=args.version,
        subset=args.subset,
        username=args.username,
        password=args.password,
        dry_run=args.dry_run
    )

    # Verify if successful
    if success and not args.dry_run:
        verify_download(output_dir)

        print("\n📝 NEXT STEPS:")
        print("=" * 70)
        print("1. Run preprocessing script:")
        print(f"   python scripts/preprocess_tuh_seizure.py {output_dir}")
        print("\n2. This will:")
        print("   • Parse .tse annotation files")
        print("   • Extract 8 seizure type labels")
        print("   • Preprocess EEG data")
        print("   • Create train/val/test splits")
        print("=" * 70)


if __name__ == "__main__":
    main()
