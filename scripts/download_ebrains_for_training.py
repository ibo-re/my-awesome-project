#!/usr/bin/env python3
"""
Download ADNI images from EBRAINS bucket for training.

This script downloads images from EBRAINS ADNI-images folder and organizes them
to match the existing train.jsonl, val.jsonl, test.jsonl labels.

Usage:
    python scripts/download_ebrains_for_training.py --dest data/adni_images
    python scripts/download_ebrains_for_training.py --dest data/adni_images --dry_run
"""

import argparse
import json
import re
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
print("Script starting...", flush=True)

from ebrains_drive import BucketApiClient
print("Imports done.", flush=True)


def download_for_training(
    token: str,
    dest_dir: str,
    jsonl_dir: str = "data/diagnostic_text",
    bucket_name: str = "diagnosis-asistance-3d-llm-simulator",
    source_folder: str = "ADNI-images",
    dry_run: bool = False
):
    """
    Download ADNI images matching jsonl labels.

    Args:
        token: EBRAINS token
        dest_dir: Local destination directory
        jsonl_dir: Directory with train.jsonl, val.jsonl, test.jsonl
        bucket_name: EBRAINS bucket name
        source_folder: Source folder in bucket
        dry_run: If True, just show what would be downloaded
    """
    # Initialize client
    print(f"Connecting to bucket: {bucket_name}", flush=True)
    client = BucketApiClient(token=token)
    bucket = client.buckets.get_bucket(bucket_name)

    # Load patient IDs from jsonl files
    print(f"\nLoading patient IDs from {jsonl_dir}...", flush=True)
    subject_pattern = re.compile(r'(\d{3}_S_\d{4,5})')

    split_ids = {}
    for split in ['train', 'val', 'test']:
        jsonl_path = Path(jsonl_dir) / f'{split}.jsonl'
        if not jsonl_path.exists():
            print(f"  Warning: {jsonl_path} not found")
            continue

        ids = set()
        with open(jsonl_path, 'r') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    patient_id = data.get('patient_id', '')
                    match = subject_pattern.search(patient_id)
                    if match:
                        ids.add(match.group(1))

        split_ids[split] = ids
        print(f"  {split}: {len(ids)} patient IDs")

    all_patient_ids = set()
    for ids in split_ids.values():
        all_patient_ids.update(ids)
    print(f"  Total unique patients: {len(all_patient_ids)}")

    # List files in EBRAINS bucket
    print(f"\nListing files in {source_folder}/...", flush=True)
    all_files = list(bucket.ls(source_folder))
    print(f"  Found {len(all_files)} items in bucket")

    # Match files to patient IDs
    files_to_download = []
    for file_obj in all_files:
        filename = file_obj.name
        match = subject_pattern.search(filename)
        if match:
            ptid = match.group(1)
            if ptid in all_patient_ids:
                # Determine split
                for split, ids in split_ids.items():
                    if ptid in ids:
                        files_to_download.append({
                            'file_obj': file_obj,
                            'filename': filename,
                            'ptid': ptid,
                            'split': split
                        })
                        break

    print(f"\nMatched {len(files_to_download)} files to download")

    # Count by split
    split_counts = {}
    for f in files_to_download:
        split_counts[f['split']] = split_counts.get(f['split'], 0) + 1
    for split, count in split_counts.items():
        print(f"  {split}: {count} files")

    if dry_run:
        print("\n[DRY RUN] Would download to:")
        print(f"  {dest_dir}/train/images/")
        print(f"  {dest_dir}/val/images/")
        print(f"  {dest_dir}/test/images/")
        return

    # Create directories
    dest_path = Path(dest_dir)
    for split in ['train', 'val', 'test']:
        (dest_path / split / 'images').mkdir(parents=True, exist_ok=True)

    # Download files in parallel
    print(f"\nDownloading {len(files_to_download)} files...", flush=True)

    download_lock = threading.Lock()
    downloaded = [0]
    failed = [0]

    def download_file(item):
        try:
            file_obj = item['file_obj']
            split = item['split']
            filename = Path(item['filename']).name

            local_path = dest_path / split / 'images' / filename

            # Download
            content = file_obj.get_content()
            with open(local_path, 'wb') as f:
                f.write(content)

            with download_lock:
                downloaded[0] += 1
                if downloaded[0] % 50 == 0:
                    print(f"  Downloaded {downloaded[0]}/{len(files_to_download)}...", flush=True)
            return True
        except Exception as e:
            with download_lock:
                failed[0] += 1
            return False

    with ThreadPoolExecutor(max_workers=5) as executor:
        list(executor.map(download_file, files_to_download))

    # Summary
    print(f"\n{'='*60}")
    print("DOWNLOAD COMPLETE")
    print(f"{'='*60}")
    print(f"Downloaded: {downloaded[0]}")
    print(f"Failed: {failed[0]}")
    print(f"\nData saved to: {dest_dir}/")
    print(f"\nTo train:")
    print(f"  python training/train_unet3d.py --data_dir {dest_dir}")


def main():
    parser = argparse.ArgumentParser(description='Download ADNI images from EBRAINS for training')
    parser.add_argument('--dest', default='data/adni_images', help='Destination directory')
    parser.add_argument('--jsonl_dir', default='data/diagnostic_text', help='Directory with jsonl files')
    parser.add_argument('--bucket', default='diagnosis-asistance-3d-llm-simulator', help='Bucket name')
    parser.add_argument('--source', default='ADNI-images', help='Source folder in bucket')
    parser.add_argument('--dry_run', action='store_true', help='Show what would be downloaded')

    args = parser.parse_args()

    # Hardcoded token (update as needed)
    TOKEN = "eyJhbGciOiJSUzI1NiIsInR5cCIgOiAiSldUIiwia2lkIiA6ICJLYU01NTRCM2RmMHBIamZYWi1aRl94bUUwMThPS1R0RkNjMjR3aVVqQmFvIn0.eyJleHAiOjE3NjU4MTU2MjMsImlhdCI6MTc2NTc3MjQyMywiYXV0aF90aW1lIjoxNzY1NzI1ODQyLCJqdGkiOiJlMTE5NGEwYS0xOTBlLTQ3YTktYTAzMi00NDc3YjM3NTRiMzAiLCJpc3MiOiJodHRwczovL2lhbS5lYnJhaW5zLmV1L2F1dGgvcmVhbG1zL2hicCIsImF1ZCI6WyJqdXB5dGVyaHViIiwianVweXRlcmh1Yi1qc2MiLCJ0ZWFtIiwiZ3JvdXAiXSwic3ViIjoiNmRmMDczNDktMjBlNS00YWM1LWJkZWUtYTI1Mjc5YzIyNjk3IiwidHlwIjoiQmVhcmVyIiwiYXpwIjoiZGF0YS1wcm94eS1mcm9udCIsInNpZCI6IjZjNmU1MzRkLWEyZTMtNGIxNS1hMDcwLWUwZmE0Zjk4ZDczYiIsImFsbG93ZWQtb3JpZ2lucyI6WyJodHRwczovL2RhdGEtcHJveHkuZWJyYWlucy5ldSIsImh0dHBzOi8vZGF0YS1wcm94eS1wcm9kLmVicmFpbnMuZXUiLCJodHRwczovL2RhdGEtcHJveHktcHBkLmVicmFpbnMuZXUiXSwic2NvcGUiOiJwcm9maWxlIHJvbGVzIGVtYWlsIG9wZW5pZCBncm91cCB0ZWFtIiwiZW1haWxfdmVyaWZpZWQiOnRydWUsIm5hbWUiOiJCYXJhYSBSYXllZCIsIm1pdHJlaWQtc3ViIjoiMzgxMjAyNDcxNDY4NjA5MyIsInByZWZlcnJlZF91c2VybmFtZSI6ImJyaXVjIiwiZ2l2ZW5fbmFtZSI6IkJhcmFhIiwiZmFtaWx5X25hbWUiOiJSYXllZCIsImVtYWlsIjoiYmFyYWFyYXllZEBvZ3IuaXVjLmVkdS50ciJ9.euzYvJoB4uUEc_DcYFSvEIaa2yMjeNAg0I_QGwEELuIsS-h7CA0qwXD_6uhXMHIC-QrYUOYQsvrApRZvgmld6aYaMcerkG1fUlXWc9U1SoM2aJUKX3erfDE35ysBae16uk71YVKSXK7gWeSfKrHK214c7CjPhCW0rYOTeA6U-5qCGSlz26SZVDtxC71_bODJEDPJuT5eFZtEyMQolkkRdlnTWea7gAtvl4jU8t5uvLj1ycS30EXfE_Eo74Sn6f7gcuBNcuO08uYG0j3hxYDZN2rcXsKTSlS11OOfKuh-LuU2b8MSifl5uoHPMA9cxC_988nr0DWtyZ66FEoDSKH7pw"

    download_for_training(
        token=TOKEN,
        dest_dir=args.dest,
        jsonl_dir=args.jsonl_dir,
        bucket_name=args.bucket,
        source_folder=args.source,
        dry_run=args.dry_run
    )


if __name__ == '__main__':
    main()
