#!/usr/bin/env python3
"""
Organize ADNI DCM images within EBRAINS bucket by train/val/test splits.

This script:
1. Reads DCM paths from dcm_path.txt
2. Matches with train.jsonl, val.jsonl, test.jsonl labels
3. Copies matched images to organized folder structure within EBRAINS

EBRAINS Structure (after organizing):
    ADNI-training/
        ├── train/AD/002_S_0619/*.dcm
        ├── train/MCI/003_S_0907/*.dcm
        ├── train/CN/005_S_0222/*.dcm
        ├── val/...
        └── test/...

Usage:
    python scripts/organize_s3_adni.py --dry_run
    python scripts/organize_s3_adni.py
"""

import argparse
import re
import json
import logging
from pathlib import Path
from typing import Dict, List
from concurrent.futures import ThreadPoolExecutor
import threading
from io import BytesIO

from ebrains_drive import BucketApiClient

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EbrainsOrganizer:
    """Organize ADNI images within EBRAINS bucket by split/diagnosis."""

    def __init__(
        self,
        ebrains_token: str,
        ebrains_bucket: str,
        dest_folder: str = "ADNI-training"
    ):
        self.ebrains_bucket_name = ebrains_bucket
        self.dest_folder = dest_folder.strip('/')

        # Initialize EBRAINS client
        logger.info(f"Connecting to EBRAINS bucket: {ebrains_bucket}")
        self.ebrains_client = BucketApiClient(token=ebrains_token)
        self.bucket = self.ebrains_client.buckets.get_bucket(ebrains_bucket)

        # Pattern to extract subject ID (e.g., 002_S_0619)
        self.subject_pattern = re.compile(r'(\d{3}_S_\d{4,5})')

    def load_jsonl_labels(self, jsonl_dir: str) -> Dict[str, Dict]:
        """
        Load labels from jsonl files.

        Returns:
            Dict mapping PTID -> {split, diagnosis}
        """
        jsonl_dir = Path(jsonl_dir)
        labels = {}

        for split in ['train', 'val', 'test']:
            jsonl_path = jsonl_dir / f'{split}.jsonl'
            if not jsonl_path.exists():
                logger.warning(f"Not found: {jsonl_path}")
                continue

            count = 0
            with open(jsonl_path, 'r') as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        patient_id = data.get('patient_id', '')
                        diagnosis = data.get('diagnosis', data.get('label', ''))

                        # Handle if diagnosis is a dict
                        if isinstance(diagnosis, dict):
                            # Try common keys: primary, label, name
                            diagnosis = diagnosis.get('primary', diagnosis.get('label', diagnosis.get('name', '')))

                        # Normalize diagnosis labels to short form
                        if diagnosis:
                            diagnosis_lower = diagnosis.lower()
                            if 'normal' in diagnosis_lower or diagnosis == 'CN':
                                diagnosis = 'CN'
                            elif 'alzheimer' in diagnosis_lower or diagnosis == 'AD':
                                diagnosis = 'AD'
                            elif 'mild cognitive' in diagnosis_lower or 'mci' in diagnosis_lower or diagnosis == 'MCI':
                                diagnosis = 'MCI'

                        # Extract PTID: "ADNI_002_S_0619" -> "002_S_0619"
                        match = self.subject_pattern.search(patient_id)
                        if match:
                            ptid = match.group(1)
                            labels[ptid] = {
                                'split': split,
                                'diagnosis': diagnosis
                            }
                            count += 1

            logger.info(f"Loaded {count} labels from {split}.jsonl")

        return labels

    def load_dcm_paths(self, dcm_paths_file: str) -> Dict[str, str]:
        """
        Load DCM folder paths from file.

        Returns:
            Dict mapping PTID -> DCM folder path
        """
        dcm_paths = {}

        with open(dcm_paths_file, 'r') as f:
            for line in f:
                path = line.strip()
                if path:
                    match = self.subject_pattern.search(path)
                    if match:
                        ptid = match.group(1)
                        # Keep first path for each PTID (or prefer MP-RAGE)
                        if ptid not in dcm_paths:
                            dcm_paths[ptid] = path
                        elif 'MPRAGE' in path.upper() or 'MP-RAGE' in path.upper():
                            dcm_paths[ptid] = path

        logger.info(f"Loaded {len(dcm_paths)} DCM paths")
        return dcm_paths

    def organize(
        self,
        jsonl_dir: str,
        dcm_paths_file: str,
        dry_run: bool = False
    ):
        """
        Match DCM paths with labels and organize within EBRAINS.

        Args:
            jsonl_dir: Directory containing train.jsonl, val.jsonl, test.jsonl
            dcm_paths_file: File with DCM folder paths
            dry_run: If True, don't copy, just show what would happen
        """
        # Load labels and DCM paths
        labels = self.load_jsonl_labels(jsonl_dir)
        dcm_paths = self.load_dcm_paths(dcm_paths_file)

        if not labels:
            logger.error("No labels found!")
            return

        if not dcm_paths:
            logger.error("No DCM paths found!")
            return

        # Match
        logger.info(f"\n{'='*60}")
        logger.info("MATCHING RESULTS")
        logger.info(f"{'='*60}")

        matched = []
        missing_images = []

        # Find matches
        for ptid, label_info in labels.items():
            if ptid in dcm_paths:
                matched.append({
                    'ptid': ptid,
                    'dcm_path': dcm_paths[ptid],
                    'split': label_info['split'],
                    'diagnosis': label_info['diagnosis']
                })
            else:
                missing_images.append(ptid)

        # Stats by split and diagnosis
        split_counts = {}
        diag_counts = {}
        for m in matched:
            split = m['split']
            diag = m['diagnosis']
            split_counts[split] = split_counts.get(split, 0) + 1
            diag_counts[diag] = diag_counts.get(diag, 0) + 1

        logger.info(f"\nTotal matched: {len(matched)}")
        logger.info(f"Missing images (have label, no DCM): {len(missing_images)}")

        logger.info(f"\nBy split:")
        for split, count in sorted(split_counts.items()):
            logger.info(f"  {split}: {count}")

        logger.info(f"\nBy diagnosis:")
        for diag, count in sorted(diag_counts.items()):
            logger.info(f"  {diag}: {count}")

        if len(matched) == 0:
            logger.error("No matches! Check PTID format.")
            return

        # Copy or dry run
        if dry_run:
            logger.info(f"\n[DRY RUN] Would organize {len(matched)} folders to:")
            logger.info(f"  {self.dest_folder}/train/AD/PTID/*.dcm")
            logger.info(f"  {self.dest_folder}/train/MCI/PTID/*.dcm")
            logger.info(f"  {self.dest_folder}/train/CN/PTID/*.dcm")
            logger.info(f"  {self.dest_folder}/val/...")
            logger.info(f"  {self.dest_folder}/test/...")

            # Show sample
            logger.info(f"\nSample transfers:")
            for m in matched[:5]:
                dest_path = f"{self.dest_folder}/{m['split']}/{m['diagnosis']}/{m['ptid']}/"
                logger.info(f"  {m['dcm_path']} -> {dest_path}")
        else:
            self._copy_matched(matched)

    def _copy_matched(self, matched: List[Dict]):
        """Copy matched DCM folders to organized structure within EBRAINS."""
        logger.info(f"\n{'='*60}")
        logger.info("ORGANIZING WITHIN EBRAINS")
        logger.info(f"{'='*60}")

        total_files = 0
        total_failed = 0
        total_skipped = 0
        copy_lock = threading.Lock()

        for i, item in enumerate(matched):
            ptid = item['ptid']
            dcm_path = item['dcm_path']
            split = item['split']
            diagnosis = item['diagnosis']

            # Check if already organized (destination folder exists)
            dest_check_path = f"{self.dest_folder}/{split}/{diagnosis}/{ptid}"
            skip = False
            try:
                for _ in self.bucket.ls(dest_check_path):
                    skip = True
                    break
            except Exception:
                pass

            if skip:
                logger.info(f"[{i+1}/{len(matched)}] Skipping: {ptid}")
                total_skipped += 1
                continue

            logger.info(f"\n[{i+1}/{len(matched)}] {ptid} ({split}/{diagnosis})")
            logger.info(f"  Source: {dcm_path}")

            # List DCM files in folder
            try:
                files = list(self.bucket.ls(dcm_path))
                dcm_files = [f for f in files if f.name.lower().endswith('.dcm')]
                logger.info(f"  Found {len(dcm_files)} DCM files")
            except Exception as e:
                logger.error(f"  Failed to list folder: {e}")
                total_failed += 1
                continue

            if not dcm_files:
                logger.warning(f"  No DCM files found, skipping")
                continue

            # Copy each DCM file
            uploaded = [0]
            failed = [0]

            def copy_dcm(file_obj):
                try:
                    # Get filename
                    filename = Path(file_obj.name).name

                    # Destination path within EBRAINS
                    dest_path = f"{self.dest_folder}/{split}/{diagnosis}/{ptid}/{filename}"

                    # Download content
                    content = file_obj.get_content()

                    # Upload to new location
                    self.bucket.upload(BytesIO(content), dest_path)

                    with copy_lock:
                        uploaded[0] += 1
                    return True
                except Exception as e:
                    with copy_lock:
                        failed[0] += 1
                    return False

            # Parallel copy
            with ThreadPoolExecutor(max_workers=5) as executor:
                list(executor.map(copy_dcm, dcm_files))

            total_files += uploaded[0]
            total_failed += failed[0]
            logger.info(f"  Copied: {uploaded[0]}, Failed: {failed[0]}")

        # Summary
        logger.info(f"\n{'='*60}")
        logger.info("SUMMARY")
        logger.info(f"{'='*60}")
        logger.info(f"Total files copied: {total_files}")
        logger.info(f"Total skipped: {total_skipped}")
        logger.info(f"Total failed: {total_failed}")
        logger.info(f"\nOrganized structure in EBRAINS:")
        logger.info(f"  {self.dest_folder}/")
        logger.info(f"    ├── train/AD/PTID/*.dcm")
        logger.info(f"    ├── train/MCI/PTID/*.dcm")
        logger.info(f"    ├── train/CN/PTID/*.dcm")
        logger.info(f"    ├── val/...")
        logger.info(f"    └── test/...")


def main():
    parser = argparse.ArgumentParser(
        description='Organize ADNI images within EBRAINS bucket by split/diagnosis'
    )

    parser.add_argument('--ebrains_bucket', default='diagnosis-asistance-3d-llm-simulator',
                       help='EBRAINS bucket name')
    parser.add_argument('--dest_folder', default='ADNI-training',
                       help='Destination folder within EBRAINS (default: ADNI-training)')
    parser.add_argument('--jsonl_dir', default='data/diagnostic_text',
                       help='Directory with train.jsonl, val.jsonl, test.jsonl')
    parser.add_argument('--dcm_paths', default='scripts/dcm_path.txt',
                       help='File with DCM folder paths')
    parser.add_argument('--dry_run', action='store_true',
                       help='Show what would be done without copying')

    args = parser.parse_args()

    # EBRAINS token (update as needed)
    EBRAINS_TOKEN = "eyJhbGciOiJSUzI1NiIsInR5cCIgOiAiSldUIiwia2lkIiA6ICJLYU01NTRCM2RmMHBIamZYWi1aRl94bUUwMThPS1R0RkNjMjR3aVVqQmFvIn0.eyJleHAiOjE3NjYyODk3OTAsImlhdCI6MTc2NjI0NjU5MCwiYXV0aF90aW1lIjoxNzY1NzI1ODQyLCJqdGkiOiI4YjlhZGU0YS02Mzg5LTQ2YzAtODJkMC0xNGZmOTI2OGI4ODIiLCJpc3MiOiJodHRwczovL2lhbS5lYnJhaW5zLmV1L2F1dGgvcmVhbG1zL2hicCIsImF1ZCI6WyJqdXB5dGVyaHViIiwianVweXRlcmh1Yi1qc2MiLCJ0ZWFtIiwiZ3JvdXAiXSwic3ViIjoiNmRmMDczNDktMjBlNS00YWM1LWJkZWUtYTI1Mjc5YzIyNjk3IiwidHlwIjoiQmVhcmVyIiwiYXpwIjoiZGF0YS1wcm94eS1mcm9udCIsInNpZCI6IjZjNmU1MzRkLWEyZTMtNGIxNS1hMDcwLWUwZmE0Zjk4ZDczYiIsImFsbG93ZWQtb3JpZ2lucyI6WyJodHRwczovL2RhdGEtcHJveHkuZWJyYWlucy5ldSIsImh0dHBzOi8vZGF0YS1wcm94eS1wcm9kLmVicmFpbnMuZXUiLCJodHRwczovL2RhdGEtcHJveHktcHBkLmVicmFpbnMuZXUiXSwic2NvcGUiOiJwcm9maWxlIHJvbGVzIGVtYWlsIG9wZW5pZCBncm91cCB0ZWFtIiwiZW1haWxfdmVyaWZpZWQiOnRydWUsIm5hbWUiOiJCYXJhYSBSYXllZCIsIm1pdHJlaWQtc3ViIjoiMzgxMjAyNDcxNDY4NjA5MyIsInByZWZlcnJlZF91c2VybmFtZSI6ImJyaXVjIiwiZ2l2ZW5fbmFtZSI6IkJhcmFhIiwiZmFtaWx5X25hbWUiOiJSYXllZCIsImVtYWlsIjoiYmFyYWFyYXllZEBvZ3IuaXVjLmVkdS50ciJ9.Zr0-r6L05gL9OujwOj1ytfAeelYvQClsbChuyPQiYx-TKuP0pujhPqoApqdByPWTquvGnoqZRc9KLy1MYZyMK7xXBWewfBYnGV9mlbVJsQQBXGuj_Eou902Q7viqOJS_CRLZoi6MWRId4WVwmIxM6zEI-B4CMibQpXXPy3RlZ7xqL5_Qi3wpkq26UaqV2n-VAUm6_t2VbIGwMWLWDz9H7vbrxTjzWMqg2zKeSuSNJIECNAQZrXLUKNWoJh_wWWg2fu5zHuMLL93yOuISu6pb6XzdA0da6QecUDzKanWbkG-l1HG-UZrHSn5-cz4VVfqnyfdiK6V_pmDsU12be6lCAA"

    organizer = EbrainsOrganizer(
        ebrains_token=EBRAINS_TOKEN,
        ebrains_bucket=args.ebrains_bucket,
        dest_folder=args.dest_folder
    )

    organizer.organize(
        jsonl_dir=args.jsonl_dir,
        dcm_paths_file=args.dcm_paths,
        dry_run=args.dry_run
    )


if __name__ == '__main__':
    main()
