#!/usr/bin/env python3
"""
Validate that all records in diagnostic_text_matched have corresponding images.

This script checks every record in the matched JSONL files and verifies that:
1. The image_path field exists
2. The corresponding directory exists in the image directory
3. The directory contains at least one file

Usage:
    python scripts/validate_matched_data.py \
        --image_dir /media/ubuntu/38897C8201702E6D/adni-training \
        --matched_dir data/diagnostic_text_matched
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict


def validate_matched_data(image_dir: str, matched_dir: str):
    """
    Validate all matched records have corresponding images.
    """
    image_path = Path(image_dir)
    matched_path = Path(matched_dir)

    print("=" * 70)
    print("VALIDATING MATCHED DATA")
    print("=" * 70)
    print(f"Image directory: {image_dir}")
    print(f"Matched JSONL directory: {matched_dir}")
    print()

    all_valid = True
    total_records = 0
    valid_records = 0
    missing_records = []

    stats = {}

    for split in ['train', 'val', 'test']:
        jsonl_file = matched_path / f'{split}.jsonl'

        if not jsonl_file.exists():
            print(f"⚠️  {split}.jsonl not found, skipping")
            continue

        print(f"\n{'=' * 70}")
        print(f"Checking {split.upper()}")
        print(f"{'=' * 70}")

        split_total = 0
        split_valid = 0
        split_missing = []
        diagnosis_counts = defaultdict(lambda: {'valid': 0, 'missing': 0})

        with open(jsonl_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"  ❌ Line {line_num}: Invalid JSON - {e}")
                    continue

                split_total += 1
                total_records += 1

                patient_id = record.get('patient_id', 'UNKNOWN')
                ptid = record.get('ptid', 'UNKNOWN')
                rel_image_path = record.get('image_path', '')
                image_diagnosis = record.get('image_diagnosis', 'UNKNOWN')

                if not rel_image_path:
                    split_missing.append({
                        'line': line_num,
                        'patient_id': patient_id,
                        'reason': 'No image_path field'
                    })
                    diagnosis_counts[image_diagnosis]['missing'] += 1
                    continue

                # Check if directory exists
                full_image_path = image_path / rel_image_path

                if not full_image_path.exists():
                    split_missing.append({
                        'line': line_num,
                        'patient_id': patient_id,
                        'ptid': ptid,
                        'image_path': str(full_image_path),
                        'reason': 'Directory does not exist'
                    })
                    diagnosis_counts[image_diagnosis]['missing'] += 1
                    continue

                # Check if directory has files
                files = list(full_image_path.iterdir())
                if not files:
                    split_missing.append({
                        'line': line_num,
                        'patient_id': patient_id,
                        'ptid': ptid,
                        'image_path': str(full_image_path),
                        'reason': 'Directory is empty'
                    })
                    diagnosis_counts[image_diagnosis]['missing'] += 1
                    continue

                # Valid record
                split_valid += 1
                valid_records += 1
                diagnosis_counts[image_diagnosis]['valid'] += 1

        # Print split summary
        print(f"\n  Total records: {split_total}")
        print(f"  ✅ Valid (with images): {split_valid}")
        print(f"  ❌ Missing images: {len(split_missing)}")

        if split_total > 0:
            match_rate = 100 * split_valid / split_total
            print(f"  Match rate: {match_rate:.1f}%")

        # Print diagnosis breakdown
        print(f"\n  By diagnosis:")
        for diag in sorted(diagnosis_counts.keys()):
            counts = diagnosis_counts[diag]
            print(f"    {diag}: {counts['valid']} valid, {counts['missing']} missing")

        # Show missing records (first 10)
        if split_missing:
            all_valid = False
            print(f"\n  ⚠️  First {min(10, len(split_missing))} missing records:")
            for item in split_missing[:10]:
                print(f"    Line {item['line']}: {item.get('ptid', item['patient_id'])} - {item['reason']}")

            if len(split_missing) > 10:
                print(f"    ... and {len(split_missing) - 10} more")

            missing_records.extend([{**item, 'split': split} for item in split_missing])

        stats[split] = {
            'total': split_total,
            'valid': split_valid,
            'missing': len(split_missing)
        }

    # Overall summary
    print(f"\n{'=' * 70}")
    print("VALIDATION SUMMARY")
    print(f"{'=' * 70}")

    print(f"\n| Split | Total | Valid | Missing | Rate |")
    print(f"|-------|-------|-------|---------|------|")
    for split, s in stats.items():
        rate = 100 * s['valid'] / s['total'] if s['total'] > 0 else 0
        status = "✅" if s['missing'] == 0 else "❌"
        print(f"| {split:5} | {s['total']:5} | {s['valid']:5} | {s['missing']:7} | {rate:4.1f}% | {status}")

    total_missing = total_records - valid_records
    overall_rate = 100 * valid_records / total_records if total_records > 0 else 0
    print(f"| TOTAL | {total_records:5} | {valid_records:5} | {total_missing:7} | {overall_rate:4.1f}% |")

    if all_valid:
        print(f"\n✅ ALL RECORDS VALIDATED SUCCESSFULLY!")
        print(f"   Every record in diagnostic_text_matched has corresponding images.")
    else:
        print(f"\n❌ VALIDATION FAILED!")
        print(f"   {total_missing} records are missing corresponding images.")
        print(f"   You may need to re-run the matching script or check your image directory.")

    return all_valid, missing_records


def main():
    parser = argparse.ArgumentParser(
        description='Validate matched JSONL files have corresponding images'
    )
    parser.add_argument(
        '--image_dir',
        default='/media/ubuntu/38897C8201702E6D/adni-training',
        help='Directory with ADNI images'
    )
    parser.add_argument(
        '--matched_dir',
        default='data/diagnostic_text_matched',
        help='Directory with matched JSONL files'
    )

    args = parser.parse_args()

    validate_matched_data(
        image_dir=args.image_dir,
        matched_dir=args.matched_dir
    )


if __name__ == '__main__':
    main()
