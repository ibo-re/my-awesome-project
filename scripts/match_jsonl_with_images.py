#!/usr/bin/env python3
"""
Match JSONL diagnostic text files with existing local images.

Creates new train.jsonl, val.jsonl, test.jsonl files containing only
cases where corresponding images exist in the SAME split folder.

- train.jsonl -> only patients with images in train/ folder
- val.jsonl -> only patients with images in val/ folder
- test.jsonl -> only patients with images in test/ folder

Usage:
    python scripts/match_jsonl_with_images.py \
        --image_dir /media/ubuntu/38897C8201702E6D/adni-training \
        --jsonl_dir data/diagnostic_text \
        --output_dir data/diagnostic_text_matched
"""

import argparse
import json
import re
import os
from pathlib import Path
from collections import defaultdict


def extract_ptid(patient_id: str) -> str:
    """
    Extract PTID from patient_id.

    Examples:
        "ADNI_011_S_4222" -> "011_S_4222"
        "011_S_4222" -> "011_S_4222"
    """
    pattern = r'(\d{3}_S_\d{4,5})'
    match = re.search(pattern, patient_id)
    if match:
        return match.group(1)
    return None


def scan_local_images_by_split(image_dir: str, split: str) -> dict:
    """
    Scan local image directory for a specific split and return dict of PTIDs.

    Args:
        image_dir: Root image directory
        split: 'train', 'val', or 'test'

    Returns:
        {'011_S_4222': 'CN', '002_S_1018': 'AD', ...}
    """
    image_path = Path(image_dir) / split
    available = {}

    if not image_path.exists():
        print(f"  Warning: {image_path} does not exist")
        return available

    for diagnosis_dir in image_path.iterdir():
        if diagnosis_dir.is_dir():
            diagnosis = diagnosis_dir.name  # AD, CN, MCI
            for ptid_dir in diagnosis_dir.iterdir():
                if ptid_dir.is_dir():
                    ptid = ptid_dir.name
                    # Check if directory has any files (images)
                    has_files = any(ptid_dir.iterdir())
                    if has_files:
                        available[ptid] = diagnosis

    return available


def match_and_filter_jsonl(
    jsonl_dir: str,
    image_dir: str,
    output_dir: str
):
    """
    Match JSONL files with available images in the SAME split folder.
    """
    jsonl_path = Path(jsonl_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("="*60)
    print("MATCHING JSONL WITH LOCAL IMAGES (SAME SPLIT)")
    print("="*60)
    print(f"Image directory: {image_dir}")
    print(f"JSONL directory: {jsonl_dir}")
    print(f"Output directory: {output_dir}")

    stats = {}

    for split in ['train', 'val', 'test']:
        print(f"\n{'='*60}")
        print(f"Processing {split.upper()}")
        print(f"{'='*60}")

        # Scan images for THIS split only
        print(f"Scanning {split}/ folder for images...")
        available_ptids = scan_local_images_by_split(image_dir, split)
        print(f"  Found {len(available_ptids)} patients with images in {split}/")

        # Read JSONL file
        jsonl_file = jsonl_path / f'{split}.jsonl'
        output_file = output_path / f'{split}.jsonl'

        if not jsonl_file.exists():
            print(f"  Warning: {jsonl_file} not found, skipping")
            stats[split] = {'total': 0, 'matched': 0}
            continue

        total_records = 0
        matched_records = []
        diagnosis_counts = defaultdict(int)

        with open(jsonl_file, 'r') as f:
            for line in f:
                if not line.strip():
                    continue

                total_records += 1

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                patient_id = record.get('patient_id', '')
                ptid = extract_ptid(patient_id)

                # Check if this patient has images in THIS split
                if ptid and ptid in available_ptids:
                    img_diagnosis = available_ptids[ptid]

                    # Add image info to record
                    record['ptid'] = ptid
                    record['image_diagnosis'] = img_diagnosis
                    record['image_path'] = f"{split}/{img_diagnosis}/{ptid}"
                    record['has_local_image'] = True

                    matched_records.append(record)
                    diagnosis_counts[img_diagnosis] += 1

        # Write matched records
        with open(output_file, 'w') as f:
            for record in matched_records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')

        stats[split] = {
            'total': total_records,
            'matched': len(matched_records),
            'by_diagnosis': dict(diagnosis_counts)
        }

        print(f"  JSONL records: {total_records}")
        print(f"  Matched with images: {len(matched_records)}")
        print(f"  By diagnosis: {dict(diagnosis_counts)}")
        print(f"  Saved to: {output_file}")

    # Summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")

    total_original = sum(s['total'] for s in stats.values())
    total_matched = sum(s['matched'] for s in stats.values())

    print(f"\n| Split | Original | Matched | Match Rate |")
    print(f"|-------|----------|---------|------------|")
    for split, s in stats.items():
        rate = 100 * s['matched'] / s['total'] if s['total'] > 0 else 0
        print(f"| {split:5} | {s['total']:8} | {s['matched']:7} | {rate:9.1f}% |")

    overall_rate = 100 * total_matched / total_original if total_original > 0 else 0
    print(f"| TOTAL | {total_original:8} | {total_matched:7} | {overall_rate:9.1f}% |")

    # Create stats file
    stats_file = output_path / 'dataset_stats.json'
    with open(stats_file, 'w') as f:
        json.dump({
            'total_matched': total_matched,
            'train_cases': stats['train']['matched'],
            'val_cases': stats['val']['matched'],
            'test_cases': stats['test']['matched'],
            'original_total': total_original,
            'match_rate': total_matched / total_original if total_original > 0 else 0,
            'image_dir': str(image_dir),
            'jsonl_dir': str(jsonl_dir),
            'by_split': stats
        }, f, indent=2)

    print(f"\nOutput files:")
    print(f"  {output_path}/train.jsonl ({stats['train']['matched']} records)")
    print(f"  {output_path}/val.jsonl ({stats['val']['matched']} records)")
    print(f"  {output_path}/test.jsonl ({stats['test']['matched']} records)")
    print(f"  {output_path}/dataset_stats.json")


def main():
    parser = argparse.ArgumentParser(
        description='Match JSONL files with local images (same split)'
    )
    parser.add_argument(
        '--image_dir',
        default='/media/ubuntu/38897C8201702E6D/adni-training',
        help='Directory with local ADNI images (split/diagnosis/PTID structure)'
    )
    parser.add_argument(
        '--jsonl_dir',
        default='data/diagnostic_text',
        help='Directory with original JSONL files'
    )
    parser.add_argument(
        '--output_dir',
        default='data/diagnostic_text_matched',
        help='Output directory for matched JSONL files'
    )

    args = parser.parse_args()

    match_and_filter_jsonl(
        jsonl_dir=args.jsonl_dir,
        image_dir=args.image_dir,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()
