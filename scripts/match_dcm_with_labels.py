#!/usr/bin/env python3
"""
Match DCM paths with JSONL labels to create training dataset.

Usage:
    python scripts/match_dcm_with_labels.py --dcm_paths scripts/dcm_path.txt --jsonl_dir data/diagnostic_text --output data/matched_dataset.csv
"""

import argparse
import json
import re
import csv
from pathlib import Path


def extract_ptid(path: str) -> str:
    """Extract PTID (e.g., 002_S_0619) from DCM path."""
    match = re.search(r'(\d{3}_S_\d{4,5})', path)
    return match.group(1) if match else None


def extract_scan_info(path: str) -> dict:
    """Extract scan info from DCM path."""
    parts = path.split('/')
    info = {
        'dcm_path': path,
        'ptid': None,
        'scan_type': None,
        'scan_date': None,
        'image_id': None
    }

    # Find PTID and subsequent info
    for i, part in enumerate(parts):
        if re.match(r'\d{3}_S_\d{4,5}', part):
            info['ptid'] = part
            if i + 1 < len(parts):
                info['scan_type'] = parts[i + 1]
            if i + 2 < len(parts):
                info['scan_date'] = parts[i + 2].split('_')[0]  # Get date part
            if i + 3 < len(parts):
                info['image_id'] = parts[i + 3]
            break

    return info


def load_jsonl_labels(jsonl_dir: str) -> dict:
    """Load labels from train/val/test jsonl files."""
    labels = {}  # ptid -> {split, diagnosis, text, ...}

    for split in ['train', 'val', 'test']:
        jsonl_path = Path(jsonl_dir) / f'{split}.jsonl'
        if not jsonl_path.exists():
            print(f"  Warning: {jsonl_path} not found")
            continue

        with open(jsonl_path, 'r') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    ptid = data.get('patient_id', '')

                    # Extract PTID if it's in a longer string
                    match = re.search(r'(\d{3}_S_\d{4,5})', ptid)
                    if match:
                        ptid = match.group(1)

                    if ptid:
                        # Get diagnosis - handle if it's a dict or string
                        diagnosis = data.get('diagnosis', data.get('label', ''))
                        if isinstance(diagnosis, dict):
                            diagnosis = diagnosis.get('label', diagnosis.get('name', str(diagnosis)))

                        labels[ptid] = {
                            'split': split,
                            'diagnosis': diagnosis,
                            'text': data.get('text', data.get('clinical_text', '')),
                            'age': data.get('age', ''),
                            'gender': data.get('gender', ''),
                            'mmse': data.get('mmse', '')
                        }

    return labels


def match_dcm_with_labels(dcm_paths_file: str, jsonl_dir: str, output_file: str):
    """Match DCM paths with JSONL labels."""

    print(f"Loading DCM paths from {dcm_paths_file}...")
    with open(dcm_paths_file, 'r') as f:
        dcm_paths = [line.strip() for line in f if line.strip()]
    print(f"  Found {len(dcm_paths)} DCM paths")

    print(f"\nLoading labels from {jsonl_dir}...")
    labels = load_jsonl_labels(jsonl_dir)
    print(f"  Found {len(labels)} labeled patients")

    # Match
    print("\nMatching...")
    matched = []
    unmatched_paths = []

    for path in dcm_paths:
        info = extract_scan_info(path)
        ptid = info['ptid']

        if ptid and ptid in labels:
            label_info = labels[ptid]
            matched.append({
                'dcm_path': path,
                'ptid': ptid,
                'scan_type': info['scan_type'],
                'scan_date': info['scan_date'],
                'image_id': info['image_id'],
                'split': label_info['split'],
                'diagnosis': label_info['diagnosis'],
                'age': label_info['age'],
                'gender': label_info['gender'],
                'mmse': label_info['mmse']
            })
        else:
            unmatched_paths.append(path)

    # Stats
    print(f"\n{'='*60}")
    print("MATCHING RESULTS")
    print(f"{'='*60}")
    print(f"Total DCM paths:    {len(dcm_paths)}")
    print(f"Matched:            {len(matched)}")
    print(f"Unmatched:          {len(unmatched_paths)}")

    # Split breakdown
    split_counts = {}
    diagnosis_counts = {}
    for m in matched:
        split_counts[m['split']] = split_counts.get(m['split'], 0) + 1
        diagnosis_counts[m['diagnosis']] = diagnosis_counts.get(m['diagnosis'], 0) + 1

    print(f"\nBy split:")
    for split, count in sorted(split_counts.items()):
        print(f"  {split}: {count}")

    print(f"\nBy diagnosis:")
    for diag, count in sorted(diagnosis_counts.items()):
        print(f"  {diag}: {count}")

    # Save matched dataset
    if output_file and matched:
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=matched[0].keys())
            writer.writeheader()
            writer.writerows(matched)
        print(f"\nSaved to: {output_file}")

    # Show unmatched PTIDs
    if unmatched_paths:
        unmatched_ptids = set()
        for path in unmatched_paths:
            ptid = extract_ptid(path)
            if ptid:
                unmatched_ptids.add(ptid)
        print(f"\nUnmatched PTIDs ({len(unmatched_ptids)}):")
        for ptid in sorted(unmatched_ptids)[:10]:
            print(f"  {ptid}")
        if len(unmatched_ptids) > 10:
            print(f"  ... and {len(unmatched_ptids) - 10} more")

    return matched


def main():
    parser = argparse.ArgumentParser(description='Match DCM paths with JSONL labels')
    parser.add_argument('--dcm_paths', default='scripts/dcm_path.txt', help='DCM paths file')
    parser.add_argument('--jsonl_dir', default='data/diagnostic_text', help='Directory with jsonl files')
    parser.add_argument('--output', '-o', default='data/matched_dataset.csv', help='Output CSV file')

    args = parser.parse_args()

    match_dcm_with_labels(args.dcm_paths, args.jsonl_dir, args.output)


if __name__ == '__main__':
    main()
