#!/usr/bin/env python3
"""
Extract all folder paths containing DCM files from EBRAINS bucket.

Usage:
    python scripts/extract_dcm_paths.py --output dcm_paths.txt
"""

import argparse
from pathlib import Path
print("Script starting...", flush=True)

from ebrains_drive import BucketApiClient
print("Imports done.", flush=True)


def extract_dcm_paths(
    token: str,
    bucket_name: str = "diagnosis-asistance-3d-llm-simulator",
    source_folder: str = "ADNI-images",
    output_file: str = None
):
    """
    Extract all folder paths containing DCM files.
    Uses generator to avoid loading all files at once.
    """
    print(f"Connecting to bucket: {bucket_name}", flush=True)
    client = BucketApiClient(token=token)
    bucket = client.buckets.get_bucket(bucket_name)

    dcm_folders = set()
    file_count = 0
    last_save = 0

    print(f"Scanning {source_folder}/ for DCM files...", flush=True)
    print("(This uses streaming - progress will be shown incrementally)", flush=True)

    try:
        # Use generator directly - don't convert to list
        for file_obj in bucket.ls(source_folder):
            file_count += 1
            filename = file_obj.name

            # Check if it's a DCM file
            if filename.lower().endswith('.dcm'):
                # Get parent folder (the folder containing DCM files)
                dcm_folder = str(Path(filename).parent)
                dcm_folders.add(dcm_folder)

            # Progress every 500 files
            if file_count % 500 == 0:
                print(f"  Processed {file_count} files, found {len(dcm_folders)} DCM folders...", flush=True)

            # Save progress every 1000 files
            if output_file and len(dcm_folders) > last_save + 10:
                with open(output_file, 'w') as f:
                    f.write('\n'.join(sorted(dcm_folders)))
                last_save = len(dcm_folders)

    except KeyboardInterrupt:
        print("\n\nInterrupted! Saving progress...", flush=True)
    except Exception as e:
        print(f"\n\nError: {e}", flush=True)
        print("Saving progress...", flush=True)

    # Final save
    print(f"\n{'='*60}")
    print(f"Processed {file_count} files")
    print(f"Found {len(dcm_folders)} DCM folders")

    if output_file and len(dcm_folders) > 0:
        with open(output_file, 'w') as f:
            f.write('\n'.join(sorted(dcm_folders)))
        print(f"Saved to: {output_file}")
    elif len(dcm_folders) > 0:
        print("\nDCM folders:")
        for folder in sorted(dcm_folders)[:20]:
            print(f"  {folder}")
        if len(dcm_folders) > 20:
            print(f"  ... and {len(dcm_folders) - 20} more")

    return sorted(dcm_folders)


def main():
    parser = argparse.ArgumentParser(description='Extract DCM folder paths from EBRAINS bucket')
    parser.add_argument('--output', '-o', help='Output file path')
    parser.add_argument('--bucket', default='diagnosis-asistance-3d-llm-simulator', help='Bucket name')
    parser.add_argument('--source', default='ADNI-images', help='Source folder in bucket')

    args = parser.parse_args()

    TOKEN = "eyJhbGciOiJSUzI1NiIsInR5cCIgOiAiSldUIiwia2lkIiA6ICJLYU01NTRCM2RmMHBIamZYWi1aRl94bUUwMThPS1R0RkNjMjR3aVVqQmFvIn0.eyJleHAiOjE3NjU5NTY4NjUsImlhdCI6MTc2NTkxMzY2NSwiYXV0aF90aW1lIjoxNzY1NzI1ODQyLCJqdGkiOiJiMzk0YTc4Mi00NGU0LTRmNDItODZkZC1hMTViZDI5Y2U4MjEiLCJpc3MiOiJodHRwczovL2lhbS5lYnJhaW5zLmV1L2F1dGgvcmVhbG1zL2hicCIsImF1ZCI6WyJqdXB5dGVyaHViIiwianVweXRlcmh1Yi1qc2MiLCJ0ZWFtIiwiZ3JvdXAiXSwic3ViIjoiNmRmMDczNDktMjBlNS00YWM1LWJkZWUtYTI1Mjc5YzIyNjk3IiwidHlwIjoiQmVhcmVyIiwiYXpwIjoiZGF0YS1wcm94eS1mcm9udCIsInNpZCI6IjZjNmU1MzRkLWEyZTMtNGIxNS1hMDcwLWUwZmE0Zjk4ZDczYiIsImFsbG93ZWQtb3JpZ2lucyI6WyJodHRwczovL2RhdGEtcHJveHkuZWJyYWlucy5ldSIsImh0dHBzOi8vZGF0YS1wcm94eS1wcm9kLmVicmFpbnMuZXUiLCJodHRwczovL2RhdGEtcHJveHktcHBkLmVicmFpbnMuZXUiXSwic2NvcGUiOiJwcm9maWxlIHJvbGVzIGVtYWlsIG9wZW5pZCBncm91cCB0ZWFtIiwiZW1haWxfdmVyaWZpZWQiOnRydWUsIm5hbWUiOiJCYXJhYSBSYXllZCIsIm1pdHJlaWQtc3ViIjoiMzgxMjAyNDcxNDY4NjA5MyIsInByZWZlcnJlZF91c2VybmFtZSI6ImJyaXVjIiwiZ2l2ZW5fbmFtZSI6IkJhcmFhIiwiZmFtaWx5X25hbWUiOiJSYXllZCIsImVtYWlsIjoiYmFyYWFyYXllZEBvZ3IuaXVjLmVkdS50ciJ9.mnplJK17uOE6UjkUJT3R_lKeZmENY6OEXOVjPSuYBKCCrqNfUxHXIpWm7wFZNxJ5NaqPp4RikAxEiJ5WQ7xnM2_4eXQQ2ckMnMTTl9Q6JarrCtMoDe1UuwBxVvwL0yMKwrWdicj8YejkYHUxurF8vbcDXZGMotFLM6UYzR-1k3AO9xe0czLgBJjLiESDhUyuOjdmZqcVxUsgL9Z8W4J5xH90ZtCYtgNU-xoOOwQkP__Cj5N-2GCIRsmxFavxW9VMFYF4_4p5f4nToxv3_ByEirzoKO_tJoZP-Z8c4bXQlSWlMSWEdYfjp-X5uQr59TKT0tyO8bssFOWLaH_f8nS33A"

    extract_dcm_paths(
        token=TOKEN,
        bucket_name=args.bucket,
        source_folder=args.source,
        output_file=args.output
    )


if __name__ == '__main__':
    main()
