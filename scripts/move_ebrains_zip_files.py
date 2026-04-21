#!/usr/bin/env python3
"""
Extract ZIP files and upload contents to ADNI-images folder on EBRAINS bucket

This script extracts .zip files from the bucket root and uploads contents to /ADNI-images/ folder.

Usage:
    python scripts/move_ebrains_zip_files.py --dry_run  # List files only
    python scripts/move_ebrains_zip_files.py            # Extract and upload
"""

import argparse
import zipfile
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
print("Script starting...", flush=True)

from ebrains_drive import BucketApiClient
print("Imports done.", flush=True)


def extract_and_upload_zip(token: str, bucket_name: str = "diagnosis-asistance-3d-llm-simulator"):
    """
    Extract zip files and upload contents to ADNI-images folder.

    Args:
        token: EBRAINS authentication token
        bucket_name: Name of the bucket
    """
    # Initialize client
    print(f"Connecting to bucket: {bucket_name}", flush=True)
    client = BucketApiClient(token=token)
    bucket = client.buckets.get_bucket(bucket_name)

    # Destination folder
    dest_folder = "ADNI-images"

    # List all files in root
    print("Listing files in root... (this may take a while)", flush=True)
    root_files = list(bucket.ls(""))
    print("Done listing files.", flush=True)

    # Filter zip files - only Clinical_T1w_Imaging_Cohort_MRI_5_* files
    zip_files = [f for f in root_files if f.name.startswith('Clinical_T1w_Imaging_Cohort_MRI_5_') and f.name.endswith('.zip')]

    print(f"Found {len(zip_files)} zip files to process")

    if not zip_files:
        print("No zip files found in root!")
        return

    # Process each zip file
    total_uploaded = 0
    total_failed = 0
    zips_processed = 0

    for zip_file_obj in zip_files:
        zip_name = zip_file_obj.name
        zip_folder_name = zip_name.replace('.zip', '')
        dest_check_path = f"{dest_folder}/{zip_folder_name}"

        print(f"\n{'='*60}")
        print(f"Processing ZIP: {zip_name}")
        print(f"{'='*60}")

        # Check if already extracted (folder exists in destination)
        skip_zip = False
        try:
            for _ in bucket.ls(dest_check_path):
                print(f"  Skipping (already extracted): {dest_check_path}/")
                zips_processed += 1
                skip_zip = True
                break
        except Exception:
            pass  # Folder doesn't exist, proceed

        if skip_zip:
            continue

        try:
            # Download zip content (with progress bar)
            print(f"  Downloading zip content...", flush=True)
            zip_content = zip_file_obj.get_content(progress=True)
            zip_bytes = BytesIO(zip_content)

            # Extract and upload in parallel
            print(f"  Extracting and uploading (parallel)...", flush=True)
            with zipfile.ZipFile(zip_bytes, 'r') as zip_ref:
                file_list = [f for f in zip_ref.namelist() if not f.endswith("/")]
                print(f"  Found {len(file_list)} files to upload")

                # Prepare all files in memory first
                files_to_upload = []
                for file in file_list:
                    with zip_ref.open(file) as file_data:
                        file_bytes = BytesIO(file_data.read())
                        dest_file_path = f"{dest_folder}/{zip_folder_name}/{file}"
                        files_to_upload.append((file_bytes, dest_file_path, file))

            # Upload in parallel
            upload_lock = threading.Lock()
            uploaded_count = [0]
            failed_count = [0]

            def upload_file(args):
                file_bytes, dest_path, filename = args
                try:
                    bucket.upload(file_bytes, dest_path)
                    with upload_lock:
                        uploaded_count[0] += 1
                        if uploaded_count[0] % 100 == 0:
                            print(f"    Uploaded {uploaded_count[0]}/{len(files_to_upload)} files...", flush=True)
                    return True
                except Exception as e:
                    with upload_lock:
                        failed_count[0] += 1
                    return False

            # Use 10 parallel threads
            with ThreadPoolExecutor(max_workers=10) as executor:
                list(executor.map(upload_file, files_to_upload))

            total_uploaded += uploaded_count[0]
            total_failed += failed_count[0]
            print(f"  ✓ Completed: {zip_name} ({uploaded_count[0]} uploaded, {failed_count[0]} failed)")
            zips_processed += 1

        except Exception as e:
            print(f"  ✗ Failed to process zip: {e}")
            total_failed += 1

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"ZIP files processed: {zips_processed}/{len(zip_files)}")
    print(f"Files uploaded:      {total_uploaded}")
    print(f"Files failed:        {total_failed}")


def main():
    parser = argparse.ArgumentParser(
        description='Extract zip files and upload contents to ADNI-images folder'
    )
    parser.add_argument('--bucket', default='diagnosis-asistance-3d-llm-simulator',
                       help='Bucket name')
    parser.add_argument('--dry_run', action='store_true',
                       help='List zip files without extracting')

    args = parser.parse_args()

    # Hardcoded token
    TOKEN = "eyJhbGciOiJSUzI1NiIsInR5cCIgOiAiSldUIiwia2lkIiA6ICJLYU01NTRCM2RmMHBIamZYWi1aRl94bUUwMThPS1R0RkNjMjR3aVVqQmFvIn0.eyJleHAiOjE3NjU4NTgyODIsImlhdCI6MTc2NTgxNTA4MiwiYXV0aF90aW1lIjoxNzY1NzI1ODQyLCJqdGkiOiI2NmE0OTJmOC05YjI4LTRlM2EtODdkZi02MjVmZDhmM2M5NjEiLCJpc3MiOiJodHRwczovL2lhbS5lYnJhaW5zLmV1L2F1dGgvcmVhbG1zL2hicCIsImF1ZCI6WyJqdXB5dGVyaHViIiwianVweXRlcmh1Yi1qc2MiLCJ0ZWFtIiwiZ3JvdXAiXSwic3ViIjoiNmRmMDczNDktMjBlNS00YWM1LWJkZWUtYTI1Mjc5YzIyNjk3IiwidHlwIjoiQmVhcmVyIiwiYXpwIjoiZGF0YS1wcm94eS1mcm9udCIsInNpZCI6IjZjNmU1MzRkLWEyZTMtNGIxNS1hMDcwLWUwZmE0Zjk4ZDczYiIsImFsbG93ZWQtb3JpZ2lucyI6WyJodHRwczovL2RhdGEtcHJveHkuZWJyYWlucy5ldSIsImh0dHBzOi8vZGF0YS1wcm94eS1wcm9kLmVicmFpbnMuZXUiLCJodHRwczovL2RhdGEtcHJveHktcHBkLmVicmFpbnMuZXUiXSwic2NvcGUiOiJwcm9maWxlIHJvbGVzIGVtYWlsIG9wZW5pZCBncm91cCB0ZWFtIiwiZW1haWxfdmVyaWZpZWQiOnRydWUsIm5hbWUiOiJCYXJhYSBSYXllZCIsIm1pdHJlaWQtc3ViIjoiMzgxMjAyNDcxNDY4NjA5MyIsInByZWZlcnJlZF91c2VybmFtZSI6ImJyaXVjIiwiZ2l2ZW5fbmFtZSI6IkJhcmFhIiwiZmFtaWx5X25hbWUiOiJSYXllZCIsImVtYWlsIjoiYmFyYWFyYXllZEBvZ3IuaXVjLmVkdS50ciJ9.ava5oTws_fHWiYB8Iyqy2LLJRpVEGhWTkgy7DOo0Oa1H2dHX2iD7WxyNKYnYgIvTfVS-X-BAQMobwFB2RVDa8hkxMlg42C4blbQcKZDn7ndHXKCNtY1Y4xX4RmnYimdYnpPmi8yLjkqt7SgI-eLGxU9YdS2n_H9DH1L0kRPzIXCrERORjI9ZZB_QJpV9jasGtRive-3G4nBLRfsXjQRnntSQeo7dctt5H6AHsqq2TKzR9TqyenzCD9aucj2pusPyEVvp__uhwipKcEy8Tz4diud0YMoeDpa6yNlCFVfPwJhSm39IypOnc66nf21C-gMg0l0G3agZ_bVGCLPGThZb1A"

    if args.dry_run:
        # Just list zip files
        print(f"Connecting to bucket: {args.bucket}", flush=True)
        client = BucketApiClient(token=TOKEN)
        print("Client created, getting bucket...", flush=True)
        bucket = client.buckets.get_bucket(args.bucket)
        print("Bucket obtained, listing files in root... (this may take a while)", flush=True)
        root_files = list(bucket.ls(""))
        print(f"Got {len(root_files)} files in root", flush=True)
        zip_files = [f for f in root_files if f.name.startswith('Clinical_T1w_Imaging_Cohort_MRI_5_') and f.name.endswith('.zip')]

        print(f"\nFound {len(zip_files)} zip files to process:")
        for f in zip_files:
            print(f"  - {f.name}")
        print(f"\nWould extract contents to: ADNI-images/")
    else:
        extract_and_upload_zip(TOKEN, args.bucket)


if __name__ == '__main__':
    main()
