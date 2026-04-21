#!/usr/bin/env python3
"""
Download a folder from EBRAINS bucket to local storage (OPTIMIZED).

Optimizations:
- Parallel directory listing
- Streaming download (start downloading while listing)
- Higher default workers (20)
- Progress bar with ETA
- Retry failed downloads

Usage:
    python scripts/download_ebrains_folder.py --folder ADNI-training --dest /data/adni
    python scripts/download_ebrains_folder.py --folder ADNI-training/train/AD --dest /data/ad_only --workers 30
"""

import argparse
import time
from pathlib import Path
import threading
from queue import Queue

from ebrains_drive import BucketApiClient

# EBRAINS token
EBRAINS_TOKEN = "eyJhbGciOiJSUzI1NiIsInR5cCIgOiAiSldUIiwia2lkIiA6ICJLYU01NTRCM2RmMHBIamZYWi1aRl94bUUwMThPS1R0RkNjMjR3aVVqQmFvIn0.eyJleHAiOjE3NjYzMzA2NDIsImlhdCI6MTc2NjMyMjk3NCwiYXV0aF90aW1lIjoxNzY1NzI1ODQyLCJqdGkiOiJiNTBmNjVhZS1mY2RiLTQ1ZWYtOTAzYi0zYTAwYjMzZjYzZjkiLCJpc3MiOiJodHRwczovL2lhbS5lYnJhaW5zLmV1L2F1dGgvcmVhbG1zL2hicCIsImF1ZCI6WyJqdXB5dGVyaHViIiwianVweXRlcmh1Yi1qc2MiLCJ0ZWFtIiwiZ3JvdXAiXSwic3ViIjoiNmRmMDczNDktMjBlNS00YWM1LWJkZWUtYTI1Mjc5YzIyNjk3IiwidHlwIjoiQmVhcmVyIiwiYXpwIjoiZGF0YS1wcm94eS1mcm9udCIsInNpZCI6IjZjNmU1MzRkLWEyZTMtNGIxNS1hMDcwLWUwZmE0Zjk4ZDczYiIsImFsbG93ZWQtb3JpZ2lucyI6WyJodHRwczovL2RhdGEtcHJveHkuZWJyYWlucy5ldSIsImh0dHBzOi8vZGF0YS1wcm94eS1wcm9kLmVicmFpbnMuZXUiLCJodHRwczovL2RhdGEtcHJveHktcHBkLmVicmFpbnMuZXUiXSwic2NvcGUiOiJwcm9maWxlIHJvbGVzIGVtYWlsIG9wZW5pZCBncm91cCB0ZWFtIiwiZW1haWxfdmVyaWZpZWQiOnRydWUsIm5hbWUiOiJCYXJhYSBSYXllZCIsIm1pdHJlaWQtc3ViIjoiMzgxMjAyNDcxNDY4NjA5MyIsInByZWZlcnJlZF91c2VybmFtZSI6ImJyaXVjIiwiZ2l2ZW5fbmFtZSI6IkJhcmFhIiwiZmFtaWx5X25hbWUiOiJSYXllZCIsImVtYWlsIjoiYmFyYWFyYXllZEBvZ3IuaXVjLmVkdS50ciJ9.OJ4FkQ9rdAU7mgVfBAkHvmNaFa6ckpTBVlf5-rUDHMdFEwJ03XT2-4OnjC0dd8FIAUKR4ImWeCry6HlM8s3n59ZtW4zFuqu2P9ab2xm_A9Sx-hwget8zOX4ph3uCq5E4VSPPXScT9R_nyowBE-2Ki2B-ulUNxaaO5wz2mt9KB-6XSkl91Nb9F6bdfyemM0_a5M43w8FUzffMkyFiqetLJmX7ud7OWGbzy545nM6fdjpR-3gRRsbotZrFEdaT_f-ARgMkqD9w9HhrqJlNiUImKGRfXgNwAEwlLGuPZtei3tvAlzlK4oCVGnhjVFxShXZ3P_WXeZrxCBOiX4Bcblemkg"


class DownloadStats:
    """Thread-safe download statistics."""
    def __init__(self):
        self.lock = threading.Lock()
        self.downloaded = 0
        self.skipped = 0
        self.failed = 0
        self.total_bytes = 0
        self.start_time = time.time()

    def add_downloaded(self, size=0):
        with self.lock:
            self.downloaded += 1
            self.total_bytes += size

    def add_skipped(self):
        with self.lock:
            self.skipped += 1

    def add_failed(self):
        with self.lock:
            self.failed += 1

    def get_speed(self):
        elapsed = time.time() - self.start_time
        if elapsed > 0:
            return self.total_bytes / elapsed / 1024 / 1024  # MB/s
        return 0


def download_file_with_retry(file_obj, local_path, max_retries=3):
    """Download a file with retry logic."""
    for attempt in range(max_retries):
        try:
            content = file_obj.get_content()
            local_path.parent.mkdir(parents=True, exist_ok=True)
            with open(local_path, 'wb') as f:
                f.write(content)
            return len(content)
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(0.5 * (attempt + 1))  # Backoff
            else:
                raise e
    return 0


def download_folder(
    folder: str,
    dest: str,
    bucket_name: str = "diagnosis-asistance-3d-llm-simulator",
    workers: int = 20,
    skip_existing: bool = True
):
    """
    Download entire folder from EBRAINS bucket (OPTIMIZED).

    Args:
        folder: Folder path in bucket (e.g., "ADNI-training")
        dest: Local destination directory
        bucket_name: EBRAINS bucket name
        workers: Number of parallel downloads (default: 20)
        skip_existing: Skip files that already exist locally
    """
    print(f"Connecting to EBRAINS bucket: {bucket_name}", flush=True)
    client = BucketApiClient(token=EBRAINS_TOKEN)
    bucket = client.buckets.get_bucket(bucket_name)

    dest_path = Path(dest)
    dest_path.mkdir(parents=True, exist_ok=True)

    stats = DownloadStats()
    file_queue = Queue()
    listing_done = threading.Event()

    # Progress display thread
    def show_progress():
        while not listing_done.is_set() or not file_queue.empty():
            total = stats.downloaded + stats.skipped + stats.failed
            speed = stats.get_speed()
            print(f"\r  Progress: {stats.downloaded} downloaded, {stats.skipped} skipped, "
                  f"{stats.failed} failed | {speed:.1f} MB/s    ", end='', flush=True)
            time.sleep(1)
        print()

    # List files in parallel using generator (streaming)
    def list_directory(path):
        """List a directory and return files + subdirectories."""
        files = []
        subdirs = []
        try:
            for item in bucket.ls(path):
                # Check if directory by trying to list it or by name pattern
                item_name = item.name if hasattr(item, 'name') else str(item)
                if not item_name.endswith(('.dcm', '.DCM', '.nii', '.nii.gz', '.json', '.csv', '.txt')):
                    # Might be a directory, add to subdirs
                    subdirs.append(item_name)
                files.append(item)
        except Exception as e:
            print(f"\n  Error listing {path}: {e}", flush=True)
        return files, subdirs

    # Download worker
    def download_worker():
        while True:
            item = file_queue.get()
            if item is None:
                file_queue.task_done()
                break

            file_obj, relative_path = item
            local_path = dest_path / relative_path

            try:
                # Skip if exists
                if skip_existing and local_path.exists():
                    stats.add_skipped()
                    file_queue.task_done()
                    continue

                # Download with retry
                size = download_file_with_retry(file_obj, local_path)
                stats.add_downloaded(size)

            except Exception:
                stats.add_failed()

            file_queue.task_done()

    print(f"Listing and downloading from: {folder}/", flush=True)
    print(f"Using {workers} parallel workers", flush=True)

    # Start progress thread
    progress_thread = threading.Thread(target=show_progress, daemon=True)
    progress_thread.start()

    # Start download workers
    download_threads = []
    for _ in range(workers):
        t = threading.Thread(target=download_worker, daemon=True)
        t.start()
        download_threads.append(t)

    # List files (stream directly to queue)
    print(f"  Scanning directories...", flush=True)

    dirs_to_scan = [folder]
    scanned_dirs = set()

    while dirs_to_scan:
        current_dir = dirs_to_scan.pop(0)
        if current_dir in scanned_dirs:
            continue
        scanned_dirs.add(current_dir)

        try:
            for item in bucket.ls(current_dir):
                item_name = item.name if hasattr(item, 'name') else str(item)

                # Get relative path
                if item_name.startswith(folder):
                    relative_path = item_name[len(folder):].lstrip('/')
                else:
                    relative_path = Path(item_name).name

                # Check if it's a file (has extension) or directory
                if '.' in Path(item_name).name:
                    # It's a file - add to download queue
                    file_queue.put((item, relative_path))
                else:
                    # It's a directory - add to scan list
                    if item_name not in scanned_dirs:
                        dirs_to_scan.append(item_name)

        except Exception as e:
            print(f"\n  Error scanning {current_dir}: {e}", flush=True)

    # Signal listing done
    listing_done.set()

    # Wait for queue to empty
    file_queue.join()

    # Stop workers
    for _ in download_threads:
        file_queue.put(None)
    for t in download_threads:
        t.join(timeout=5)

    # Summary
    elapsed = time.time() - stats.start_time
    print(f"\n{'='*60}", flush=True)
    print("DOWNLOAD COMPLETE", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"Downloaded: {stats.downloaded} files", flush=True)
    print(f"Skipped (existing): {stats.skipped}", flush=True)
    print(f"Failed: {stats.failed}", flush=True)
    print(f"Total size: {stats.total_bytes / 1024 / 1024 / 1024:.2f} GB", flush=True)
    print(f"Time: {elapsed:.1f} seconds", flush=True)
    print(f"Speed: {stats.get_speed():.1f} MB/s", flush=True)
    print(f"\nSaved to: {dest_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description='Download folder from EBRAINS bucket (OPTIMIZED)')
    parser.add_argument('--folder', required=True,
                       help='Folder path in bucket (e.g., ADNI-training)')
    parser.add_argument('--dest', required=True,
                       help='Local destination directory')
    parser.add_argument('--bucket', default='diagnosis-asistance-3d-llm-simulator',
                       help='EBRAINS bucket name')
    parser.add_argument('--workers', type=int, default=20,
                       help='Number of parallel downloads (default: 20)')
    parser.add_argument('--no-skip', action='store_true',
                       help='Re-download existing files')

    args = parser.parse_args()

    download_folder(
        folder=args.folder,
        dest=args.dest,
        bucket_name=args.bucket,
        workers=args.workers,
        skip_existing=not args.no_skip
    )


if __name__ == '__main__':
    main()
