#!/usr/bin/env python3
"""
Distroless-compatible entrypoint for the backend application.
Handles database connection checking and server startup.
"""
import os
import sys
import time
import socket

def wait_for_database(host: str, port: int, max_retries: int = 30):
    """Wait for database to be ready."""
    print(f"Waiting for database to be ready at {host}:{port}...")

    for attempt in range(1, max_retries + 1):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2)
            sock.connect((host, port))
            sock.close()
            print("✓ Database connection established!")
            return True
        except (socket.timeout, ConnectionRefusedError, OSError) as e:
            if attempt >= max_retries:
                print(f"✗ ERROR: Could not connect to database after {max_retries} attempts")
                print(f"  Last error: {e}")
                sys.exit(1)
            print(f"  Waiting for database... (attempt {attempt}/{max_retries})")
            time.sleep(1)

    return False

def load_multimodal_model():
    """Load multimodal model if configured."""
    autoload = os.getenv("MULTIMODAL_AUTOLOAD", "false").lower() == "true"
    checkpoint_path = os.getenv("MULTIMODAL_CHECKPOINT")
    device = os.getenv("MULTIMODAL_DEVICE", "cpu")

    if not autoload:
        print("Multimodal model autoload disabled (MULTIMODAL_AUTOLOAD=false)")
        return

    if not checkpoint_path:
        print("WARNING: MULTIMODAL_AUTOLOAD=true but MULTIMODAL_CHECKPOINT not set")
        return

    print(f"Loading multimodal model from {checkpoint_path}...")
    try:
        # Import here to avoid circular dependencies
        from services.multimodal_inference import get_inference_service

        inference_service = get_inference_service()
        inference_service.load_model(
            checkpoint_path=checkpoint_path,
            device=device
        )
        print(f"✓ Multimodal model loaded successfully on {device}")
    except Exception as e:
        print(f"✗ WARNING: Failed to load multimodal model: {e}")
        print("  Server will start but multimodal endpoints may not work")


def main():
    # Debug: Print ALL environment variables
    print("DEBUG: All environment variables:")
    for key in sorted(os.environ.keys()):
        if 'POSTGRES' in key or 'DB' in key:
            print(f"  {key}={os.environ[key]}")

    # Get configuration from environment
    db_host = os.getenv("POSTGRES_SERVER", "localhost")
    db_port = int(os.getenv("POSTGRES_PORT", "5432"))
    environment = os.getenv("ENVIRONMENT", "production")

    # Debug: Print environment variables
    print(f"DEBUG: POSTGRES_SERVER={os.getenv('POSTGRES_SERVER', 'NOT SET')}")
    print(f"DEBUG: POSTGRES_PORT={os.getenv('POSTGRES_PORT', 'NOT SET')}")
    print(f"DEBUG: Using db_host={db_host}, db_port={db_port}")

    # Wait for database
    wait_for_database(db_host, db_port)

    # Load multimodal model if configured
    load_multimodal_model()

    # Start the appropriate server
    # In distroless, run uvicorn/gunicorn as Python modules
    if environment == "development":
        print("Starting development server with auto-reload...")
        # Run uvicorn as a module: python -m uvicorn
        cmd = [
            sys.executable,  # Use current Python interpreter
            "-m", "uvicorn",
            "main:app",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--reload"
        ]
    else:
        print("Starting production server with Gunicorn...")
        # Run gunicorn as a module: python -m gunicorn
        cmd = [
            sys.executable,  # Use current Python interpreter
            "-m", "gunicorn",
            "main:app",
            "-k", "uvicorn.workers.UvicornWorker",
            "-c", "/app/backend/gunicorn_conf.py"
        ]

    print(f"Executing: {' '.join(cmd)}")
    os.execvp(cmd[0], cmd)

if __name__ == "__main__":
    main()

# Cache buster: Updated for distroless compatibility
