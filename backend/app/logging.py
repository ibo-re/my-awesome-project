import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
import os
from typing import Optional
from fastapi import Request
from uuid import uuid4
from functools import lru_cache

def setup_logging(log_level=logging.INFO, log_to_file=False, log_dir="logs"):
    """
    Configure logging for the application.
    """
    if log_to_file:
        logs_dir = Path(log_dir)
        logs_dir.mkdir(exist_ok=True)
        log_file = logs_dir / "medicalai.log"
    else:
        log_file = None

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Clear existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    if log_to_file and log_file:
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    # Set log levels for third-party libraries (default to warning)
    logging.getLogger("uvicorn").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy").setLevel(logging.WARNING)

    return root_logger

def get_logger(name: str) -> logging.Logger:
    """Return a logger for a specific module."""
    return logging.getLogger(name)

class RequestIdFilter(logging.Filter):
    """Filter that adds request_id to log records."""
    def __init__(self, request_id: Optional[str] = None):
        super().__init__()
        self.request_id = request_id or str(uuid4())

    def filter(self, record):
        record.request_id = self.request_id
        return True


def get_request_logger(request: Request) -> logging.Logger:
    """Get a logger with request-specific context (request_id)."""
    request_id = str(uuid4())  # Generate a new request ID for each request
    logger = get_logger("request_logger")
    logger.addFilter(RequestIdFilter(request_id))  # Attach request ID filter
    return logger
