"""
MedicalAI Backend Application

This package contains the backend API for processing medical imaging data,
generating reports, and managing users.

The backend is built using FastAPI for high performance, with a focus on
medical image analysis and user management, and it integrates machine learning
models for processing and reporting.

Submodules:
    - config: Configuration settings for the application
    - core: Core utilities, such as security, logging, and environment setup
    - api: FastAPI routers for API endpoints
    - schemas: Pydantic models for data validation
    - services: Business logic for processing data and interacting with models
    - worker: Celery worker configuration for background tasks

This backend is part of the **MedicalAI** project, aimed at assisting
medical professionals by providing fast, accurate medical imaging analysis
and report generation.
"""

# Version of the MedicalAI backend
__version__ = "0.1.0"

# Include submodules that provide core functionalities
from .config import settings  # App configuration, including environment variables
from .logging import setup_logging  # Logging configuration
from .security import get_password_hash, verify_password  # Security utilities
from .api import api_router  # FastAPI router for API endpoints

# Automatically execute logging setup when the app is imported
setup_logging()

# Optional: You can add additional imports for any key services or classes that should be accessible at the package level.
__all__ = [
    "Settings",
    "setup_logging",
    "get_password_hash",
    "verify_password",
    "api_router",
    "__version__"
]
