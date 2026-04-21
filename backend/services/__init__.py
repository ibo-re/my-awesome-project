"""
Service layer for the MedicalAI application.

This module imports and organizes the core services used throughout the application.
Each service handles a specific area of functionality.

NOTE: Imports are NOT done at module level to avoid circular dependencies.
Import services directly from their modules instead:
    from services.orchestrator import OrchestrationService
    from services.storage import StorageService
    from services.notification import NotificationService
    from services.multimodal_inference import get_inference_service
"""

import logging

logger = logging.getLogger(__name__)

__all__ = [
    "OrchestrationService",
    "StorageService",
    "NotificationService",
    "get_inference_service"
]
