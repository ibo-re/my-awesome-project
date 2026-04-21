"""
API module for the MedicalAI application.

This module contains all the API routes and endpoints for the application,
organized by functional areas:
- Upload: For uploading medical imaging data
- Processing: For processing and analyzing uploaded data
- Reports: For generating and retrieving reports
- Users: For user management
"""

from fastapi import APIRouter

# Import the individual routers from the functional area modules
from .endpoints.upload import router as upload_router
from .endpoints.processing import router as processing_router
from .endpoints.reports import router as reports_router
from .endpoints.users import router as users_router
from .endpoints.patients import router as patients_router
from .endpoints.roles import router as roles_router
from .endpoints.brain_assistant_ws import router as brain_assistant_ws_router
from .endpoints.multimodal import router as multimodal_router
from .endpoints.models import router as models_router

# Combine all routers into a single APIRouter instance
api_router = APIRouter()

# Include the routers for each area
api_router.include_router(upload_router, prefix="/upload", tags=["Upload"])
api_router.include_router(processing_router, prefix="/processing", tags=["Processing"])
api_router.include_router(reports_router, prefix="/reports", tags=["Reports"])
api_router.include_router(users_router, prefix="/users", tags=["Users"])
api_router.include_router(patients_router, prefix="/patients", tags=["Patients"])
api_router.include_router(roles_router, prefix="/roles", tags=["Roles & Permissions"])
api_router.include_router(multimodal_router, prefix="/multimodal", tags=["Multimodal Inference"])
api_router.include_router(models_router, prefix="/models", tags=["Model Management"])

# Include WebSocket routes
api_router.include_router(brain_assistant_ws_router, tags=["WebSocket"])
