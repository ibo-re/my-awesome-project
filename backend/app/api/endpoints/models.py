"""
Model Management Endpoints

Provides API endpoints for:
- Checking model status
- Loading/unloading models
- Model health checks
"""

import logging
from fastapi import APIRouter, HTTPException, Depends, status
from typing import Dict, Optional
from pydantic import BaseModel

from app.api.dependencies import get_current_user
from database.models.user import User

logger = logging.getLogger(__name__)

router = APIRouter()


class ModelStatus(BaseModel):
    """Response model for model status"""
    loaded: bool
    config: Dict


class AllModelsStatus(BaseModel):
    """Response model for all models status"""
    alzheimers: ModelStatus
    epilepsy: ModelStatus
    device: str
    cuda_available: bool


@router.get("/status", response_model=AllModelsStatus, summary="Get Model Status")
async def get_model_status(
    current_user: User = Depends(get_current_user)
):
    """
    Get the current status of all diagnostic models.

    Returns information about:
    - Which models are loaded
    - Model configurations
    - Device information (CPU/GPU)
    - CUDA availability
    """
    try:
        from services.unified_diagnostic_service import get_unified_service

        unified_service = get_unified_service()
        status = unified_service.get_model_status()

        return status

    except Exception as e:
        logger.error(f"Error getting model status: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get model status: {str(e)}"
        )


@router.post("/load/{model_type}", summary="Load a Specific Model")
async def load_model(
    model_type: str,
    checkpoint_path: Optional[str] = None,
    current_user: User = Depends(get_current_user)
):
    """
    Load a specific diagnostic model.

    Args:
        model_type: Type of model to load ('alzheimers' or 'epilepsy')
        checkpoint_path: Optional custom checkpoint path
    """
    try:
        from services.unified_diagnostic_service import get_unified_service
        from pathlib import Path

        unified_service = get_unified_service()

        # Default checkpoint paths
        default_checkpoints = {
            'alzheimers': "/home/ubuntu/neuron-analysis/models/checkpoints/multimodal/best_model.pt",
            'epilepsy': "/home/ubuntu/neuron-analysis/models/checkpoints/tuh_eeg/best_model.pt"
        }

        # Use provided checkpoint or default
        checkpoint = checkpoint_path or default_checkpoints.get(model_type)

        if not checkpoint:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown model type: {model_type}"
            )

        checkpoint_file = Path(checkpoint)
        if not checkpoint_file.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Checkpoint not found: {checkpoint}"
            )

        # Load the model
        if model_type == 'alzheimers':
            success = unified_service.load_alzheimers_model(
                checkpoint_path=str(checkpoint_file),
                device='auto'
            )
        elif model_type == 'epilepsy':
            success = unified_service.load_epilepsy_model(
                checkpoint_path=str(checkpoint_file),
                device='auto'
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown model type: {model_type}. Use 'alzheimers' or 'epilepsy'"
            )

        if success:
            return {
                "status": "success",
                "message": f"Model '{model_type}' loaded successfully",
                "checkpoint": str(checkpoint_file)
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to load model '{model_type}'"
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error loading model {model_type}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load model: {str(e)}"
        )


@router.post("/unload/{model_type}", summary="Unload a Specific Model")
async def unload_model(
    model_type: str,
    current_user: User = Depends(get_current_user)
):
    """
    Unload a specific diagnostic model from memory.

    Args:
        model_type: Type of model to unload ('alzheimers' or 'epilepsy')
    """
    try:
        from services.unified_diagnostic_service import get_unified_service

        unified_service = get_unified_service()

        if model_type not in ['alzheimers', 'epilepsy']:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown model type: {model_type}. Use 'alzheimers' or 'epilepsy'"
            )

        unified_service.unload_model(model_type)

        return {
            "status": "success",
            "message": f"Model '{model_type}' unloaded successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error unloading model {model_type}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to unload model: {str(e)}"
        )


@router.post("/unload-all", summary="Unload All Models")
async def unload_all_models(
    current_user: User = Depends(get_current_user)
):
    """
    Unload all diagnostic models from memory to free resources.
    """
    try:
        from services.unified_diagnostic_service import get_unified_service

        unified_service = get_unified_service()
        unified_service.unload_all_models()

        return {
            "status": "success",
            "message": "All models unloaded successfully"
        }

    except Exception as e:
        logger.error(f"Error unloading all models: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to unload models: {str(e)}"
        )


@router.get("/health", summary="Model Health Check")
async def model_health_check():
    """
    Health check endpoint for diagnostic models.
    Does not require authentication.
    """
    try:
        from services.unified_diagnostic_service import get_unified_service

        unified_service = get_unified_service()
        status_info = unified_service.get_model_status()

        # Determine overall health
        any_loaded = status_info['alzheimers']['loaded'] or status_info['epilepsy']['loaded']

        return {
            "status": "healthy" if any_loaded else "no_models_loaded",
            "alzheimers_loaded": status_info['alzheimers']['loaded'],
            "epilepsy_loaded": status_info['epilepsy']['loaded'],
            "device": status_info['device'],
            "cuda_available": status_info['cuda_available']
        }

    except Exception as e:
        logger.error(f"Model health check failed: {str(e)}")
        return {
            "status": "error",
            "error": str(e)
        }
