"""
Multimodal Inference API Endpoints

API endpoints for multimodal Alzheimer's disease classification.
Combines clinical text and MRI imaging for diagnosis prediction.
"""

import logging
from typing import Dict, List, Optional
from pathlib import Path

from fastapi import APIRouter, HTTPException, status, Depends, UploadFile, File, Form
from pydantic import BaseModel, Field

from app.api.dependencies import get_current_user
from app.logging import get_request_logger
from services.multimodal_inference import get_inference_service

router = APIRouter()

logger = logging.getLogger(__name__)


# Request/Response Models
class MultimodalPredictionRequest(BaseModel):
    """Request model for multimodal prediction."""
    text: str = Field(..., description="Clinical text (patient info, symptoms, cognitive tests)")
    image_path: str = Field(..., description="Path to DICOM folder containing MRI scans")
    return_embeddings: bool = Field(False, description="Whether to return embeddings")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Patient: 72 year old male. Symptoms: memory loss, confusion. MMSE: 22.",
                "image_path": "/data/mri/123_S_4567",
                "return_embeddings": False
            }
        }


class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction."""
    samples: List[MultimodalPredictionRequest] = Field(..., description="List of samples to predict")

    class Config:
        json_schema_extra = {
            "example": {
                "samples": [
                    {
                        "text": "Patient: 72 year old male. Symptoms: memory loss.",
                        "image_path": "/data/mri/patient1"
                    },
                    {
                        "text": "Patient: 68 year old female. Normal cognition.",
                        "image_path": "/data/mri/patient2"
                    }
                ]
            }
        }


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    prediction: int = Field(..., description="Predicted class (0=CN, 1=MCI, 2=AD)")
    diagnosis: str = Field(..., description="Diagnosis name (CN, MCI, AD)")
    probabilities: Dict[str, float] = Field(..., description="Class probabilities")
    confidence: float = Field(..., description="Confidence score (0-1)")
    label_map: Dict[str, int] = Field(..., description="Label to index mapping")
    embeddings: Optional[Dict[str, List]] = Field(None, description="Text and image embeddings (if requested)")


class ModelInfoResponse(BaseModel):
    """Response model for model information."""
    loaded: bool
    device: Optional[str] = None
    embedding_dim: Optional[int] = None
    fusion_strategy: Optional[str] = None
    image_size: Optional[List[int]] = None
    max_text_length: Optional[int] = None
    label_names: Optional[List[str]] = None
    num_classes: Optional[int] = None


# API Endpoints

@router.post("/predict", response_model=PredictionResponse)
async def predict_multimodal(
    request: MultimodalPredictionRequest,
    current_user: dict = Depends(get_current_user),
    logger: logging.Logger = Depends(get_request_logger)
):
    """
    Predict Alzheimer's diagnosis from clinical text and MRI imaging.

    Requires both clinical text and MRI scans for multimodal prediction.
    Returns predicted diagnosis (CN/MCI/AD) with confidence scores.
    """
    try:
        inference_service = get_inference_service()

        if not inference_service.is_loaded():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded. Please contact administrator."
            )

        logger.info(f"Running multimodal prediction for user {current_user['id']}")

        # Run prediction
        result = inference_service.predict(
            text=request.text,
            image_path=request.image_path,
            return_embeddings=request.return_embeddings
        )

        logger.info(f"Prediction complete: {result['diagnosis']} (confidence: {result['confidence']:.4f})")

        return result

    except FileNotFoundError as e:
        logger.error(f"File not found: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@router.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_multimodal_batch(
    request: BatchPredictionRequest,
    current_user: dict = Depends(get_current_user),
    logger: logging.Logger = Depends(get_request_logger)
):
    """
    Predict Alzheimer's diagnosis for multiple samples.

    Batch prediction endpoint for processing multiple patients at once.
    """
    try:
        inference_service = get_inference_service()

        if not inference_service.is_loaded():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded. Please contact administrator."
            )

        logger.info(f"Running batch prediction for {len(request.samples)} samples")

        # Convert to dict format
        samples = [
            {
                'text': sample.text,
                'image_path': sample.image_path
            }
            for sample in request.samples
        ]

        # Run batch prediction
        results = inference_service.predict_batch(samples)

        logger.info(f"Batch prediction complete: {len(results)} results")

        return results

    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@router.get("/model/info", response_model=ModelInfoResponse)
async def get_model_info(
    current_user: dict = Depends(get_current_user),
    logger: logging.Logger = Depends(get_request_logger)
):
    """
    Get information about the loaded multimodal model.

    Returns model configuration, device, and architecture details.
    """
    try:
        inference_service = get_inference_service()
        info = inference_service.get_model_info()

        logger.info(f"Model info requested by user {current_user['id']}")

        return info

    except Exception as e:
        logger.error(f"Failed to get model info: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get model info: {str(e)}"
        )


@router.post("/model/load")
async def load_model(
    checkpoint_path: str = Form(..., description="Path to model checkpoint"),
    device: str = Form('auto', description="Device to use (auto/cuda/cpu)"),
    current_user: dict = Depends(get_current_user),
    logger: logging.Logger = Depends(get_request_logger)
):
    """
    Load a trained model from checkpoint.

    Admin-only endpoint for loading or reloading the model.
    """
    try:
        # Check if user is admin
        if not current_user.get("is_admin", False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only administrators can load models"
            )

        inference_service = get_inference_service()

        logger.info(f"Loading model from {checkpoint_path} by admin {current_user['id']}")

        # Load model
        inference_service.load_model(
            checkpoint_path=checkpoint_path,
            device=device
        )

        return {
            "status": "success",
            "message": f"Model loaded successfully from {checkpoint_path}",
            "model_info": inference_service.get_model_info()
        }

    except FileNotFoundError as e:
        logger.error(f"Checkpoint not found: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load model: {str(e)}"
        )


@router.post("/model/unload")
async def unload_model(
    current_user: dict = Depends(get_current_user),
    logger: logging.Logger = Depends(get_request_logger)
):
    """
    Unload the current model from memory.

    Admin-only endpoint for freeing up memory.
    """
    try:
        # Check if user is admin
        if not current_user.get("is_admin", False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only administrators can unload models"
            )

        inference_service = get_inference_service()

        if not inference_service.is_loaded():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No model is currently loaded"
            )

        logger.info(f"Unloading model by admin {current_user['id']}")

        inference_service.unload_model()

        return {
            "status": "success",
            "message": "Model unloaded successfully"
        }

    except Exception as e:
        logger.error(f"Failed to unload model: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to unload model: {str(e)}"
        )


@router.get("/health")
async def multimodal_health_check():
    """
    Health check for multimodal inference service.

    Returns model status without authentication.
    """
    try:
        inference_service = get_inference_service()
        is_loaded = inference_service.is_loaded()

        return {
            "status": "healthy" if is_loaded else "model_not_loaded",
            "model_loaded": is_loaded,
            "service": "multimodal_inference"
        }

    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "service": "multimodal_inference",
            "error": str(e)
        }
