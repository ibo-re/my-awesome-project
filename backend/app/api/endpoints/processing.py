import logging
from typing import Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import select

from app.api.dependencies import get_current_user, get_db, get_patient_repository, get_study_repository
from app.config import settings
from app.logging import get_request_logger
from services.orchestrator import OrchestrationService, ProcessingType, ProcessingStatus
from services.storage import StorageService
from services.notification import NotificationService, NotificationType
from app.worker import generate_report
from database.repositories.patient_repository import PatientRepository
from database.repositories.study_repository import StudyRepository
from database.models.mri import MriScan  # Added import
from database.models.eeg import EegRecording  # Added import
from models.model_registry import ModelRegistry

router = APIRouter()

# Initialize services (global instances, as they don't require db session)
storage_service = StorageService()
orchestration_service = OrchestrationService()
notification_service = NotificationService()
model_registry = ModelRegistry()

@router.post("/process/mri/{upload_id}", response_model=Dict)
async def process_mri(
        upload_id: str,
        background_tasks: BackgroundTasks,
        model_name: Optional[str] = None,
        priority: int = 0,
        current_user: dict = Depends(get_current_user),
        db: AsyncSession = Depends(get_db),
        patient_repo: PatientRepository = Depends(get_patient_repository),
        study_repo: StudyRepository = Depends(get_study_repository),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    Process an uploaded MRI file with the specified model.
    """
    try:
        # Validate UUID format for upload_id
        file_uuid = UUID(upload_id)
        
        # Check if file exists in storage
        if not await storage_service.file_exists(upload_id):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, 
                detail="File not found"
            )
        
        # Get study associated with the file
        study = await study_repo.get_study_by_file_id(upload_id)
        if not study:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Study not found for this file"
            )
        
        # Validate patient
        patient = await patient_repo.get_by_id(study.patient_id)
        if not patient:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient with ID {study.patient_id} not found"
            )
        
        # Get the model to use, defaulting to the configured default
        model = model_name or settings.DEFAULT_MRI_MODEL
        
        # Get sequence_type from MriScan
        mri_result = await db.execute(
            select(MriScan).filter(MriScan.scan_uid == upload_id)
        )
        mri_scan = mri_result.scalars().first()
        sequence_type = "unknown"
        if mri_scan and mri_scan.sequences:
            sequence_type = mri_scan.sequences[0].sequence_type.value if mri_scan.sequences[0].sequence_type else "unknown"
        
        # Prepare metadata for processing
        metadata = {
            "model_name": model,
            "priority": priority,
            "study_id": str(study.id),
            "sequence_type": sequence_type,
            "patient_id": study.patient_id,
            "acquisition_date": study.acquisition_date.isoformat() if study.acquisition_date else None
        }
        
        # Use OrchestrationService for processing
        job_info = await orchestration_service.process_upload(
            upload_id=upload_id,
            user_id=current_user["id"],
            processing_type=ProcessingType.MRI,
            metadata=metadata
        )
        
        # Log processing job start
        logger.info(f"MRI processing job queued with job_id {job_info['id']} for upload {upload_id}")

        return {
            "job_id": job_info["id"],
            "upload_id": upload_id,
            "status": job_info["status"],
            "model": model,
            "priority": priority,
            "queued_at": job_info["queued_at"]
        }

    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid upload ID format"
        )
    except SQLAlchemyError as e:
        logger.error(f"Database error processing MRI file {upload_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error occurred"
        )
    except Exception as e:
        logger.error(f"Error processing MRI file {upload_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start processing"
        )

@router.post("/process/eeg/{upload_id}", response_model=Dict)
async def process_eeg(
        upload_id: str,
        background_tasks: BackgroundTasks,
        model_name: Optional[str] = None,
        priority: int = 0,
        current_user: dict = Depends(get_current_user),
        db: AsyncSession = Depends(get_db),
        patient_repo: PatientRepository = Depends(get_patient_repository),
        study_repo: StudyRepository = Depends(get_study_repository),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    Process an uploaded EEG file with the specified model.
    """
    try:
        # Validate UUID format for upload_id
        file_uuid = UUID(upload_id)
        
        # Check if file exists in storage
        if not await storage_service.file_exists(upload_id):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, 
                detail="File not found"
            )
        
        # Get study associated with the file
        study = await study_repo.get_study_by_file_id(upload_id)
        if not study:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Study not found for this file"
            )
        
        # Validate patient
        patient = await patient_repo.get_by_id(study.patient_id)
        if not patient:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient with ID {study.patient_id} not found"
            )
        
        # Get the model to use, defaulting to the configured default
        model = model_name or settings.DEFAULT_EEG_MODEL
        
        # Get eeg_type from EegRecording
        eeg_result = await db.execute(
            select(EegRecording).filter(EegRecording.recording_uid == upload_id)
        )
        eeg_recording = eeg_result.scalars().first()
        eeg_type = eeg_recording.recording_type.value if eeg_recording and eeg_recording.recording_type else "unknown"
        
        # Prepare metadata for processing
        metadata = {
            "model_name": model,
            "priority": priority,
            "study_id": str(study.id),
            "eeg_type": eeg_type,
            "patient_id": study.patient_id,
            "acquisition_date": study.acquisition_date.isoformat() if study.acquisition_date else None,
            "duration_seconds": eeg_recording.duration if eeg_recording else None,
            "channel_count": len(eeg_recording.channels) if eeg_recording and eeg_recording.channels else None,
            "sampling_rate": eeg_recording.sampling_rate if eeg_recording else None
        }
        
        # Use OrchestrationService for processing
        job_info = await orchestration_service.process_upload(
            upload_id=upload_id,
            user_id=current_user["id"],
            processing_type=ProcessingType.EEG,
            metadata=metadata
        )
        
        # Log processing job start
        logger.info(f"EEG processing job queued with job_id {job_info['id']} for upload {upload_id}")

        return {
            "job_id": job_info["id"],
            "upload_id": upload_id,
            "status": job_info["status"],
            "model": model,
            "priority": priority,
            "queued_at": job_info["queued_at"]
        }

    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid upload ID format"
        )
    except SQLAlchemyError as e:
        logger.error(f"Database error processing EEG file {upload_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error occurred"
        )
    except Exception as e:
        logger.error(f"Error processing EEG file {upload_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start processing"
        )

@router.get("/process/status/{job_id}", response_model=Dict)
async def get_processing_status(
        job_id: str,
        current_user: dict = Depends(get_current_user),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    Get the status of a processing job.
    """
    try:
        # Check if job exists in orchestration service
        if job_id not in orchestration_service.active_jobs and job_id not in orchestration_service.results_cache:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Processing job not found"
            )
        
        # Get job info from active jobs or results cache
        job_info = orchestration_service.active_jobs.get(job_id) or orchestration_service.results_cache.get(job_id)
        
        # Check user permission
        if job_info["user_id"] != str(current_user["id"]) and not current_user.get("is_admin", False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to access this job"
            )
        
        logger.info(f"Fetching processing status for job {job_id}")
        
        # Calculate progress based on status
        progress = None
        if job_info["status"] == ProcessingStatus.QUEUED:
            progress = 0
        elif job_info["status"] == ProcessingStatus.RUNNING:
            progress = 50  # Approximate progress
        elif job_info["status"] == ProcessingStatus.COMPLETED:
            progress = 100
        
        return {
            "job_id": job_id,
            "upload_id": job_info["upload_id"],
            "status": job_info["status"],
            "progress": progress,
            "started_at": job_info.get("started_at"),
            "completed_at": job_info.get("completed_at"),
            "processing_type": job_info["processing_type"],
            "result_id": job_info.get("result_id")
        }

    except KeyError as e:
        logger.error(f"Key error in job info for job {job_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Invalid job information structure"
        )
    except Exception as e:
        logger.error(f"Error getting processing status for job {job_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get processing status"
        )

@router.get("/process/jobs", response_model=List[Dict])
async def list_processing_jobs(
        status: Optional[str] = None,
        processing_type: Optional[str] = None,
        current_user: dict = Depends(get_current_user),
        skip: int = 0,
        limit: int = 100,
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    List all processing jobs with optional filtering.
    """
    try:
        # Combine active jobs and results cache
        all_jobs = {**orchestration_service.active_jobs, **orchestration_service.results_cache}
        
        # Filter jobs by user
        user_jobs = {
            job_id: job_info 
            for job_id, job_info in all_jobs.items() 
            if job_info["user_id"] == str(current_user["id"]) or current_user.get("is_admin", False)
        }
        
        # Apply filters
        filtered_jobs = user_jobs
        if status:
            filtered_jobs = {
                job_id: job_info 
                for job_id, job_info in filtered_jobs.items() 
                if job_info["status"] == status
            }
        
        if processing_type:
            filtered_jobs = {
                job_id: job_info 
                for job_id, job_info in filtered_jobs.items() 
                if job_info["processing_type"] == processing_type
            }
        
        # Apply pagination
        paginated_jobs = list(filtered_jobs.items())[skip:skip+limit]
        
        logger.info(f"Listing processing jobs for user {current_user['id']}")
        
        # Format response
        result = []
        for job_id, job_info in paginated_jobs:
            result.append({
                "job_id": job_id,
                "upload_id": job_info["upload_id"],
                "processing_type": job_info["processing_type"],
                "status": job_info["status"],
                "queued_at": job_info["queued_at"],
                "started_at": job_info.get("started_at"),
                "completed_at": job_info.get("completed_at"),
                "result_id": job_info.get("result_id")
            })
        
        return result
        
    except Exception as e:
        logger.error(f"Error listing processing jobs: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list processing jobs"
        )

@router.delete("/process/cancel/{job_id}", response_model=Dict)
async def cancel_processing_job(
        job_id: str,
        current_user: dict = Depends(get_current_user),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    Cancel a processing job that is queued or running.
    """
    try:
        # Check if job exists in orchestration service
        if job_id not in orchestration_service.active_jobs:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Processing job not found or already completed"
            )
        
        job_info = orchestration_service.active_jobs[job_id]
        
        # Check user permission
        if job_info["user_id"] != str(current_user["id"]) and not current_user.get("is_admin", False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to cancel this job"
            )
        
        # Check if job can be cancelled (must be queued or running)
        if job_info["status"] not in [ProcessingStatus.QUEUED, ProcessingStatus.RUNNING]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Cannot cancel job with status: {job_info['status']}"
            )
        
        # Remove job from queue or stop processing
        if job_id in orchestration_service.processing_tasks:
            orchestration_service.processing_tasks.discard(job_id)
        
        # Mark job as failed
        job_info["status"] = ProcessingStatus.FAILED
        job_info["error"] = "Cancelled by user"
        
        # Move to results cache
        orchestration_service.results_cache[job_id] = job_info
        orchestration_service.active_jobs.pop(job_id, None)
        
        # Notify user
        await notification_service.send_notification(
            user_id=current_user["id"],
            notification_type=NotificationType.PROCESSING_FAILED,
            data={
                "job_id": job_id,
                "error": "Cancelled by user"
            }
        )
        
        logger.info(f"Cancelled processing job {job_id}")
        
        return {
            "job_id": job_id,
            "status": "cancelled",
            "message": "Processing job cancelled successfully"
        }
        
    except Exception as e:
        logger.error(f"Error cancelling processing job {job_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to cancel processing job"
        )

@router.get("/process/models", response_model=Dict)
async def list_available_models(
        processing_type: Optional[str] = None,
        current_user: dict = Depends(get_current_user),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    List all available processing models with optional filtering by processing type.
    """
    try:
        # Get available models from registry
        available_models = model_registry.list_available()
        
        # Filter by processing type if provided
        if processing_type:
            filtered_models = {}
            for name, config in available_models.items():
                if "type" in config and config["type"] == processing_type:
                    filtered_models[name] = config
            available_models = filtered_models
        
        logger.info("Listing available processing models")
        
        return {"models": available_models}
        
    except Exception as e:
        logger.error(f"Error listing models: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list models"
        )

@router.post("/process/report", response_model=Dict)
async def generate_processing_report(
        result_ids: List[str],
        report_type: str = "summary",
        current_user: dict = Depends(get_current_user),
        db: AsyncSession = Depends(get_db),
        patient_repo: PatientRepository = Depends(get_patient_repository),
        study_repo: StudyRepository = Depends(get_study_repository),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    Generate a comprehensive report from multiple analysis results.
    """
    try:
        # Validate that result IDs exist and are associated with valid jobs
        for result_id in result_ids:
            exists = False
            job_info = None
            for j_info in orchestration_service.results_cache.values():
                if j_info.get("result_id") == result_id:
                    exists = True
                    job_info = j_info
                    break
            
            if not exists:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Result with ID {result_id} not found"
                )
            
            # Validate job has associated file and patient
            file_info = await study_repo.get_file_info(job_info["upload_id"])
            if not file_info:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"File with ID {job_info['upload_id']} not found for result {result_id}"
                )
            
            patient = await patient_repo.get_by_id(file_info["patient_id"])
            if not patient:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Patient with ID {file_info['patient_id']} not found for result {result_id}"
                )
        
        # Queue report generation task
        task = generate_report.delay(
            user_id=str(current_user["id"]),
            result_ids=result_ids,
            report_type=report_type
        )
        
        logger.info(f"Report generation queued for {len(result_ids)} results with task_id {task.id}")
        
        return {
            "task_id": task.id,
            "status": "queued",
            "message": f"Report generation for {len(result_ids)} results has been queued",
            "result_count": len(result_ids),
            "report_type": report_type
        }
        
    except HTTPException:
        raise
    except SQLAlchemyError as e:
        logger.error(f"Database error generating report: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error occurred"
        )
    except Exception as e:
        logger.error(f"Error generating report: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate report"
        )