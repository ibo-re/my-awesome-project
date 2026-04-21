import logging
import asyncio
from typing import Dict, Any, List, Optional, Union
from uuid import UUID, uuid4
from datetime import datetime, timedelta
from enum import Enum
from sqlalchemy.ext.asyncio import AsyncSession

from app.schemas.upload import UploadStatus
from app.schemas.mri import MRISequence
from app.schemas.eeg import EEGType
from services.storage import StorageService
from services.notification import NotificationService, NotificationType
from app.config import settings
# Import the preprocessing pipeline
from preprocessing.pipeline import PreprocessingPipeline
# Import database models and repositories
from database.models.study import Study
from database.models.patient import Patient
from database.repositories.study_repository import StudyRepository
from database.connection import get_db

logger = logging.getLogger(__name__)


class ProcessingType(str, Enum):
    """Types of processing"""
    MRI = "mri"
    EEG = "eeg"
    TEXT = "text"
    COMBINED = "combined"


class ProcessingStatus(str, Enum):
    """Status of processing job"""
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class OrchestrationService:
    """Service for orchestrating the processing pipeline"""

    def __init__(
            self,
            db: Optional[AsyncSession] = None,
            storage_service: Optional[StorageService] = None,
            notification_service: Optional[NotificationService] = None
    ):
        """Initialize the orchestration service"""
        self.db = db
        self.storage_service = storage_service or StorageService()
        self.notification_service = notification_service or NotificationService()
        self.processing_queue = asyncio.Queue()
        self.active_jobs = {}  # Keep for runtime reference
        self.max_concurrent_jobs = settings.MAX_CONCURRENT_JOBS
        self.processing_tasks = set()  # Track ongoing processing tasks
        
        # Create study repository
        self.study_repository = StudyRepository(self.db) if self.db else None
        
        # Initialize preprocessing pipeline with config from settings
        self.preprocessing_pipeline = PreprocessingPipeline(
            config=settings.PREPROCESSING_CONFIG,
            cache_dir=settings.PREPROCESSING_CACHE_DIR
        )

        # Start the worker task
        self.worker_task = None

    async def start(self):
        """Start the worker task"""
        if self.worker_task is None or self.worker_task.done():
            self.worker_task = asyncio.create_task(self._process_queue())
            logger.info("Orchestration service worker started")

    async def stop(self):
        """Stop the worker task"""
        if self.worker_task and not self.worker_task.done():
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass
            self.worker_task = None
            logger.info("Orchestration service worker stopped")

    async def process_upload(
            self,
            upload_id: Union[str, UUID],
            user_id: Union[str, UUID],
            patient_id: Union[str, UUID],
            processing_type: ProcessingType,
            metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Queue a file for processing

        Args:
            upload_id: ID of the uploaded file
            user_id: ID of the user who uploaded the file
            patient_id: ID of the associated patient
            processing_type: Type of processing to perform
            metadata: Additional metadata for processing

        Returns:
            Dict with job information
        """
        job_id = str(uuid4())

        # Create job info
        job_info = {
            "id": job_id,
            "upload_id": str(upload_id),
            "user_id": str(user_id),
            "patient_id": str(patient_id),
            "processing_type": processing_type,
            "status": ProcessingStatus.QUEUED,
            "queued_at": datetime.utcnow(),
            "started_at": None,
            "completed_at": None,
            "metadata": metadata or {},
            "result_id": None,
            "error": None,
        }

        # Create study record in database
        if self.db:
            study = Study(
                id=job_id,
                patient_id=str(patient_id),
                upload_id=str(upload_id),
                user_id=str(user_id),
                type=processing_type.value,
                status=ProcessingStatus.QUEUED.value,
                queued_at=job_info["queued_at"],
                metadata=job_info["metadata"]
            )
            await self.study_repository.create(study)

        # Store in active jobs for runtime reference
        self.active_jobs[job_id] = job_info

        # Add to processing queue
        await self.processing_queue.put(job_id)

        # Notify user that processing started
        await self.notification_service.send_notification(
            user_id=str(user_id),
            notification_type=NotificationType.PROCESSING_STARTED,
            data={
                "job_id": job_id,
                "upload_id": str(upload_id),
                "processing_type": processing_type.value
            }
        )

        # Start worker if not already running
        await self.start()

        return job_info

    async def _process_queue(self):
        """Worker task to process the queued jobs"""
        while True:
            try:
                job_id = await self.processing_queue.get()
                job_info = self.active_jobs.get(job_id)

                if not job_info:
                    # Load from database if not in memory
                    if self.db:
                        study = await self.study_repository.get_by_id(job_id)
                        if study:
                            job_info = {
                                "id": str(study.id),
                                "upload_id": str(study.upload_id),
                                "user_id": str(study.user_id),
                                "patient_id": str(study.patient_id),
                                "processing_type": ProcessingType(study.type),
                                "status": ProcessingStatus(study.status),
                                "queued_at": study.queued_at,
                                "started_at": study.started_at,
                                "completed_at": study.completed_at,
                                "metadata": study.metadata,
                                "result_id": study.result_id,
                                "error": study.error
                            }
                            self.active_jobs[job_id] = job_info
                        else:
                            logger.warning(f"Job {job_id} not found in database")
                            continue
                    else:
                        logger.warning(f"Job {job_id} not found in active jobs")
                        continue

                # Ensure that we don't exceed the max concurrent jobs
                if len(self.processing_tasks) >= self.max_concurrent_jobs:
                    logger.info(f"Max concurrent jobs reached. Job {job_id} is waiting.")
                    await asyncio.sleep(1)
                    self.processing_queue.put_nowait(job_id)
                    continue

                # Mark the job as running
                self.active_jobs[job_id]["status"] = ProcessingStatus.RUNNING
                started_time = datetime.utcnow()
                self.active_jobs[job_id]["started_at"] = started_time

                # Update database
                if self.db:
                    await self.study_repository.update_status(
                        job_id, 
                        ProcessingStatus.RUNNING.value,
                        started_at=started_time
                    )

                # Add the task to the active set
                self.processing_tasks.add(job_id)

                # Create processing task
                process_task = asyncio.create_task(self._process_job(job_info))
                
                # Add callback to handle completion and errors
                process_task.add_done_callback(
                    lambda t, job_id=job_id: asyncio.create_task(
                        self._handle_job_completion(job_id, t)
                    )
                )
                
            except Exception as e:
                logger.error(f"Error in process queue: {e}")
                await asyncio.sleep(1)  # Prevent tight loop on persistent errors

    async def _handle_job_completion(self, job_id: str, task):
        """Handle job completion and update database"""
        try:
            # Get the result or exception
            result = task.result()
            
            # Update job status to completed
            completed_time = datetime.utcnow()
            self.active_jobs[job_id]["status"] = ProcessingStatus.COMPLETED
            self.active_jobs[job_id]["completed_at"] = completed_time
            self.active_jobs[job_id]["result_id"] = result["result_id"]
            
            # Update database
            if self.db:
                await self.study_repository.update_status(
                    job_id,
                    ProcessingStatus.COMPLETED.value,
                    completed_at=completed_time,
                    result_id=result["result_id"]
                )
            
            # Notify user about completion
            await self.notification_service.send_notification(
                user_id=self.active_jobs[job_id]["user_id"],
                notification_type=NotificationType.PROCESSING_COMPLETE,
                data={"job_id": job_id, "status": "completed"}
            )
            
        except Exception as e:
            # Update job status to failed
            self.active_jobs[job_id]["status"] = ProcessingStatus.FAILED
            self.active_jobs[job_id]["error"] = str(e)
            
            # Update database
            if self.db:
                await self.study_repository.update_status(
                    job_id,
                    ProcessingStatus.FAILED.value,
                    error=str(e)
                )
            
            # Notify user about failure
            await self.notification_service.send_notification(
                user_id=self.active_jobs[job_id]["user_id"],
                notification_type=NotificationType.PROCESSING_FAILED,
                data={"job_id": job_id, "error": str(e)}
            )
            
            # Log the error
            logger.error(f"Error processing job {job_id}: {e}")
        
        finally:
            # Remove the job from active tasks
            self.processing_tasks.discard(job_id)
            self.processing_queue.task_done()

    async def _process_job(self, job_info: Dict[str, Any]) -> Dict[str, Any]:
        """Process a job using the preprocessing pipeline"""
        logger.info(f"Processing job {job_info['id']} - {job_info['processing_type']}")
        
        # Get the upload data from storage service
        upload_id = job_info["upload_id"]
        file_data = await self.storage_service.get_file(upload_id)
        processing_type = job_info["processing_type"]
        
        # Prepare data dictionary for preprocessing pipeline
        data_for_preprocessing = {}
        
        # Add data to the appropriate modality key based on processing type
        if processing_type == ProcessingType.MRI:
            data_for_preprocessing["mri"] = file_data
        elif processing_type == ProcessingType.EEG:
            data_for_preprocessing["eeg"] = file_data
        elif processing_type == ProcessingType.TEXT:
            data_for_preprocessing["text"] = file_data
        elif processing_type == ProcessingType.COMBINED:
            # For combined processing, extract data from metadata
            # Assuming metadata contains keys for the different modalities
            for modality in ["mri", "eeg", "text"]:
                if modality in job_info["metadata"]:
                    modality_id = job_info["metadata"][modality]
                    if modality_id:
                        modality_data = await self.storage_service.get_file(modality_id)
                        data_for_preprocessing[modality] = modality_data
        
        # Configure preprocessing steps based on processing type and metadata
        self._configure_preprocessing_steps(job_info)
        
        # Run preprocessing pipeline (convert to sync since preprocessing.run is not async)
        # Using run_in_executor to avoid blocking the event loop
        loop = asyncio.get_event_loop()
        processed_data = await loop.run_in_executor(
            None, 
            self.preprocessing_pipeline.run,
            data_for_preprocessing
        )
        
        # Store processed results
        result_id = str(uuid4())
        await self.storage_service.store_processed_data(result_id, processed_data)
        
        return {
            "result_id": result_id,
            "processed_data": processed_data
        }

    def _configure_preprocessing_steps(self, job_info: Dict[str, Any]):
        """Configure preprocessing steps based on job info"""
        processing_type = job_info["processing_type"]
        metadata = job_info["metadata"]
        
        # Clear existing steps to start fresh
        self.preprocessing_pipeline.steps = []
        
        # Configure steps based on processing type
        if processing_type == ProcessingType.MRI or processing_type == ProcessingType.COMBINED:
            if "mri" in metadata:
                # Import specific MRI preprocessing functions
                from preprocessing.mri.skull_strip import skull_strip
                from preprocessing.mri.normalization import normalize_intensity
                
                # Add MRI-specific steps
                self.preprocessing_pipeline.add_step(skull_strip, "mri", "skull_stripping")
                self.preprocessing_pipeline.add_step(normalize_intensity, "mri", "intensity_normalization")
        
        if processing_type == ProcessingType.EEG or processing_type == ProcessingType.COMBINED:
            if "eeg" in metadata:
                # Import specific EEG preprocessing functions
                from preprocessing.eeg.filtering import bandpass_filter
                from preprocessing.eeg.artifact_removal import remove_artifacts
                
                # Add EEG-specific steps
                self.preprocessing_pipeline.add_step(bandpass_filter, "eeg", "bandpass_filtering")
                self.preprocessing_pipeline.add_step(remove_artifacts, "eeg", "artifact_removal")
        
        if processing_type == ProcessingType.TEXT or processing_type == ProcessingType.COMBINED:
            if "text" in metadata:
                # Import specific text preprocessing functions
                from preprocessing.text.tokenizer import tokenize
                from preprocessing.text.preprocessing import preprocess_text
                
                # Add text-specific steps
                self.preprocessing_pipeline.add_step(preprocess_text, "text", "text_preprocessing")
                self.preprocessing_pipeline.add_step(tokenize, "text", "tokenization")
                
    async def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get the status of a job"""
        # First check active_jobs
        if job_id in self.active_jobs:
            return self.active_jobs[job_id]
        
        # If not in active_jobs, check the database
        if self.db:
            study = await self.study_repository.get_by_id(job_id)
            if study:
                return {
                    "id": str(study.id),
                    "upload_id": str(study.upload_id),
                    "user_id": str(study.user_id),
                    "patient_id": str(study.patient_id),
                    "processing_type": study.type,
                    "status": study.status,
                    "queued_at": study.queued_at.isoformat() if study.queued_at else None,
                    "started_at": study.started_at.isoformat() if study.started_at else None,
                    "completed_at": study.completed_at.isoformat() if study.completed_at else None,
                    "metadata": study.metadata,
                    "result_id": study.result_id,
                    "error": study.error
                }
                
        # Job not found
        return None
        
    async def get_patient_jobs(self, patient_id: str) -> List[Dict[str, Any]]:
        """Get all jobs for a patient"""
        if self.db:
            studies = await self.study_repository.get_by_patient_id(patient_id)
            return [
                {
                    "id": str(study.id),
                    "upload_id": str(study.upload_id),
                    "user_id": str(study.user_id),
                    "patient_id": str(study.patient_id),
                    "processing_type": study.type,
                    "status": study.status,
                    "queued_at": study.queued_at.isoformat() if study.queued_at else None,
                    "started_at": study.started_at.isoformat() if study.started_at else None,
                    "completed_at": study.completed_at.isoformat() if study.completed_at else None,
                    "metadata": study.metadata,
                    "result_id": study.result_id,
                    "error": study.error
                }
                for study in studies
            ]
        return []