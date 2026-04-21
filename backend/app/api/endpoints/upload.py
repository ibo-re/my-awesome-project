import logging
import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user, validate_file_size, get_db, get_patient_repository, get_study_repository
from app.logging import get_request_logger
from database.repositories.patient_repository import PatientRepository
from database.repositories.study_repository import StudyRepository
from app.schemas.upload import FileResponse, FilesListResponse
from services.storage import StorageService
from database.models.user import User

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post(
    "/mri",
    response_model=FileResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload MRI file"
)
async def upload_mri_file(
    file: UploadFile = File(...),
    patient_id: Optional[str] = Form(None),
    study_id: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    patient_repo: PatientRepository = Depends(get_patient_repository),
    study_repo: StudyRepository = Depends(get_study_repository),
    _: None = Depends(validate_file_size)
):
    """
    Upload an MRI file for a patient.
    
    - **file**: The MRI file to upload
    - **patient_id**: ID of the patient
    - **study_id**: Optional ID of an existing study
    - **description**: Optional description of the MRI
    """
    request_logger = get_request_logger(current_user)
    request_logger.info(f"Uploading MRI file for patient {patient_id if patient_id else 'anonymous'}")

    try:
        # Generate unique file ID
        file_id = str(uuid.uuid4())

        # If no patient_id provided, upload to S3 without database tracking
        if not patient_id:
            # Save the file to S3 storage only
            file_content = await file.read()
            await file.seek(0)

            from app.config import settings
            from app.schemas.upload import UploadStatus
            from datetime import datetime
            import os
            import boto3

            storage_config = settings.get_storage_config()
            file_extension = os.path.splitext(file.filename)[1] if file.filename else ".bin"

            # Construct the S3 key
            base_path = storage_config.get('base_path', '')
            if base_path:
                s3_object_name = f"{base_path}/mri/{file_id}{file_extension}"
            else:
                s3_object_name = f"mri/{file_id}{file_extension}"

            # Get S3 client and upload
            s3_client = boto3.client(
                service_name='s3',
                aws_access_key_id=storage_config['access_key_id'],
                aws_secret_access_key=storage_config['secret_access_key'],
                region_name=storage_config['region'],
                endpoint_url=storage_config.get('endpoint_url')
            )

            s3_client.put_object(
                Bucket=storage_config['bucket_name'],
                Key=s3_object_name,
                Body=file_content,
                ContentType=file.content_type or 'application/octet-stream'
            )

            return {
                "id": file_id,
                "filename": file.filename,
                "file_size": file.size if file.size else len(file_content),
                "content_type": file.content_type or 'application/octet-stream',
                "status": UploadStatus.PROCESSED,
                "storage_path": s3_object_name,
                "created_at": datetime.utcnow(),
                "message": "File uploaded successfully (no patient association)"
            }

        # Upload file with patient/study tracking using StorageService
        result = await StorageService.upload_to_s3(
            file=file,
            file_id=file_id,
            file_type="mri",
            patient_id=patient_id,
            study_id=study_id,
            description=description,
            uploaded_by=str(current_user.id),
            patient_repo=patient_repo,
            study_repo=study_repo,
            db=db
        )

        # Commit the transaction
        await db.commit()

        return result

    except HTTPException as e:
        if db:
            await db.rollback()
        raise
    except Exception as e:
        if db:
            await db.rollback()
        request_logger.error(f"Error uploading MRI file: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error uploading MRI file: {str(e)}"
        )

@router.post(
    "/eeg",
    response_model=FileResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload EEG file"
)
async def upload_eeg_file(
    file: UploadFile = File(...),
    patient_id: str = Form(...),
    study_id: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    patient_repo: PatientRepository = Depends(get_patient_repository),
    study_repo: StudyRepository = Depends(get_study_repository),
    _: None = Depends(validate_file_size)
):
    """
    Upload an EEG file for a patient.
    
    - **file**: The EEG file to upload
    - **patient_id**: ID of the patient
    - **study_id**: Optional ID of an existing study
    - **description**: Optional description of the EEG
    """
    request_logger = get_request_logger(current_user)
    request_logger.info(f"Uploading EEG file for patient {patient_id}")
    
    try:
        # Generate unique file ID
        file_id = str(uuid.uuid4())

        # Log warning about default EEG recording type
        request_logger.warning(f"EEG file {file_id} will use default recording_type=ROUTINE")

        # Upload file with patient/study tracking using StorageService
        result = await StorageService.upload_to_s3(
            file=file,
            file_id=file_id,
            file_type="eeg",
            patient_id=patient_id,
            study_id=study_id,
            description=description,
            uploaded_by=str(current_user.id),
            patient_repo=patient_repo,
            study_repo=study_repo,
            db=db
        )

        # Commit the transaction
        await db.commit()

        return result

    except HTTPException as e:
        if db:
            await db.rollback()
        raise
    except Exception as e:
        if db:
            await db.rollback()
        request_logger.error(f"Error uploading EEG file: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error uploading EEG file: {str(e)}"
        )

@router.get(
    "/",
    response_model=FilesListResponse,
    summary="List uploaded files"
)
async def list_uploads(
    patient_id: Optional[str] = None,
    study_id: Optional[str] = None,
    file_type: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    study_repo: StudyRepository = Depends(get_study_repository)
):
    """
    List uploaded files with optional filtering.
    
    - **patient_id**: Optional filter by patient ID
    - **study_id**: Optional filter by study ID
    - **file_type**: Optional filter by file type ('mri' or 'eeg')
    - **skip**: Number of items to skip (pagination)
    - **limit**: Maximum number of items to return (pagination)
    """
    request_logger = get_request_logger(current_user)
    request_logger.info(f"Listing uploads with filters: patient_id={patient_id}, study_id={study_id}, file_type={file_type}")
    
    try:
        # Get files using StudyRepository
        files = await study_repo.get_files(
            patient_id=patient_id,
            study_id=study_id,
            file_type=file_type,
            skip=skip,
            limit=limit
        )
        
        # Generate access URLs for each file
        for file in files:
            file["access_url"] = await StorageService.generate_presigned_url(file["filepath"])
        
        return {
            "total": len(files),
            "items": files
        }
        
    except Exception as e:
        request_logger.error(f"Error listing uploads: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error listing uploads: {str(e)}"
        )

@router.delete(
    "/{file_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an uploaded file"
)
async def delete_upload(
    file_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    study_repo: StudyRepository = Depends(get_study_repository)
):
    """
    Delete an uploaded file.
    
    - **file_id**: ID of the file to delete
    """
    request_logger = get_request_logger(current_user)
    request_logger.info(f"Deleting file with ID: {file_id}")
    
    try:
        # Get file details to determine file type
        file_info = await study_repo.get_file_info(file_id)
        
        if not file_info:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"File with ID {file_id} not found"
            )
        
        # Delete the file from S3 storage
        await StorageService.delete_from_s3(file_info["filepath"])
        
        # Delete the file
        file_deleted = await study_repo.delete_file(file_id)
        
        if not file_deleted:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to delete file with ID {file_id}"
            )
        
        # Commit the transaction
        await db.commit()
        
    except HTTPException as e:
        if db:
            await db.rollback()
        raise
    except Exception as e:
        if db:
            await db.rollback()
        request_logger.error(f"Error deleting file: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error deleting file: {str(e)}"
        )