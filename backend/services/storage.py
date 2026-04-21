import os
import boto3
import logging
import uuid
from typing import Optional
from botocore.exceptions import ClientError
from fastapi import UploadFile, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from app.config import settings
from database.repositories.patient_repository import PatientRepository
from database.repositories.study_repository import StudyRepository

logger = logging.getLogger(__name__)

class StorageService:
    """
    Service for handling file storage operations with AWS S3 and database interactions
    """
    
    @staticmethod
    async def _get_s3_client():
        """
        Get a configured S3 client (works with both AWS S3 and Cloudflare R2)
        """
        storage_config = settings.get_storage_config()

        client_params = {
            'service_name': 's3',
            'aws_access_key_id': storage_config['access_key_id'],
            'aws_secret_access_key': storage_config['secret_access_key'],
            'region_name': storage_config['region']
        }

        # Add endpoint URL for R2 or custom S3-compatible storage
        if storage_config.get('endpoint_url'):
            client_params['endpoint_url'] = storage_config['endpoint_url']

        return boto3.client(**client_params)
    
    @staticmethod
    async def upload_to_s3(
        file: UploadFile,
        file_id: str,
        file_type: str,
        patient_id: Optional[str] = None,
        study_id: Optional[str] = None,
        description: Optional[str] = None,
        uploaded_by: str = None,
        patient_repo: PatientRepository = None,
        study_repo: StudyRepository = None,
        db: AsyncSession = None
    ) -> dict:
        """
        Upload a file to S3 bucket and store metadata in the database
        
        Args:
            file: The file to upload
            file_id: Unique identifier for the file
            file_type: Type of the file (e.g., 'mri', 'eeg')
            patient_id: ID of the patient
            study_id: Optional ID of an existing study
            description: Optional description of the file
            uploaded_by: ID of the user uploading the file
            patient_repo: PatientRepository instance
            study_repo: StudyRepository instance
            db: Async database session
            
        Returns:
            dict: Study and file metadata (study_id, file_path, etc.)
        """
        try:
            # Verify patient exists
            patient = await patient_repo.get_by_id(patient_id)
            if not patient:
                logger.error(f"Patient with ID {patient_id} not found")
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Patient with ID {patient_id} not found"
                )
            
            # Create object name (key) in S3/R2 bucket
            storage_config = settings.get_storage_config()
            file_extension = os.path.splitext(file.filename)[1] if file.filename else ".bin"

            # Construct the S3 key with optional base path
            base_path = storage_config.get('base_path', '')
            if base_path:
                s3_object_name = f"{base_path}/{file_type}/{file_id}{file_extension}"
            else:
                s3_object_name = f"{file_type}/{file_id}{file_extension}"
            
            # Get file content
            file_content = await file.read()
            
            # Reset file position to start for future reads if needed
            await file.seek(0)
            
            # Get S3 client
            s3_client = await StorageService._get_s3_client()

            # Upload file to S3/R2
            s3_client.put_object(
                Bucket=storage_config['bucket_name'],
                Key=s3_object_name,
                Body=file_content,
                ContentType=file.content_type or 'application/octet-stream'
            )
            
            # Get or create study
            if study_id:
                study = await study_repo.get_by_id(study_id)
                if not study or study.patient_id != patient_id:
                    logger.error(f"Study with ID {study_id} not found or does not belong to patient {patient_id}")
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Study with ID {study_id} not found or does not belong to patient {patient_id}"
                    )
            else:
                study_data = {
                    "id": str(uuid.uuid4()),
                    "patient_id": patient_id,
                    "created_by": uploaded_by,
                    "description": description
                }
                study = await study_repo.create(study_data)
            
            # Create file record
            file_data = {
                "id": file_id,
                "filename": file.filename,
                "filepath": s3_object_name,
                "file_size": file.size,
                "description": description,
                "uploaded_by": uploaded_by,
                "study_id": study.id,
                "file_type": file_type
            }
            
            # Add file to study (updates /database/models/eeg.py or /database/models/mri.py)
            await study_repo.add_file_to_study(study.id, file_data)

            # Import required for response
            from datetime import datetime
            from app.schemas.upload import UploadStatus

            # Return metadata for endpoint response matching FileResponse schema
            return {
                "id": file_id,
                "filename": file.filename,
                "file_size": file.size,
                "content_type": file.content_type or 'application/octet-stream',
                "status": UploadStatus.PROCESSED,
                "storage_path": s3_object_name,
                "created_at": datetime.utcnow(),
                "message": "File uploaded successfully"
            }
            
        except HTTPException as e:
            raise
        except Exception as e:
            logger.error(f"Error uploading file to S3 or updating database: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to upload file or update database: {str(e)}"
            )
    
    @staticmethod
    async def delete_from_s3(file_path: str) -> bool:
        """
        Delete a file from S3/R2 bucket

        Args:
            file_path: The S3/R2 path of the file to delete

        Returns:
            bool: True if file was deleted successfully
        """
        try:
            # Get S3 client
            s3_client = await StorageService._get_s3_client()
            storage_config = settings.get_storage_config()

            # Delete the file
            s3_client.delete_object(
                Bucket=storage_config['bucket_name'],
                Key=file_path
            )

            return True

        except Exception as e:
            logger.error(f"Error deleting file from S3/R2: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to delete file: {str(e)}"
            )
            
    @staticmethod
    async def generate_presigned_url(file_path: str, expiration: int = 3600) -> str:
        """
        Generate a presigned URL for accessing a file in S3/R2

        Args:
            file_path: The S3/R2 path of the file
            expiration: URL expiration time in seconds (default: 1 hour)

        Returns:
            str: Presigned URL
        """
        try:
            # Get S3 client
            s3_client = await StorageService._get_s3_client()
            storage_config = settings.get_storage_config()

            # Generate presigned URL
            url = s3_client.generate_presigned_url(
                'get_object',
                Params={
                    'Bucket': storage_config['bucket_name'],
                    'Key': file_path
                },
                ExpiresIn=expiration
            )

            return url

        except ClientError as e:
            logger.error(f"Error generating presigned URL: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to generate access URL: {str(e)}"
            )

    @staticmethod
    async def download_from_s3(file_path: str) -> bytes:
        """
        Download a file from S3/R2 bucket and return its contents

        Args:
            file_path: The S3/R2 path of the file to download

        Returns:
            bytes: File contents
        """
        try:
            # Get S3 client
            s3_client = await StorageService._get_s3_client()
            storage_config = settings.get_storage_config()

            # Download the file
            response = s3_client.get_object(
                Bucket=storage_config['bucket_name'],
                Key=file_path
            )

            # Read and return the file content
            return response['Body'].read()

        except ClientError as e:
            logger.error(f"Error downloading file from S3/R2: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to download file: {str(e)}"
            )
        except Exception as e:
            logger.error(f"Error downloading file from S3/R2: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to download file: {str(e)}"
            )