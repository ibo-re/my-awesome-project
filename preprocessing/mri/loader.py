# /preprocessing/mri/loader.py
"""
NIfTI loader for MRI preprocessing.
"""
import logging
import os
from typing import Dict, Union, Optional
from uuid import uuid4
import json
import tempfile
import shutil
import zipfile

import nibabel as nib
import numpy as np
from sqlalchemy.exc import SQLAlchemyError

from backend.services.orchestrator import OrchestrationService
from backend.services.notification import NotificationType
from database.repositories.study_repository import StudyRepository
from database.repositories.patient_repository import PatientRepository

logger = logging.getLogger(__name__)

async def load_nifti(
    file_id: str,
    study_id: str,
    orchestration_service: OrchestrationService,
    from_bytes: bool = False,
    bytes_data: Optional[bytes] = None
) -> Dict[str, Union[np.ndarray, Dict]]:
    """
    Load a NIfTI file and return its data and metadata.

    Args:
        file_id: ID of the NIfTI file in the database
        study_id: ID of the associated study
        orchestration_service: OrchestrationService for database and storage access
        from_bytes: If True, load from bytes_data instead of S3
        bytes_data: Optional byte stream of NIfTI file

    Returns:
        Dictionary containing:
            'data': The image data as numpy array
            'affine': The affine transformation matrix
            'header': The NIfTI header information
            'metadata': Additional metadata
    """
    logger.info(f"Loading NIfTI file: {file_id} for study {study_id}")
    study_repo = StudyRepository(orchestration_service.db)

    try:
        # Validate study_id
        study = await study_repo.get_by_id(study_id)
        if not study:
            raise ValueError(f"Study with ID {study_id} not found")

        # Validate file_id
        file_data = await study_repo.get_file_info(file_id)
        if not file_data or file_data['file_type'] != 'mri':
            raise ValueError(f"NIfTI file with ID {file_id} not found or invalid type")

        # Update study status
        await study_repo.update_study_status(study_id, 'LOADING')

        # Load NIfTI data
        if from_bytes and bytes_data:
            img = nib.Nifti1Image.from_bytes(bytes_data)
        else:
            file_content = await orchestration_service.storage_service.get_file_from_s3(file_data['filepath'])
            img = nib.Nifti1Image.from_bytes(file_content)

        # Extract data and metadata
        data = img.get_fdata()
        affine = img.affine
        header = img.header

        # Create result dictionary
        result = {
            'data': data,
            'affine': affine,
            'header': dict(header),
            'metadata': {
                'shape': data.shape,
                'dimensions': len(data.shape),
                'file_id': file_id,
                'study_id': study_id,
                'file_size': file_data['file_size'],
                'data_type': str(data.dtype)
            }
        }

        # Store metadata in S3 and link to study
        metadata_id = str(uuid4())
        metadata_path = await orchestration_service.storage_service.upload_to_s3_dict(
            result['metadata'], metadata_id, 'mri_metadata'
        )
        metadata_file = {
            'id': metadata_id,
            'filename': f"mri_metadata_{study_id}.json",
            'filepath': metadata_path,
            'file_size': len(json.dumps(result['metadata'])),
            'description': f"MRI metadata for file {file_id} in study {study_id}",
            'uploaded_by': study.uploaded_by,
            'study_id': study_id,
            'file_type': 'mri_metadata',
            'study': study
        }
        await study_repo.add_file_to_study(study_repo.db, study_id, metadata_file)

        # Update study status
        await study_repo.update_study_status(study_id, 'LOADED')

        logger.debug(f"Successfully loaded NIfTI with shape {data.shape} for study {study_id}")
        return result

    except Exception as e:
        logger.error(f"Error loading NIfTI file {file_id} for study {study_id}: {str(e)}")
        await study_repo.update_study_status(study_id, 'FAILED')
        await orchestration_service.notification_service.send_notification(
            user_id=str(study.uploaded_by),
            notification_type=NotificationType.SYSTEM_ALERT,
            data={
                'study_id': study_id,
                'message': f"Failed to load NIfTI file {file_id}: {str(e)}"
            }
        )
        raise

async def load_dicom_to_nifti(
    file_id: str,
    study_id: str,
    orchestration_service: OrchestrationService,
    output_file_id: Optional[str] = None
) -> Dict[str, Union[np.ndarray, Dict]]:
    """
    Convert DICOM files to NIfTI format and load the data.

    Args:
        file_id: ID of the DICOM file (e.g., ZIP archive) in the database
        study_id: ID of the associated study
        orchestration_service: OrchestrationService for database and storage access
        output_file_id: Optional ID for the converted NIfTI file (defaults to new UUID)

    Returns:
        Dictionary containing:
            'data': The image data as numpy array
            'affine': The affine transformation matrix
            'header': The NIfTI header information
            'metadata': Additional metadata
    """
    logger.info(f"Converting DICOM file {file_id} to NIfTI for study {study_id}")
    study_repo = StudyRepository(orchestration_service.db)

    try:
        import dicom2nifti

        # Validate study_id
        study = await study_repo.get_by_id(study_id)
        if not study:
            raise ValueError(f"Study with ID {study_id} not found")

        # Validate file_id
        file_data = await study_repo.get_file_info(file_id)
        if not file_data or file_data['file_type'] != 'dicom':
            raise ValueError(f"DICOM file with ID {file_id} not found or invalid type")

        # Update study status
        await study_repo.update_study_status(study_id, 'LOADING')

        # Create temporary directory for DICOM extraction and conversion
        with tempfile.TemporaryDirectory() as temp_dir:
            # Fetch DICOM file from S3
            dicom_content = await orchestration_service.storage_service.get_file_from_s3(file_data['filepath'])

            # Extract ZIP (assuming DICOM is a ZIP archive)
            dicom_dir = os.path.join(temp_dir, 'dicom')
            os.makedirs(dicom_dir)
            zip_path = os.path.join(temp_dir, 'dicom.zip')
            with open(zip_path, 'wb') as f:
                f.write(dicom_content)
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(dicom_dir)

            # Convert DICOM to NIfTI
            output_file_id = output_file_id or str(uuid4())
            output_path = os.path.join(temp_dir, f"{output_file_id}.nii.gz")
            dicom2nifti.convert_directory(dicom_dir, output_path)
            logger.debug(f"DICOM conversion successful, saved to {output_path}")

            # Read NIfTI file and upload to S3
            with open(output_path, 'rb') as f:
                nifti_content = f.read()
            nifti_path = await orchestration_service.storage_service.upload_to_s3(
                nifti_content, output_file_id, 'mri_files'
            )

            # Link NIfTI file to study
            nifti_file = {
                'id': output_file_id,
                'filename': f"mri_{study_id}.nii.gz",
                'filepath': nifti_path,
                'file_size': len(nifti_content),
                'description': f"Converted NIfTI file from DICOM {file_id} for study {study_id}",
                'uploaded_by': study.uploaded_by,
                'study_id': study_id,
                'file_type': 'mri',
                'study': study
            }
            await study_repo.add_file_to_study(study_repo.db, study_id, nifti_file)

            # Load the converted NIfTI file
            result = await load_nifti(
                file_id=output_file_id,
                study_id=study_id,
                orchestration_service=orchestration_service,
                from_bytes=True,
                bytes_data=nifti_content
            )

        # Update study status
        await study_repo.update_study_status(study_id, 'LOADED')

        logger.debug(f"Successfully converted DICOM to NIfTI for study {study_id}")
        return result

    except ImportError:
        logger.error("dicom2nifti package not installed. Install with: pip install dicom2nifti")
        await study_repo.update_study_status(study_id, 'FAILED')
        await orchestration_service.notification_service.send_notification(
            user_id=str(study.uploaded_by),
            notification_type=NotificationType.SYSTEM_ALERT,
            data={
                'study_id': study_id,
                'message': f"Failed to convert DICOM file {file_id}: dicom2nifti not installed"
            }
        )
        raise
    except Exception as e:
        logger.error(f"Error converting DICOM file {file_id} to NIfTI for study {study_id}: {str(e)}")
        await study_repo.update_study_status(study_id, 'FAILED')
        await orchestration_service.notification_service.send_notification(
            user_id=str(study.uploaded_by),
            notification_type=NotificationType.SYSTEM_ALERT,
            data={
                'study_id': study_id,
                'message': f"Failed to convert DICOM file {file_id}: {str(e)}"
            }
        )
        raise