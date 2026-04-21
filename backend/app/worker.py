# backend/app/worker.py
import logging
import time
import uuid
import numpy as np
import json
from typing import Dict, Any, Optional
from celery import Celery
from uuid import UUID, uuid4
from datetime import datetime

from app.config import settings
from app.schemas.upload import UploadStatus
from app.schemas.mri import MRIData, MRIResult, Abnormality, AbnormalityType
from app.schemas.eeg import EEGData, EEGResult, EEGAnomaly, WavePattern
from agents.imaging.agent import ImagingAgent
from agents.eeg.agent import EEGAgent
from agents.report.agent import ReportAgent
from services.orchestrator import OrchestrationService
from services.notification import NotificationType
from database.repositories.study_repository import StudyRepository
from database.repositories.patient_repository import PatientRepository
from database.repositories.user_repository import UserRepository
from sqlalchemy.exc import SQLAlchemyError

# Configure Celery
celery_app = Celery(
    "worker",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND
)

celery_app.conf.task_routes = {
    "app.worker.process_mri_data": {"queue": "mri"},
    "app.worker.process_eeg_data": {"queue": "eeg"},
    "app.worker.generate_report": {"queue": "report"}
}

# Logging setup
logger = logging.getLogger(__name__)

# Initialize OrchestrationService
orchestration_service = OrchestrationService()

# Initialize agents
mri_agent = ImagingAgent(
    config=settings.MRI_AGENT_CONFIG,
    orchestration_service=orchestration_service
)

eeg_agent = EEGAgent(
    config=settings.EEG_AGENT_CONFIG,
    orchestration_service=orchestration_service
)

report_agent = ReportAgent(
    config={},  # Report agent doesn't need specific config
    orchestration_service=orchestration_service
)

@celery_app.task(name="app.worker.process_mri_data")
async def process_mri_data(upload_id: str, user_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Process an MRI data file

    Args:
        upload_id: ID of the uploaded file (file_id)
        user_id: ID of the user who uploaded the file
        metadata: Additional metadata for processing

    Returns:
        Dict with processing results
    """
    try:
        logger.info(f"Processing MRI data for upload {upload_id}")
        study_repo = StudyRepository(orchestration_service.db)
        patient_repo = PatientRepository(orchestration_service.db)
        user_repo = UserRepository(orchestration_service.db)

        # Validate user_id
        user = await user_repo.get_by_id(user_id)
        if not user:
            raise ValueError(f"User with ID {user_id} not found")

        # Validate upload_id
        file_data = await study_repo.get_file_info(upload_id)
        if not file_data or file_data['file_type'] != 'mri':
            raise ValueError(f"MRI file with ID {upload_id} not found")
        
        study_id = file_data['study_id']
        study = await study_repo.get_by_id(study_id)
        if not study:
            raise ValueError(f"Study with ID {study_id} not found")

        # Validate patient_id
        patient_id = metadata.get("patient_id", study.patient_id)
        if patient_id != study.patient_id:
            raise ValueError(f"Provided patient_id {patient_id} does not match study patient_id {study.patient_id}")
        patient = await patient_repo.get_by_id(patient_id)
        if not patient:
            raise ValueError(f"Patient with ID {patient_id} not found")

        # Update study status
        await study_repo.update_study_status(study_id, 'IN_PROGRESS')

        # Send PROCESSING_STARTED notification
        await orchestration_service.notification_service.send_notification(
            user_id=user_id,
            notification_type=NotificationType.PROCESSING_STARTED,
            data={
                'study_id': study_id,
                'filename': file_data['filename'],
                'agent': 'imaging'
            }
        )

        # Prepare data for agent
        data = {
            'scan_uid': upload_id,
            'study_id': study_id,
            'patient_id': patient_id,
            'user_id': user_id,
            'filename': file_data['filename'],
            'modality': metadata.get('sequence_type', 'T1'),
            'preprocessing': metadata.get('preprocessing', {}),
            'task': metadata.get('task', 'analyze'),
            'mri_data': await orchestration_service.storage_service.get_file_from_s3(file_data['filepath'])
        }

        # Process using agent
        agent_results = await mri_agent.execute(data)

        if 'error' in agent_results:
            raise ValueError(agent_results['error'])

        # Map agent results to schema
        abnormalities = []
        for ab in agent_results.get("abnormalities", []):
            abnormalities.append(
                Abnormality(
                    type=ab.get("type", AbnormalityType.OTHER),
                    location=ab.get("location"),
                    size_mm=ab.get("size_mm"),
                    confidence=ab.get("confidence", 0.0),
                    description=ab.get("description")
                )
            )

        # Create result object
        result_id = str(uuid4())
        mri_result = MRIResult(
            id=UUID(result_id),
            upload_id=UUID(upload_id),
            mri_data_id=uuid4(),
            processing_date=datetime.utcnow(),
            abnormalities=abnormalities,
            overall_assessment=agent_results.get("assessment", "No significant findings"),
            confidence_score=agent_results.get("confidence", 0.0),
            processing_time_seconds=agent_results.get("metadata", {}).get("execution_time", 0.0)
        )

        # Store result in S3 and link to study
        result_path = await orchestration_service.storage_service.upload_to_s3_dict(
            agent_results, result_id, 'mri_results'
        )
        result_file = {
            'id': result_id,
            'filename': f"mri_results_{study_id}.json",
            'filepath': result_path,
            'file_size': len(json.dumps(agent_results)),
            'description': f"MRI processing results for study {study_id}",
            'uploaded_by': user_id,
            'study_id': study_id,
            'file_type': 'mri_result',
            'study': study
        }
        await study_repo.add_file_to_study(study_repo.db, study_id, result_file)

        # Update study status
        await study_repo.update_study_status(study_id, 'COMPLETED')

        # Send PROCESSING_COMPLETE notification
        await orchestration_service.notification_service.send_notification(
            user_id=user_id,
            notification_type=NotificationType.PROCESSING_COMPLETE,
            data={
                'study_id': study_id,
                'filename': file_data['filename'],
                'agent': 'imaging'
            }
        )

        return {
            "result_id": result_id,
            "upload_id": upload_id,
            "status": "completed",
            "abnormalities_count": len(abnormalities),
            "has_significant_findings": any(ab.confidence > 0.7 for ab in abnormalities),
            "processing_time": mri_result.processing_time_seconds,
            "timestamp": datetime.utcnow().isoformat()
        }

    except (ValueError, SQLAlchemyError) as e:
        logger.error(f"Error processing MRI data for upload {upload_id}: {e}")
        if study_id:
            await study_repo.update_study_status(study_id, 'FAILED')
            await orchestration_service.notification_service.send_notification(
                user_id=user_id,
                notification_type=NotificationType.PROCESSING_FAILED,
                data={
                    'study_id': study_id,
                    'filename': file_data.get('filename', 'Unknown'),
                    'error': str(e),
                    'agent': 'imaging'
                }
            )
        return {
            "upload_id": upload_id,
            "status": "failed",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }

@celery_app.task(name="app.worker.process_eeg_data")
async def process_eeg_data(upload_id: str, user_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Process an EEG data file

    Args:
        upload_id: ID of the uploaded file (file_id)
        user_id: ID of the user who uploaded the file
        metadata: Additional metadata for processing

    Returns:
        Dict with processing results
    """
    try:
        logger.info(f"Processing EEG data for upload {upload_id}")
        study_repo = StudyRepository(orchestration_service.db)
        patient_repo = PatientRepository(orchestration_service.db)
        user_repo = UserRepository(orchestration_service.db)

        # Validate user_id
        user = await user_repo.get_by_id(user_id)
        if not user:
            raise ValueError(f"User with ID {user_id} not found")

        # Validate upload_id
        file_data = await study_repo.get_file_info(upload_id)
        if not file_data or file_data['file_type'] != 'eeg':
            raise ValueError(f"EEG file with ID {upload_id} not found")
        
        study_id = file_data['study_id']
        study = await study_repo.get_by_id(study_id)
        if not study:
            raise ValueError(f"Study with ID {study_id} not found")

        # Validate patient_id
        patient_id = metadata.get("patient_id", study.patient_id)
        if patient_id != study.patient_id:
            raise ValueError(f"Provided patient_id {patient_id} does not match study patient_id {study.patient_id}")
        patient = await patient_repo.get_by_id(patient_id)
        if not patient:
            raise ValueError(f"Patient with ID {patient_id} not found")

        # Update study status
        await study_repo.update_study_status(study_id, 'IN_PROGRESS')

        # Send PROCESSING_STARTED notification
        await orchestration_service.notification_service.send_notification(
            user_id=user_id,
            notification_type=NotificationType.PROCESSING_STARTED,
            data={
                'study_id': study_id,
                'filename': file_data['filename'],
                'agent': 'eeg'
            }
        )

        # Prepare data for agent
        data = {
            'recording_uid': upload_id,
            'study_id': study_id,
            'patient_id': patient_id,
            'user_id': user_id,
            'filename': file_data['filename'],
            'preprocessing': metadata.get('preprocessing', {}),
            'task': metadata.get('task', 'analyze')
        }

        # Process using agent
        agent_results = await eeg_agent.execute(data)

        if 'error' in agent_results:
            raise ValueError(agent_results['error'])

        # Map agent results to schema
        anomalies = []
        for an in agent_results.get("anomalies", []):
            anomalies.append(
                EEGAnomaly(
                    type=an.get("type", WavePattern.OTHER),
                    start_time=an.get("start_time", 0.0),
                    end_time=an.get("end_time", 0.0),
                    channels=an.get("channels", []),
                    intensity=an.get("intensity", 0.0),
                    confidence=an.get("confidence", 0.0),
                    description=an.get("description")
                )
            )

        # Create result object
        result_id = str(uuid4())
        eeg_result = EEGResult(
            id=UUID(result_id),
            upload_id=UUID(upload_id),
            eeg_data_id=uuid4(),
            processing_date=datetime.utcnow(),
            anomalies=anomalies,
            dominant_frequencies=agent_results.get("dominant_frequencies", {}),
            overall_assessment=agent_results.get("assessment", "No significant abnormalities"),
            confidence_score=agent_results.get("confidence", 0.0),
            processing_time_seconds=agent_results.get("metadata", {}).get("execution_time", 0.0)
        )

        # Store result in S3 and link to study
        result_path = await orchestration_service.storage_service.upload_to_s3_dict(
            agent_results, result_id, 'eeg_results'
        )
        result_file = {
            'id': result_id,
            'filename': f"eeg_results_{study_id}.json",
            'filepath': result_path,
            'file_size': len(json.dumps(agent_results)),
            'description': f"EEG processing results for study {study_id}",
            'uploaded_by': user_id,
            'study_id': study_id,
            'file_type': 'eeg_result',
            'study': study
        }
        await study_repo.add_file_to_study(study_repo.db, study_id, result_file)

        # Update study status
        await study_repo.update_study_status(study_id, 'COMPLETED')

        # Send PROCESSING_COMPLETE notification
        await orchestration_service.notification_service.send_notification(
            user_id=user_id,
            notification_type=NotificationType.PROCESSING_COMPLETE,
            data={
                'study_id': study_id,
                'filename': file_data['filename'],
                'agent': 'eeg'
            }
        )

        return {
            "result_id": result_id,
            "upload_id": upload_id,
            "status": "completed",
            "anomalies_count": len(anomalies),
            "has_significant_findings": any(an.confidence > 0.7 for an in anomalies),
            "processing_time": eeg_result.processing_time_seconds,
            "timestamp": datetime.utcnow().isoformat()
        }

    except (ValueError, SQLAlchemyError) as e:
        logger.error(f"Error processing EEG data for upload {upload_id}: {e}")
        if study_id:
            await study_repo.update_study_status(study_id, 'FAILED')
            await orchestration_service.notification_service.send_notification(
                user_id=user_id,
                notification_type=NotificationType.PROCESSING_FAILED,
                data={
                    'study_id': study_id,
                    'filename': file_data.get('filename', 'Unknown'),
                    'error': str(e),
                    'agent': 'eeg'
                }
            )
        return {
            "result_id": str(uuid4()),
            "upload_id": upload_id,
            "status": "failed",
            "error_message": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }

@celery_app.task(name="app.worker.generate_report")
async def generate_report(user_id: str, result_ids: list, report_type: str) -> Dict[str, Any]:
    """
    Generate a comprehensive report from multiple analysis results

    Args:
        user_id: ID of the user requesting the report
        result_ids: List of result file IDs (mri_result or eeg_result)
        report_type: Type of report to generate (summary, detailed, etc.)

    Returns:
        Dict with report details
    """
    try:
        logger.info(f"Generating {report_type} report for user {user_id}")
        study_repo = StudyRepository(orchestration_service.db)
        user_repo = UserRepository(orchestration_service.db)

        # Validate user_id
        user = await user_repo.get_by_id(user_id)
        if not user:
            raise ValueError(f"User with ID {user_id} not found")

        # Validate result_ids and find associated study
        if not result_ids:
            raise ValueError("At least one result_id is required")
        
        study_id = None
        imaging_results = {}
        eeg_results = {}
        for result_id in result_ids:
            file_data = await study_repo.get_file_info(result_id)
            if not file_data or file_data['file_type'] not in ['mri_result', 'eeg_result']:
                raise ValueError(f"Result with ID {result_id} not found or invalid type")
            
            if study_id is None:
                study_id = file_data['study_id']
            elif file_data['study_id'] != study_id:
                raise ValueError(f"Result {result_id} belongs to a different study")
            
            result_data = await orchestration_service.storage_service.get_file_from_s3(file_data['filepath'], as_json=True)
            if file_data['file_type'] == 'mri_result':
                imaging_results[result_id] = result_data
            else:
                eeg_results[result_id] = result_data

        study = await study_repo.get_by_id(study_id)
        if not study:
            raise ValueError(f"Study with ID {study_id} not found")
        
        if study.uploaded_by != user_id:
            raise ValueError(f"User {user_id} not authorized for study {study_id}")

        # Update study status
        await study_repo.update_study_status(study_id, 'REPORT_IN_PROGRESS')

        # Prepare data for report agent
        data = {
            'case_id': study_id,
            'patient_info': {'patient_id': study.patient_id},
            'user_id': user_id,
            'imaging_results': imaging_results,
            'eeg_results': eeg_results,
            'report_type': report_type
        }

        # Generate report
        report_results = await report_agent.execute(data)

        if 'error' in report_results:
            raise ValueError(report_results['error'])

        # Store report in S3 and link to study
        report_id = report_results['report_id']
        report_path = await orchestration_service.storage_service.upload_to_s3_dict(
            report_results['report'], report_id, 'reports'
        )
        report_file = {
            'id': report_id,
            'filename': f"report_{study_id}.json",
            'filepath': report_path,
            'file_size': len(json.dumps(report_results['report'])),
            'description': f"Report for study {study_id}",
            'uploaded_by': user_id,
            'study_id': study_id,
            'file_type': 'report',
            'study': study
        }
        await study_repo.add_file_to_study(study_repo.db, study_id, report_file)

        # Update study status
        await study_repo.update_study_status(study_id, 'REPORT_GENERATED')

        # Send REPORT_READY notification
        await orchestration_service.notification_service.send_notification(
            user_id=user_id,
            notification_type=NotificationType.REPORT_READY,
            data={
                'study_id': study_id,
                'title': report_results['report'].get('title', f"Report for Study {study_id}")
            }
        )

        return {
            "report_id": report_id,
            "user_id": user_id,
            "status": "completed",
            "report_type": report_type,
            "result_count": len(result_ids),
            "generated_at": datetime.utcnow().isoformat(),
            "download_url": f"/api/reports/{report_id}/download"
        }

    except (ValueError, SQLAlchemyError) as e:
        logger.error(f"Error generating report: {e}")
        if study_id:
            await study_repo.update_study_status(study_id, 'FAILED')
            await orchestration_service.notification_service.send_notification(
                user_id=user_id,
                notification_type=NotificationType.PROCESSING_FAILED,
                data={
                    'study_id': study_id,
                    'filename': 'Report',
                    'error': str(e),
                    'agent': 'report'
                }
            )
        return {
            "status": "failed",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }

if __name__ == "__main__":
    logger.info("Starting worker in standalone mode")
