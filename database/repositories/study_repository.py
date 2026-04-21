# database/repositories/study_repository.py
from typing import Optional, List, Dict, Any, Union
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import or_, and_, desc, func, select
from fastapi import HTTPException, status
from datetime import datetime, timedelta
import uuid

from ..models.study import Study, StudyTypeEnum, StudyStatusEnum
from ..models.mri import MriScan
from ..models.eeg import EegRecording, RecordingTypeEnum
from .base import BaseRepository

class StudyRepository(BaseRepository[Study, Any, Any]):
    """
    Repository for Study-related operations
    """
    def __init__(self):
        super().__init__(Study)
    
    async def get_by_uid(self, db: AsyncSession, study_uid: str) -> Optional[Study]:
        """
        Get a study by UID
        """
        result = await db.execute(select(Study).where(Study.study_uid == study_uid))
        return result.scalars().first()
    
    async def get_with_patient(self, db: AsyncSession, study_id: int) -> Optional[Study]:
        """
        Get a study with patient information
        """
        result = await db.execute(
            select(Study).options(joinedload(Study.patient)).where(Study.id == study_id)
        )
        return result.scalars().first()
    
    async def get_with_data(self, db: AsyncSession, study_id: int) -> Optional[Study]:
        """
        Get a study with all related data (patient, MRI scans, EEG recordings)
        """
        result = await db.execute(
            select(Study).options(
                joinedload(Study.patient),
                joinedload(Study.mri_scans),
                joinedload(Study.eeg_recordings)
            ).where(Study.id == study_id)
        )
        return result.scalars().first()
    
    async def get_with_reports(self, db: AsyncSession, study_id: int) -> Optional[Study]:
        """
        Get a study with its reports
        """
        result = await db.execute(
            select(Study).options(joinedload(Study.reports)).where(Study.id == study_id)
        )
        return result.scalars().first()
    
    async def get_complete_study(self, db: AsyncSession, study_id: int) -> Optional[Study]:
        """
        Get a study with all related information
        """
        result = await db.execute(
            select(Study).options(
                joinedload(Study.patient),
                joinedload(Study.mri_scans),
                joinedload(Study.eeg_recordings),
                joinedload(Study.reports),
                joinedload(Study.created_by_user)
            ).where(Study.id == study_id)
        )
        return result.scalars().first()
    
    async def get_patient_studies(
        self, 
        db: AsyncSession, 
        patient_id: int,
        skip: int = 0,
        limit: int = 100
    ) -> List[Study]:
        """
        Get all studies for a patient
        """
        result = await db.execute(
            select(Study).where(Study.patient_id == patient_id)
            .order_by(desc(Study.acquisition_date)).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def search_studies(
        self,
        db: AsyncSession,
        search_term: str,
        skip: int = 0,
        limit: int = 100
    ) -> List[Study]:
        """
        Search studies by UID, description, or modalities
        """
        search_term = f"%{search_term}%"
        result = await db.execute(
            select(Study).where(
                or_(
                    Study.study_uid.ilike(search_term),
                    Study.description.ilike(search_term),
                    Study.modalities.ilike(search_term),
                    Study.diagnosis_description.ilike(search_term)
                )
            ).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def get_studies_by_status(
        self,
        db: AsyncSession,
        status: StudyStatusEnum,
        skip: int = 0,
        limit: int = 100
    ) -> List[Study]:
        """
        Get studies by status
        """
        result = await db.execute(
            select(Study).where(Study.status == status)
            .order_by(desc(Study.updated_at)).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def get_studies_by_type(
        self,
        db: AsyncSession,
        study_type: StudyTypeEnum,
        skip: int = 0,
        limit: int = 100
    ) -> List[Study]:
        """
        Get studies by type
        """
        result = await db.execute(
            select(Study).where(Study.study_type == study_type)
            .order_by(desc(Study.updated_at)).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def get_recent_studies(
        self,
        db: AsyncSession,
        days: int = 7,
        skip: int = 0,
        limit: int = 100
    ) -> List[Study]:
        """
        Get studies created within the last X days
        """
        cutoff_date = datetime.now() - timedelta(days=days)
        result = await db.execute(
            select(Study).where(Study.created_at >= cutoff_date)
            .order_by(desc(Study.created_at)).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def update_study_status(
        self,
        db: AsyncSession,
        *,
        study_id: int,
        status: StudyStatusEnum,
        notes: Optional[str] = None
    ) -> Study:
        """
        Update a study's status
        """
        try:
            study = await self.get(db, study_id)
            if not study:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Study not found"
                )
            
            study.status = status
            if notes:
                # Append to existing notes if any
                if study.notes:
                    study.notes = f"{study.notes}\n\n{datetime.now().isoformat()}: {notes}"
                else:
                    study.notes = f"{datetime.now().isoformat()}: {notes}"
            
            # Update status-specific timestamps
            if status == StudyStatusEnum.IN_PROGRESS:
                study.processing_started = datetime.now()
            elif status == StudyStatusEnum.COMPLETED:
                study.processing_completed = datetime.now()
                study.completion_date = datetime.now()
                study.processing_required = False
            
            db.add(study)
            await db.commit()
            await db.refresh(study)
            return study
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )
    
    async def mark_processing_error(
        self,
        db: AsyncSession,
        *,
        study_id: int,
        error_message: str
    ) -> Study:
        """
        Mark a study as having a processing error
        """
        try:
            study = await self.get(db, study_id)
            if not study:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Study not found"
                )
            
            study.processing_error = error_message
            db.add(study)
            await db.commit()
            await db.refresh(study)
            return study
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )
    
    async def get_study_statistics(self, db: AsyncSession) -> Dict[str, Any]:
        """
        Get statistical information about studies
        """
        total_studies_result = await db.execute(select(func.count(Study.id)))
        total_studies = total_studies_result.scalar()
        
        # Status breakdown
        status_counts_result = await db.execute(
            select(Study.status, func.count(Study.id)).group_by(Study.status)
        )
        status_counts = status_counts_result.all()
        status_stats = {status.value: count for status, count in status_counts}
        
        # Type breakdown
        type_counts_result = await db.execute(
            select(Study.study_type, func.count(Study.id)).group_by(Study.study_type)
        )
        type_counts = type_counts_result.all()
        type_stats = {study_type.value: count for study_type, count in type_counts}
        
        # Modality counts
        mri_count_result = await db.execute(select(func.count(MriScan.id)))
        mri_count = mri_count_result.scalar()
        eeg_count_result = await db.execute(select(func.count(EegRecording.id)))
        eeg_count = eeg_count_result.scalar()
        
        # Studies per month (last 6 months)
        six_months_ago = datetime.now() - timedelta(days=180)
        monthly_counts_result = await db.execute(
            select(
                func.date_trunc('month', Study.created_at).label('month'),
                func.count(Study.id)
            ).where(Study.created_at >= six_months_ago).group_by('month').order_by('month')
        )
        monthly_counts = monthly_counts_result.all()
        monthly_stats = {month.strftime('%Y-%m'): count for month, count in monthly_counts}
        
        return {
            "total_studies": total_studies,
            "status_distribution": status_stats,
            "type_distribution": type_stats,
            "modality_counts": {
                "mri": mri_count,
                "eeg": eeg_count
            },
            "monthly_studies": monthly_stats
        }
    
    async def get_studies_requiring_processing(
        self,
        db: AsyncSession,
        skip: int = 0,
        limit: int = 100
    ) -> List[Study]:
        """
        Get studies that require processing
        """
        result = await db.execute(
            select(Study).where(
                Study.processing_required == True,
                Study.processing_error.is_(None)  # No processing errors
            ).order_by(Study.created_at).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def get_study_by_file_id(self, db: AsyncSession, file_uid: str) -> Optional[Study]:
        """
        Get a study associated with a file (MRI or EEG) by scan_uid or recording_uid
        """
        # Check MriScan
        mri_result = await db.execute(
            select(MriScan).options(joinedload(MriScan.study)).where(MriScan.scan_uid == file_uid)
        )
        mri_scan = mri_result.scalars().first()
        if mri_scan and mri_scan.study:
            return mri_scan.study
        
        # Check EegRecording
        eeg_result = await db.execute(
            select(EegRecording).options(joinedload(EegRecording.study)).where(EegRecording.recording_uid == file_uid)
        )
        eeg_recording = eeg_result.scalars().first()
        if eeg_recording and eeg_recording.study:
            return eeg_recording.study
        
        return None
    
    async def get_file_info(self, db: AsyncSession, file_uid: str) -> Optional[Dict[str, Any]]:
        """
        Get file metadata (patient_id, study_id, file_type) by scan_uid or recording_uid
        """
        # Check MriScan
        mri_result = await db.execute(
            select(MriScan).options(joinedload(MriScan.study)).where(MriScan.scan_uid == file_uid)
        )
        mri_scan = mri_result.scalars().first()
        if mri_scan and mri_scan.study:
            return {
                "patient_id": mri_scan.study.patient_id,
                "study_id": mri_scan.study_id,
                "file_type": "mri"
            }
        
        # Check EegRecording
        eeg_result = await db.execute(
            select(EegRecording).options(joinedload(EegRecording.study)).where(EegRecording.recording_uid == file_uid)
        )
        eeg_recording = eeg_result.scalars().first()
        if eeg_recording and eeg_recording.study:
            return {
                "patient_id": eeg_recording.study.patient_id,
                "study_id": eeg_recording.study_id,
                "file_type": "eeg"
            }
        
        return None
    
    async def create_file_metadata(
        self,
        db: AsyncSession,
        *,
        file_uid: str,
        file_type: str,
        patient_id: str,
        study_id: Optional[str] = None,
        description: Optional[str] = None,
        uploaded_by: Optional[int] = None
    ) -> Union[MriScan, EegRecording]:
        """
        Create file metadata for an uploaded file (MRI or EEG)
        """
        try:
            # Validate patient exists
            from .patient_repository import PatientRepository
            patient_repo = PatientRepository()
            patient = await patient_repo.get(db, int(patient_id))
            if not patient:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Patient with id {patient_id} not found"
                )
            
            # Validate study exists if provided
            if study_id:
                study = await self.get(db, int(study_id))
                if not study:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Study with id {study_id} not found"
                    )
                if study.patient_id != int(patient_id):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Study does not belong to the specified patient"
                    )
            
            if file_type.lower() == "mri":
                file_metadata = MriScan(
                    scan_uid=file_uid,
                    study_id=study_id,
                    preprocessing_notes=description,  # Store description in preprocessing_notes
                    created_at=datetime.now(),
                    updated_at=datetime.now()
                )
            elif file_type.lower() == "eeg":
                file_metadata = EegRecording(
                    recording_uid=file_uid,
                    study_id=study_id,
                    recording_type=RecordingTypeEnum.ROUTINE,  # Default recording type
                    preprocessing_notes=description,  # Store description in preprocessing_notes
                    created_at=datetime.now(),
                    updated_at=datetime.now()
                )
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid file_type: {file_type}. Must be 'mri' or 'eeg'."
                )
            
            db.add(file_metadata)
            await db.commit()
            await db.refresh(file_metadata)
            return file_metadata
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )
    
    async def get_processing_job(self, db: AsyncSession, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get processing job metadata by job_id (placeholder)
        """
        # Job metadata is stored in OrchestrationService caches, not the database.
        # Replace with actual implementation if jobs are persisted in a Job model.
        return None
    
    async def add_file_to_study(self, db: AsyncSession, study_id: str, file_data: Dict[str, Any]) -> Union[MriScan, EegRecording]:
        """
        Add a file to an existing study
        """
        try:
            file_metadata = await self.create_file_metadata(
                db=db,
                file_uid=file_data["id"],
                file_type=file_data["file_type"],
                patient_id=str(file_data["study"].patient_id) if file_data.get("study") else file_data["patient_id"],
                study_id=study_id,
                description=file_data.get("description"),
                uploaded_by=file_data.get("uploaded_by")
            )
            return file_metadata
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )
    
    async def create(self, db: AsyncSession, obj_in: Dict[str, Any]) -> Study:
        """
        Create a new study
        """
        try:
            study_data = {
                "study_uid": obj_in.get("study_uid", str(uuid.uuid4())),
                "patient_id": int(obj_in["patient_id"]),
                "created_by": obj_in["created_by"],
                "description": obj_in.get("description"),
                "study_type": obj_in.get("study_type", StudyTypeEnum.DIAGNOSTIC),  # Default to diagnostic
                "status": StudyStatusEnum.SCHEDULED,     # Default to scheduled
                "created_at": datetime.now(),
                "updated_at": datetime.now()
            }
            study = Study(**study_data)
            db.add(study)
            await db.commit()
            await db.refresh(study)
            return study
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )