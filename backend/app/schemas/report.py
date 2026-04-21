from typing import Optional, List, Dict, Any
from pydantic import BaseModel, field_validator
from datetime import datetime
from uuid import UUID
from enum import Enum


class ReportType(str, Enum):
    """Types of reports"""
    MRI = "mri"
    EEG = "eeg"
    COMBINED = "combined"


class ReportStatus(str, Enum):
    """Status of a report"""
    DRAFT = "draft"
    GENERATED = "generated"
    REVIEWED = "reviewed"
    FINALIZED = "finalized"


class ReportBase(BaseModel):
    """Base report model with common attributes"""
    title: str
    description: Optional[str] = None
    report_type: ReportType
    patient_id: Optional[str] = None

    @field_validator('title')
    def validate_title(cls, v):
        """Ensure the title is not empty"""
        if not v:
            raise ValueError('Title cannot be empty')
        return v

    class Config:
        from_attributes = True


class ReportCreate(ReportBase):
    """Report creation model"""
    user_id: UUID
    upload_ids: List[UUID]
    mri_result_ids: Optional[List[UUID]] = None
    eeg_result_ids: Optional[List[UUID]] = None

    @field_validator('upload_ids', 'mri_result_ids', 'eeg_result_ids')
    def validate_ids(cls, v):
        """Ensure that all IDs in the list are valid UUIDs"""
        if v is not None:
            for item in v:
                if not isinstance(item, UUID):
                    raise ValueError("All IDs must be valid UUIDs")
        return v


class ReportInDB(ReportBase):
    """Report model as stored in the database"""
    id: UUID
    user_id: UUID
    created_at: datetime
    updated_at: Optional[datetime] = None
    status: ReportStatus = ReportStatus.DRAFT
    upload_ids: List[UUID]
    mri_result_ids: Optional[List[UUID]] = None
    eeg_result_ids: Optional[List[UUID]] = None
    content: Optional[Dict[str, Any]] = None

    @field_validator('status')
    def validate_status(cls, v):
        """Ensure that status is one of the allowed values"""
        if v not in ReportStatus.__members__:
            raise ValueError(f"Invalid status: {v}")
        return v

    class Config:
        from_attributes = True


class Report(ReportInDB):
    """Report model returned to clients"""
    download_url: Optional[str] = None

    class Config:
        from_attributes = True
