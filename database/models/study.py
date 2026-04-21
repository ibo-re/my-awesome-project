# database/models/study.py
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Table, Text, Enum, Float, Index
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import enum

from ..connection import Base

class StudyTypeEnum(enum.Enum):
    DIAGNOSTIC = "diagnostic"
    RESEARCH = "research"
    FOLLOW_UP = "follow_up"
    BASELINE = "baseline"
    SCREENING = "screening"

class StudyStatusEnum(enum.Enum):
    SCHEDULED = "scheduled"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    ANALYZED = "analyzed"
    REPORTED = "reported"
    CANCELLED = "cancelled"

class Study(Base):
    """Study model for organizing patient studies"""
    __tablename__ = "studies"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False)
    study_uid = Column(String(100), unique=True, index=True, nullable=False)
    description = Column(Text, nullable=True)
    study_type = Column(Enum(StudyTypeEnum), nullable=False)
    status = Column(Enum(StudyStatusEnum), default=StudyStatusEnum.SCHEDULED, nullable=False)
    
    # Study dates
    scheduled_date = Column(DateTime(timezone=True), nullable=True)
    acquisition_date = Column(DateTime(timezone=True), nullable=True)
    completion_date = Column(DateTime(timezone=True), nullable=True)
    
    # Study details
    referring_physician = Column(String(100), nullable=True)
    modalities = Column(String(100), nullable=True)  # Comma-separated list of modalities
    diagnosis_code = Column(String(20), nullable=True)
    diagnosis_description = Column(Text, nullable=True)
    notes = Column(Text, nullable=True)
    
    # Access control
    is_public = Column(Boolean, default=False)
    anonymized = Column(Boolean, default=False)
    
    # Processing flags
    processing_required = Column(Boolean, default=True)
    processing_started = Column(DateTime(timezone=True), nullable=True)
    processing_completed = Column(DateTime(timezone=True), nullable=True)
    processing_error = Column(Text, nullable=True)
    
    # Tracking
    created_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    patient = relationship("Patient", back_populates="studies")
    created_by_user = relationship("User", foreign_keys=[created_by], back_populates="studies_created")
    mri_scans = relationship("MriScan", back_populates="study")
    eeg_recordings = relationship("EegRecording", back_populates="study")
    reports = relationship("Report", back_populates="study")
    notifications = relationship("NotificationModel", back_populates="study")  # Added missing relationship
    
    def __repr__(self):
        return f"<Study {self.study_uid} - {self.study_type.value}>"
    
    # Add database indexes for better query performance
    __table_args__ = (
        Index('ix_study_patient_status', 'patient_id', 'status'),
        Index('ix_study_type_status', 'study_type', 'status'),
        Index('ix_study_created_at', 'created_at'),
        Index('ix_study_acquisition_date', 'acquisition_date'),
    )

class StudyType(Base):
    """Additional metadata for study types"""
    __tablename__ = "study_types"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(Enum(StudyTypeEnum), unique=True, nullable=False)
    description = Column(Text, nullable=True)
    default_protocol = Column(Text, nullable=True)
    required_modalities = Column(String(255), nullable=True)  # Comma-separated list of required modalities
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    def __repr__(self):
        return f"<StudyType {self.name}>"

class StudyStatus(Base):
    """Additional metadata for study statuses"""
    __tablename__ = "study_statuses"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(Enum(StudyStatusEnum), unique=True, nullable=False)
    description = Column(Text, nullable=True)
    is_active = Column(Boolean, default=True)
    display_order = Column(Integer, default=0)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    def __repr__(self):
        return f"<StudyStatus {self.name}>"