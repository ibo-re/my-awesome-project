# database/models/eeg.py
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Float, Text, Enum, JSON
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import enum

from ..connection import Base

# Database-agnostic array handling
try:
    from sqlalchemy.dialects.postgresql import ARRAY
except ImportError:
    # Fallback for non-PostgreSQL databases
    ARRAY = lambda x: Text  # Store as JSON string for non-PostgreSQL databases

class RecordingTypeEnum(enum.Enum):
    ROUTINE = "routine"
    AMBULATORY = "ambulatory"
    VIDEO_EEG = "video_eeg"
    INTENSIVE_CARE = "intensive_care"
    SLEEP = "sleep"
    RESEARCH = "research"

class EegRecording(Base):
    """EEG Recording model for storing EEG metadata"""
    __tablename__ = "eeg_recordings"

    id = Column(Integer, primary_key=True, index=True)
    study_id = Column(Integer, ForeignKey("studies.id"), nullable=False)
    recording_uid = Column(String(100), unique=True, index=True, nullable=False)
    
    # Recording metadata
    recording_type = Column(Enum(RecordingTypeEnum), nullable=False)
    device_model = Column(String(100), nullable=True)
    technician = Column(String(100), nullable=True)
    recording_date = Column(DateTime(timezone=True), nullable=True)
    duration = Column(Float, nullable=True)  # Duration in seconds
    
    # Recording settings
    sampling_rate = Column(Float, nullable=True)  # In Hz
    montage_name = Column(String(50), nullable=True)
    reference = Column(String(50), nullable=True)  # Reference channel/type
    filters = Column(JSON, nullable=True)  # Applied filters during recording
    
    # File information
    file_path = Column(String(255), nullable=True)  # Path to EEG file
    file_format = Column(String(50), nullable=True)  # e.g., "EDF", "BrainVision"
    file_size = Column(Integer, nullable=True)      # Size in bytes
    
    # Pre-processing info
    is_preprocessed = Column(Boolean, default=False)
    preprocessing_notes = Column(Text, nullable=True)
    preprocessing_date = Column(DateTime(timezone=True), nullable=True)
    
    # Clinical information
    medication_during_recording = Column(Text, nullable=True)
    patient_state = Column(String(50), nullable=True)  # e.g., "awake", "sleep", "sedated"
    clinical_notes = Column(Text, nullable=True)
    
    # Quality metrics
    data_quality_score = Column(Float, nullable=True)  # 0-1 quality score
    artifact_percentage = Column(Float, nullable=True)  # Percentage of data with artifacts
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    study = relationship("Study", back_populates="eeg_recordings")
    channels = relationship("EegChannel", back_populates="recording", cascade="all, delete-orphan")
    annotations = relationship("EegAnnotation", back_populates="recording", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<EegRecording {self.recording_uid}>"

class EegChannel(Base):
    """EEG Channel model for storing channel metadata"""
    __tablename__ = "eeg_channels"
    
    id = Column(Integer, primary_key=True, index=True)
    recording_id = Column(Integer, ForeignKey("eeg_recordings.id"), nullable=False)
    name = Column(String(50), nullable=False)
    
    # Channel metadata
    type = Column(String(50), nullable=True)  # e.g., "EEG", "ECG", "EOG"
    position = Column(String(50), nullable=True)  # e.g., "F3", "C4", "Pz"
    coordinates_x = Column(Float, nullable=True)
    coordinates_y = Column(Float, nullable=True)
    coordinates_z = Column(Float, nullable=True)
    impedance = Column(Float, nullable=True)  # In kOhm
    
    # Channel properties
    sampling_rate = Column(Float, nullable=True)  # In Hz, if different from recording
    unit = Column(String(20), nullable=True)  # e.g., "uV", "mV"
    low_cutoff = Column(Float, nullable=True)  # Low-pass filter in Hz
    high_cutoff = Column(Float, nullable=True)  # High-pass filter in Hz
    notch = Column(Float, nullable=True)  # Notch filter in Hz
    
    # Quality metrics
    is_bad = Column(Boolean, default=False)
    noise_level = Column(Float, nullable=True)  # Noise level in uV
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    recording = relationship("EegRecording", back_populates="channels")
    
    def __repr__(self):
        return f"<EegChannel {self.name} in recording_id={self.recording_id}>"

class EegAnnotation(Base):
    """EEG Annotation model for storing events and annotations"""
    __tablename__ = "eeg_annotations"
    
    id = Column(Integer, primary_key=True, index=True)
    recording_id = Column(Integer, ForeignKey("eeg_recordings.id"), nullable=False)
    
    # Annotation metadata
    onset = Column(Float, nullable=False)  # Start time in seconds
    duration = Column(Float, nullable=True)  # Duration in seconds, if applicable
    description = Column(String(255), nullable=False)  # Annotation description
    annotation_type = Column(String(50), nullable=True)  # e.g., "spike", "seizure", "artifact"
    
    # For automated annotations
    confidence = Column(Float, nullable=True)  # Confidence score 0-1
    method = Column(String(100), nullable=True)  # Detection method or algorithm
    features = Column(JSON, nullable=True)  # Features extracted from the annotation
    
    # For manual annotations
    annotator_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    
    # Additional metadata
    channels = Column(ARRAY(String) if hasattr(ARRAY, '__call__') else Text, nullable=True)  # Database-agnostic array handling
    notes = Column(Text, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    recording = relationship("EegRecording", back_populates="annotations")
    annotator = relationship("User")
    
    def __repr__(self):
        return f"<EegAnnotation type={self.annotation_type} at {self.onset}s>"