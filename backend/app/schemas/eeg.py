from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator, model_validator
from datetime import datetime
from uuid import UUID
from enum import Enum

# Import the InputValidator class
from preprocessing.utils.validation import InputValidator


class EEGType(str, Enum):
    """EEG recording types"""
    RESTING = "resting"
    SLEEP = "sleep"
    AMBULATORY = "ambulatory"
    INTENSIVE = "intensive"
    OTHER = "other"


class EEGData(BaseModel):
    """EEG data model"""
    upload_id: UUID
    patient_id: Optional[str] = None
    recording_date: Optional[datetime] = None
    eeg_type: EEGType = EEGType.OTHER
    duration_seconds: Optional[int] = None
    channel_count: Optional[int] = None
    sampling_rate: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None

    @field_validator("duration_seconds")
    def validate_duration(cls, v):
        """Ensure duration_seconds is positive"""
        if v is not None:
            if not InputValidator.validate_range(v, min_val=1, max_val=float('inf')):
                raise ValueError("duration_seconds must be a positive integer")
        return v
    
    @field_validator("channel_count", "sampling_rate")
    def validate_positive_integers(cls, v, info):
        """Ensure values are positive integers"""
        if v is not None:
            if not InputValidator.validate_range(v, min_val=1, max_val=float('inf')):
                raise ValueError(f"{info.field_name} must be a positive integer")
        return v
    
    @field_validator('patient_id')
    def validate_patient_id(cls, v):
        """Validate patient ID format"""
        if v is not None and not InputValidator.validate_text_input(v, min_length=1):
            raise ValueError("patient_id must be a non-empty string")
        return v
    
    @model_validator(mode='before')
    def validate_metadata(cls, values):
        """Validate metadata if present"""
        metadata = values.get('metadata')
        if metadata is not None:
            if not InputValidator.validate_non_empty(metadata):
                raise ValueError("metadata cannot be empty if provided")
        return values

    class Config:
        from_attributes = True


class WavePattern(str, Enum):
    """Types of EEG wave patterns"""
    ALPHA = "alpha"
    BETA = "beta"
    DELTA = "delta"
    THETA = "theta"
    GAMMA = "gamma"
    SPIKE = "spike"
    SEIZURE = "seizure"
    OTHER = "other"


class EEGAnomaly(BaseModel):
    """Detected EEG anomaly model"""
    type: WavePattern
    start_time: float  # seconds from recording start
    end_time: float  # seconds from recording start
    channels: List[str]
    intensity: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    description: Optional[str] = None

    @field_validator("start_time", "end_time")
    def validate_times(cls, v, info):
        """Ensure timestamps are valid"""
        if not InputValidator.validate_range(v, min_val=0, max_val=float('inf')):
            raise ValueError(f"{info.field_name} must be a non-negative value")
            
        # Ensure that end_time is greater than start_time
        if info.field_name == "end_time" and info.data.get("start_time") and v <= info.data["start_time"]:
            raise ValueError("end_time must be greater than start_time")
        return v
    
    @field_validator("channels")
    def validate_channels(cls, v):
        """Validate channel list"""
        if not InputValidator.validate_non_empty(v):
            raise ValueError("channels list cannot be empty")
            
        # Validate each channel name
        if not all(InputValidator.validate_text_input(ch) for ch in v):
            raise ValueError("all channel names must be non-empty strings")
        return v
    
    @field_validator("intensity", "confidence")
    def validate_scores(cls, v, info):
        """Validate scores are in valid range"""
        if not InputValidator.validate_range(v, min_val=0.0, max_val=1.0):
            raise ValueError(f"{info.field_name} must be between 0.0 and 1.0")
        return v
    
    @field_validator('description')
    def validate_description(cls, v):
        """Validate description if present"""
        if v is not None and not InputValidator.validate_text_input(v, min_length=1):
            raise ValueError("description must be a non-empty string if provided")
        return v


class EEGResult(BaseModel):
    """EEG analysis result model"""
    id: UUID
    upload_id: UUID
    eeg_data_id: UUID
    processing_date: datetime
    anomalies: List[EEGAnomaly] = []
    dominant_frequencies: Dict[str, float] = {}  # channel -> frequency
    overall_assessment: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    processing_time_seconds: float

    @field_validator('overall_assessment')
    def validate_assessment(cls, v):
        """Validate overall assessment text"""
        if not InputValidator.validate_text_input(v, min_length=5):
            raise ValueError("overall_assessment must be a meaningful string (min 5 characters)")
        return v
    
    @field_validator('confidence_score')
    def validate_confidence(cls, v):
        """Validate confidence score"""
        if not InputValidator.validate_range(v, min_val=0.0, max_val=1.0):
            raise ValueError("confidence_score must be between 0.0 and 1.0")
        return v
    
    @field_validator('processing_time_seconds')
    def validate_processing_time(cls, v):
        """Validate processing time"""
        if not InputValidator.validate_range(v, min_val=0.0, max_val=float('inf')):
            raise ValueError("processing_time_seconds must be a positive value")
        return v
    
    @field_validator('dominant_frequencies')
    def validate_frequencies(cls, v):
        """Validate frequency dictionary"""
        if not InputValidator.validate_non_empty(v):
            return v  # Allow empty dict
            
        # Check channel names
        for channel, freq in v.items():
            if not InputValidator.validate_text_input(channel):
                raise ValueError("channel names must be non-empty strings")
                
            # Check frequency values
            if not InputValidator.validate_range(freq, min_val=0.0, max_val=float('inf')):
                raise ValueError(f"frequency for channel {channel} must be a non-negative value")
        
        return v

    class Config:
        from_attributes = True