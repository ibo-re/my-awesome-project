from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator, model_validator
from datetime import datetime
from uuid import UUID
from enum import Enum

# Import the InputValidator class
from preprocessing.utils.validation import InputValidator


class MRISequence(str, Enum):
    """MRI sequence types"""
    T1 = "T1"
    T2 = "T2"
    FLAIR = "FLAIR"
    DWI = "DWI"
    ADC = "ADC"
    OTHER = "OTHER"


class MRIData(BaseModel):
    """MRI data model"""
    upload_id: UUID
    patient_id: Optional[str] = None
    study_date: Optional[datetime] = None
    sequence_type: MRISequence = MRISequence.OTHER
    slice_thickness: Optional[float] = None
    dimensions: Optional[List[int]] = None
    matrix_size: Optional[List[int]] = None
    metadata: Optional[Dict[str, Any]] = None

    # Validate that dimensions and matrix_size have appropriate sizes
    @field_validator('dimensions', 'matrix_size')
    def validate_sizes(cls, v, info):
        """Ensure dimensions and matrix_size have valid length"""
        if v is not None:
            # Check if not empty
            if not InputValidator.validate_non_empty(v):
                raise ValueError(f"{info.field_name} cannot be empty")
                
            # Check the length
            if len(v) != 3:
                raise ValueError(f"{info.field_name} must have exactly 3 elements")
                
            # Check if all values are positive
            if not all(InputValidator.validate_range(x, min_val=1, max_val=float('inf')) for x in v):
                raise ValueError(f"{info.field_name} must contain positive values only")
                
        return v

    @field_validator('slice_thickness')
    def validate_slice_thickness(cls, v):
        """Ensure slice_thickness is a positive value"""
        if v is not None:
            if not InputValidator.validate_range(v, min_val=0.0001, max_val=float('inf')):
                raise ValueError("slice_thickness must be greater than 0")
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


class AbnormalityType(str, Enum):
    """Types of abnormalities that can be detected in MRI scans"""
    TUMOR = "tumor"
    STROKE = "stroke"
    HEMORRHAGE = "hemorrhage"
    ATROPHY = "atrophy"
    OTHER = "other"
    NONE = "none"


class Abnormality(BaseModel):
    """Detected abnormality model"""
    type: AbnormalityType
    location: Optional[str] = None
    size_mm: Optional[float] = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    description: Optional[str] = None

    @field_validator('size_mm')
    def validate_size_mm(cls, v):
        """Ensure the size is non-negative if provided"""
        if v is not None:
            if not InputValidator.validate_range(v, min_val=0, max_val=float('inf')):
                raise ValueError("size_mm must be a non-negative value")
        return v
    
    @field_validator('location', 'description')
    def validate_text_fields(cls, v, info):
        """Validate text fields if present"""
        if v is not None and not InputValidator.validate_text_input(v, min_length=1):
            raise ValueError(f"{info.field_name} must be a non-empty string if provided")
        return v
    
    @field_validator('confidence')
    def validate_confidence(cls, v):
        """Validate confidence score"""
        if not InputValidator.validate_range(v, min_val=0.0, max_val=1.0):
            raise ValueError("confidence must be between 0.0 and 1.0")
        return v


class MRIResult(BaseModel):
    """MRI analysis result model"""
    id: UUID
    upload_id: UUID
    mri_data_id: UUID
    processing_date: datetime
    abnormalities: List[Abnormality] = []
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

    class Config:
        from_attributes = True