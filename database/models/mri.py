# database/models/mri.py
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Float, Text, Enum, JSON
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import enum

from ..connection import Base

class SequenceTypeEnum(enum.Enum):
    T1 = "t1"
    T2 = "t2"
    FLAIR = "flair"
    DWI = "dwi"
    DTI = "dti"
    BOLD = "bold"
    SWI = "swi"
    OTHER = "other"

class MriScan(Base):
    """MRI Scan model for storing scan metadata"""
    __tablename__ = "mri_scans"

    id = Column(Integer, primary_key=True, index=True)
    study_id = Column(Integer, ForeignKey("studies.id"), nullable=False)
    scan_uid = Column(String(100), unique=True, index=True, nullable=False)
    
    # Scan metadata
    manufacturer = Column(String(100), nullable=True)
    model = Column(String(100), nullable=True)
    field_strength = Column(Float, nullable=True)  # In Tesla
    patient_position = Column(String(50), nullable=True)
    acquisition_date = Column(DateTime(timezone=True), nullable=True)
    
    # File references
    dicom_path = Column(String(255), nullable=True)  # Path to DICOM files
    nifti_path = Column(String(255), nullable=True)  # Path to NIfTI files
    
    # Scan parameters
    num_slices = Column(Integer, nullable=True)
    matrix_size = Column(String(50), nullable=True)  # e.g., "256x256x180"
    voxel_dimensions = Column(String(50), nullable=True)  # e.g., "1x1x1" in mm
    
    # Pre-processing info
    is_preprocessed = Column(Boolean, default=False)
    preprocessing_notes = Column(Text, nullable=True)
    preprocessing_date = Column(DateTime(timezone=True), nullable=True)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    study = relationship("Study", back_populates="mri_scans")
    sequences = relationship("MriSequence", back_populates="mri_scan", cascade="all, delete-orphan")
    segmentations = relationship("MriSegmentation", back_populates="mri_scan", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<MriScan {self.scan_uid}>"

class MriSequence(Base):
    """MRI Sequence model for different scan types within an MRI"""
    __tablename__ = "mri_sequences"
    
    id = Column(Integer, primary_key=True, index=True)
    mri_scan_id = Column(Integer, ForeignKey("mri_scans.id"), nullable=False)
    sequence_uid = Column(String(100), unique=True, index=True, nullable=False)
    sequence_type = Column(Enum(SequenceTypeEnum), nullable=False)
    
    # Sequence metadata
    series_number = Column(Integer, nullable=True)
    description = Column(String(255), nullable=True)
    
    # Sequence parameters
    repetition_time = Column(Float, nullable=True)  # TR in ms
    echo_time = Column(Float, nullable=True)        # TE in ms
    inversion_time = Column(Float, nullable=True)   # TI in ms
    flip_angle = Column(Float, nullable=True)       # In degrees
    
    # File references
    file_path = Column(String(255), nullable=True)
    
    # Quality metrics
    snr = Column(Float, nullable=True)  # Signal-to-noise ratio
    motion_score = Column(Float, nullable=True)  # Motion artifact score (0-1)
    quality_notes = Column(Text, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    mri_scan = relationship("MriScan", back_populates="sequences")
    
    def __repr__(self):
        return f"<MriSequence {self.sequence_type.value}: {self.sequence_uid}>"

class MriSegmentation(Base):
    """MRI Segmentation model for storing segmentation results"""
    __tablename__ = "mri_segmentations"
    
    id = Column(Integer, primary_key=True, index=True)
    mri_scan_id = Column(Integer, ForeignKey("mri_scans.id"), nullable=False)
    segmentation_uid = Column(String(100), unique=True, index=True, nullable=False)
    
    # Segmentation details
    method = Column(String(100), nullable=False)  # e.g., "3D U-Net", "FreeSurfer"
    version = Column(String(50), nullable=True)    # Version of the segmentation tool
    description = Column(Text, nullable=True)
    
    # Segmentation data
    file_path = Column(String(255), nullable=True)  # Path to segmentation file
    label_map = Column(JSON, nullable=True)  # JSON mapping of labels to anatomical structures
    
    # Segmentation metrics
    total_volume = Column(Float, nullable=True)  # Total brain volume in mm³
    segmented_volumes = Column(JSON, nullable=True)  # JSON mapping of structure volumes
    
    # Quality assessment
    quality_score = Column(Float, nullable=True)  # 0-1 segmentation quality score
    reviewed_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    review_date = Column(DateTime(timezone=True), nullable=True)
    review_notes = Column(Text, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    mri_scan = relationship("MriScan", back_populates="segmentations")
    reviewed_by_user = relationship("User")
    
    def __repr__(self):
        return f"<MriSegmentation {self.segmentation_uid}>"