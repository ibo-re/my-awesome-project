# database/models/report.py
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Float, Text, Enum, JSON, Index
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import enum

from ..connection import Base

class ReportTypeEnum(enum.Enum):
    DIAGNOSTIC = "diagnostic"
    RESEARCH = "research"
    FOLLOW_UP = "follow_up"
    SUMMARY = "summary"
    PRELIMINARY = "preliminary"
    AI_GENERATED = "ai_generated"

class ReportStatusEnum(enum.Enum):
    DRAFT = "draft"
    IN_REVIEW = "in_review"
    APPROVED = "approved"
    FINALIZED = "finalized"
    REJECTED = "rejected"
    ARCHIVED = "archived"

class Report(Base):
    """Report model for storing clinical reports"""
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True)
    study_id = Column(Integer, ForeignKey("studies.id"), nullable=False)
    report_uid = Column(String(100), unique=True, index=True, nullable=False)
    
    # Report metadata
    title = Column(String(255), nullable=False)
    report_type = Column(Enum(ReportTypeEnum), nullable=False)
    status = Column(Enum(ReportStatusEnum), default=ReportStatusEnum.DRAFT, nullable=False)
    
    # Report content
    content = Column(Text, nullable=True)
    findings = Column(Text, nullable=True)
    impression = Column(Text, nullable=True)
    recommendations = Column(Text, nullable=True)
    
    # Additional data
    ai_analysis = Column(JSON, nullable=True)  # AI-generated analysis results
    metrics = Column(JSON, nullable=True)      # Quantitative metrics or measurements
    
    # File references
    pdf_path = Column(String(255), nullable=True)
    html_path = Column(String(255), nullable=True)
    
    # Authoring information
    created_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    updated_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    
    # Approval workflow
    reviewer_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    reviewed_at = Column(DateTime(timezone=True), nullable=True)
    review_comments = Column(Text, nullable=True)
    
    # Versioning
    version = Column(Integer, default=1, nullable=False)
    previous_version_id = Column(Integer, ForeignKey("reports.id"), nullable=True)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    finalized_at = Column(DateTime(timezone=True), nullable=True)
    
    # Relationships
    study = relationship("Study", back_populates="reports")
    created_by_user = relationship("User", foreign_keys=[created_by], back_populates="reports_created")
    updated_by_user = relationship("User", foreign_keys=[updated_by], back_populates="reports_updated")
    reviewer = relationship("User", foreign_keys=[reviewer_id])
    previous_version = relationship("Report", remote_side=[id], uselist=False)
    next_versions = relationship("Report", foreign_keys=[previous_version_id], back_populates="previous_version")
    
    def __repr__(self):
        return f"<Report {self.report_uid}: {self.title}>"
    
    # Add database indexes for better query performance
    __table_args__ = (
        Index('ix_report_study_status', 'study_id', 'status'),
        Index('ix_report_type_status', 'report_type', 'status'),
        Index('ix_report_created_by_date', 'created_by', 'created_at'),
        Index('ix_report_updated_at', 'updated_at'),
    )

class ReportType(Base):
    """Additional metadata for report types"""
    __tablename__ = "report_types"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(Enum(ReportTypeEnum), unique=True, nullable=False)
    description = Column(Text, nullable=True)
    template = Column(Text, nullable=True)  # HTML/Markdown template for this report type
    required_sections = Column(JSON, nullable=True)  # Required sections for this report type
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    def __repr__(self):
        return f"<ReportType {self.name}>"

class ReportStatus(Base):
    """Additional metadata for report statuses"""
    __tablename__ = "report_statuses"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(Enum(ReportStatusEnum), unique=True, nullable=False)
    description = Column(Text, nullable=True)
    is_active = Column(Boolean, default=True)
    display_order = Column(Integer, default=0)
    
    # Workflow configuration
    requires_review = Column(Boolean, default=False)
    is_editable = Column(Boolean, default=True)
    is_visible_to_patient = Column(Boolean, default=False)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    def __repr__(self):
        return f"<ReportStatus {self.name}>"