# database/models/patient.py
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Table, Text, Date, Enum, Index
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import enum
from datetime import date

from ..connection import Base

class GenderEnum(enum.Enum):
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"
    NOT_SPECIFIED = "not_specified"

class Patient(Base):
    """Patient model for storing patient information"""
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)  # If patient has a user account
    medical_record_number = Column(String(50), unique=True, index=True, nullable=False)
    first_name = Column(String(50), nullable=False)
    last_name = Column(String(50), nullable=False)
    date_of_birth = Column(Date, nullable=False)
    gender = Column(Enum(GenderEnum), nullable=False)
    
    # Medical information
    blood_type = Column(String(5), nullable=True)
    allergies = Column(Text, nullable=True)
    medications = Column(Text, nullable=True)
    medical_conditions = Column(Text, nullable=True)
    family_history = Column(Text, nullable=True)

    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    # Relationships
    user = relationship("User", foreign_keys=[user_id])
    contact = relationship("PatientContact", back_populates="patient", uselist=False, cascade="all, delete-orphan")
    studies = relationship("Study", back_populates="patient")
    
    def __repr__(self):
        return f"<Patient {self.medical_record_number}: {self.first_name} {self.last_name}>"
    
    @property
    def age(self):
        """Calculate patient age based on date of birth"""
        today = date.today()
        return today.year - self.date_of_birth.year - (
            (today.month, today.day) < (self.date_of_birth.month, self.date_of_birth.day)
        )
    
    # Add database indexes for better query performance
    __table_args__ = (
        Index('ix_patient_name', 'last_name', 'first_name'),
        Index('ix_patient_dob_gender', 'date_of_birth', 'gender'),
        Index('ix_patient_created_at', 'created_at'),
    )

class PatientContact(Base):
    """Contact information for patients"""
    __tablename__ = "patient_contacts"
    
    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), unique=True, nullable=False)
    
    # Contact information
    phone = Column(String(20), nullable=True)
    email = Column(String(100), nullable=True)
    address_line1 = Column(String(100), nullable=True)
    address_line2 = Column(String(100), nullable=True)
    city = Column(String(50), nullable=True)
    state = Column(String(50), nullable=True)
    postal_code = Column(String(20), nullable=True)
    country = Column(String(50), nullable=True)
    
    # Emergency contact
    emergency_contact_name = Column(String(100), nullable=True)
    emergency_contact_relationship = Column(String(50), nullable=True)
    emergency_contact_phone = Column(String(20), nullable=True)

    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    # Relationships
    patient = relationship("Patient", back_populates="contact")
    
    def __repr__(self):
        return f"<PatientContact for patient_id={self.patient_id}>"