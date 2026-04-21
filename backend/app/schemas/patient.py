from typing import Optional
from datetime import date, datetime
from pydantic import BaseModel, Field, field_validator
from database.models.patient import GenderEnum


# PatientContact schemas
class PatientContactBase(BaseModel):
    phone: Optional[str] = None
    email: Optional[str] = None
    address_line1: Optional[str] = None
    address_line2: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    postal_code: Optional[str] = None
    country: Optional[str] = None
    emergency_contact_name: Optional[str] = None
    emergency_contact_relationship: Optional[str] = None
    emergency_contact_phone: Optional[str] = None


class PatientContactCreate(PatientContactBase):
    pass


class PatientContactUpdate(PatientContactBase):
    pass


class PatientContact(PatientContactBase):
    id: int
    patient_id: int
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


# Patient schemas
class PatientBase(BaseModel):
    medical_record_number: str = Field(..., min_length=1, max_length=50)
    first_name: str = Field(..., min_length=1, max_length=50)
    last_name: str = Field(..., min_length=1, max_length=50)
    date_of_birth: date
    gender: GenderEnum
    blood_type: Optional[str] = Field(None, max_length=5)
    allergies: Optional[str] = None
    medications: Optional[str] = None
    medical_conditions: Optional[str] = None
    family_history: Optional[str] = None


class PatientCreate(PatientBase):
    user_id: Optional[int] = None
    contact: Optional[PatientContactCreate] = None


class PatientUpdate(BaseModel):
    medical_record_number: Optional[str] = Field(None, min_length=1, max_length=50)
    first_name: Optional[str] = Field(None, min_length=1, max_length=50)
    last_name: Optional[str] = Field(None, min_length=1, max_length=50)
    date_of_birth: Optional[date] = None
    gender: Optional[GenderEnum] = None
    blood_type: Optional[str] = Field(None, max_length=5)
    allergies: Optional[str] = None
    medications: Optional[str] = None
    medical_conditions: Optional[str] = None
    family_history: Optional[str] = None
    user_id: Optional[int] = None
    contact: Optional[PatientContactUpdate] = None


class Patient(PatientBase):
    id: int
    user_id: Optional[int] = None
    age: int
    created_at: datetime
    updated_at: Optional[datetime] = None
    contact: Optional[PatientContact] = None

    model_config = {"from_attributes": True}


class PatientList(BaseModel):
    """Simplified patient schema for list views"""
    id: int
    medical_record_number: str
    first_name: str
    last_name: str
    date_of_birth: date
    gender: GenderEnum
    age: int
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = {"from_attributes": True}
