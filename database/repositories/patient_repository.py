# database/repositories/patient_repository.py
from typing import Optional, List, Dict, Any, Union, Tuple
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import or_, and_, func, select
from fastapi import HTTPException, status
from datetime import date

from ..models.patient import Patient, PatientContact, GenderEnum
from .base import BaseRepository

class PatientRepository(BaseRepository[Patient, Any, Any]):
    """
    Repository for Patient-related operations
    """
    def __init__(self):
        super().__init__(Patient)
    
    async def get_by_mrn(self, db: AsyncSession, medical_record_number: str) -> Optional[Patient]:
        """
        Get a patient by medical record number
        """
        result = await db.execute(select(Patient).where(Patient.medical_record_number == medical_record_number))
        return result.scalars().first()
    
    async def get_with_contact(self, db: AsyncSession, patient_id: int) -> Optional[Patient]:
        """
        Get a patient with contact information
        """
        result = await db.execute(
            select(Patient).options(joinedload(Patient.contact)).where(Patient.id == patient_id)
        )
        return result.scalars().first()
    
    async def get_with_studies(self, db: AsyncSession, patient_id: int) -> Optional[Patient]:
        """
        Get a patient with their studies
        """
        result = await db.execute(
            select(Patient).options(joinedload(Patient.studies)).where(Patient.id == patient_id)
        )
        return result.scalars().first()
    
    async def get_complete_patient(self, db: AsyncSession, patient_id: int) -> Optional[Patient]:
        """
        Get a patient with all related information
        """
        result = await db.execute(
            select(Patient).options(
                joinedload(Patient.contact),
                joinedload(Patient.studies),
                joinedload(Patient.user)
            ).where(Patient.id == patient_id)
        )
        return result.scalars().first()
    
    async def search_patients(
        self, 
        db: AsyncSession, 
        search_term: str, 
        skip: int = 0, 
        limit: int = 100
    ) -> List[Patient]:
        """
        Search patients by name, MRN, or DOB
        """
        search_term = f"%{search_term}%"
        search_date = None
        
        # Try to parse date if in YYYY-MM-DD format
        try:
            search_date = date.fromisoformat(search_term.strip("%"))
        except (ValueError, TypeError):
            search_date = None
        
        query = select(Patient).where(
            or_(
                Patient.first_name.ilike(search_term),
                Patient.last_name.ilike(search_term),
                Patient.medical_record_number.ilike(search_term),
                and_(search_date is not None, Patient.date_of_birth == search_date)
            )
        )
        
        result = await db.execute(query.offset(skip).limit(limit))
        return result.scalars().all()
    
    async def create_patient_with_contact(
        self, 
        db: AsyncSession, 
        *, 
        patient_data: Dict[str, Any], 
        contact_data: Optional[Dict[str, Any]] = None
    ) -> Patient:
        """
        Create a new patient with optional contact information
        """
        try:
            # Create patient
            db_patient = Patient(**patient_data)
            db.add(db_patient)
            await db.flush()
            
            # Create contact if provided
            if contact_data:
                db_contact = PatientContact(patient_id=db_patient.id, **contact_data)
                db.add(db_contact)
            
            await db.commit()
            await db.refresh(db_patient)
            return db_patient
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )
    
    async def update_patient_with_contact(
        self,
        db: AsyncSession,
        *,
        patient_id: int,
        patient_data: Dict[str, Any],
        contact_data: Optional[Dict[str, Any]] = None
    ) -> Patient:
        """
        Update a patient and their contact information
        """
        try:
            # Get patient with contact
            db_patient = await self.get_with_contact(db, patient_id)
            if not db_patient:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Patient not found"
                )
            
            # Update patient fields
            for field, value in patient_data.items():
                if hasattr(db_patient, field):
                    setattr(db_patient, field, value)
            db.add(db_patient)
            
            # Update or create contact if provided
            if contact_data:
                if db_patient.contact:
                    # Update existing contact
                    for field, value in contact_data.items():
                        if hasattr(db_patient.contact, field):
                            setattr(db_patient.contact, field, value)
                    db.add(db_patient.contact)
                else:
                    # Create new contact
                    db_contact = PatientContact(patient_id=patient_id, **contact_data)
                    db.add(db_contact)
            
            await db.commit()
            await db.refresh(db_patient)
            return db_patient
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )
    
    async def get_patient_statistics(self, db: AsyncSession) -> Dict[str, Any]:
        """
        Get statistical information about patients
        """
        total_patients_result = await db.execute(select(func.count(Patient.id)))
        total_patients = total_patients_result.scalar()
        
        # Gender breakdown
        gender_counts_result = await db.execute(
            select(Patient.gender, func.count(Patient.id)).group_by(Patient.gender)
        )
        gender_counts = gender_counts_result.all()
        gender_stats = {gender.value: count for gender, count in gender_counts}
        
        # Age groups (0-17, 18-35, 36-50, 51-65, 66+)
        today = date.today()
        
        def age_case(dob):
            age = func.extract('year', func.age(today, dob))
            return func.case(
                [(age < 18, "0-17"),
                 (age.between(18, 35), "18-35"),
                 (age.between(36, 50), "36-50"),
                 (age.between(51, 65), "51-65")],
                else_="66+"
            )
        
        age_counts_result = await db.execute(
            select(age_case(Patient.date_of_birth).label("age_group"), func.count(Patient.id))
            .group_by("age_group")
        )
        age_counts = age_counts_result.all()
        age_stats = {age_group: count for age_group, count in age_counts}
        
        return {
            "total_patients": total_patients,
            "gender_distribution": gender_stats,
            "age_distribution": age_stats
        }
    
    async def get_patients_by_filters(
        self,
        db: AsyncSession,
        *,
        gender: Optional[GenderEnum] = None,
        min_age: Optional[int] = None,
        max_age: Optional[int] = None,
        skip: int = 0,
        limit: int = 100
    ) -> List[Patient]:
        """
        Get patients filtered by gender and age range
        """
        query = select(Patient)
        
        if gender:
            query = query.where(Patient.gender == gender)
        
        today = date.today()
        
        if min_age is not None:
            # Calculate the latest birth date for the minimum age
            max_birth_date = date(today.year - min_age, today.month, today.day)
            query = query.where(Patient.date_of_birth <= max_birth_date)
        
        if max_age is not None:
            # Calculate the earliest birth date for the maximum age
            min_birth_date = date(today.year - max_age - 1, today.month, today.day)
            query = query.where(Patient.date_of_birth > min_birth_date)
        
        result = await db.execute(query.offset(skip).limit(limit))
        return result.scalars().all()
    
    async def link_patient_to_user(self, db: AsyncSession, *, patient_id: int, user_id: int) -> Patient:
        """
        Link a patient to a user account
        """
        try:
            patient = await self.get(db, patient_id)
            if not patient:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Patient not found"
                )
            
            patient.user_id = user_id
            db.add(patient)
            await db.commit()
            await db.refresh(patient)
            return patient
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )