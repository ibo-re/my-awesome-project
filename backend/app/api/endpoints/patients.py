import logging
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session, joinedload
from sqlalchemy import or_, and_, func
from datetime import date

from app.api.dependencies import get_current_user
from app.schemas.patient import (
    Patient,
    PatientList,
    PatientCreate,
    PatientUpdate,
    PatientContact as PatientContactSchema
)
from database.models.patient import Patient as PatientModel, PatientContact, GenderEnum
from database.connection import get_db

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("", response_model=List[PatientList])
def get_patients(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    search: Optional[str] = None,
    gender: Optional[GenderEnum] = None,
    current_user = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get all patients with optional search and filters
    """
    query = db.query(PatientModel)

    # Apply search filter
    if search:
        search_term = f"%{search}%"
        query = query.filter(
            or_(
                PatientModel.first_name.ilike(search_term),
                PatientModel.last_name.ilike(search_term),
                PatientModel.medical_record_number.ilike(search_term)
            )
        )

    # Apply gender filter
    if gender:
        query = query.filter(PatientModel.gender == gender)

    # Order by created_at descending (newest first)
    query = query.order_by(PatientModel.created_at.desc())

    patients = query.offset(skip).limit(limit).all()
    return patients


@router.post("", response_model=Patient, status_code=status.HTTP_201_CREATED)
def create_patient(
    patient_in: PatientCreate,
    current_user = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Create a new patient with optional contact information
    """
    # Check if medical record number already exists
    existing_patient = db.query(PatientModel).filter(
        PatientModel.medical_record_number == patient_in.medical_record_number
    ).first()

    if existing_patient:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Medical record number already exists"
        )

    try:
        # Extract contact data if provided
        contact_data = None
        if patient_in.contact:
            contact_data = patient_in.contact.model_dump()

        # Create patient data dict (exclude contact)
        patient_data = patient_in.model_dump(exclude={'contact'})

        # Create patient
        db_patient = PatientModel(**patient_data)
        db.add(db_patient)
        db.flush()

        # Create contact if provided
        if contact_data:
            db_contact = PatientContact(patient_id=db_patient.id, **contact_data)
            db.add(db_contact)

        db.commit()
        db.refresh(db_patient)

        # Load contact if it exists
        if contact_data:
            db_patient = db.query(PatientModel).options(
                joinedload(PatientModel.contact)
            ).filter(PatientModel.id == db_patient.id).first()

        return db_patient
    except Exception as e:
        db.rollback()
        logger.error(f"Error creating patient: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Error creating patient: {str(e)}"
        )


@router.get("/{patient_id}", response_model=Patient)
def get_patient(
    patient_id: int,
    current_user = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get a specific patient by ID with contact information
    """
    patient = db.query(PatientModel).options(
        joinedload(PatientModel.contact)
    ).filter(PatientModel.id == patient_id).first()

    if not patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found"
        )

    return patient


@router.put("/{patient_id}", response_model=Patient)
def update_patient(
    patient_id: int,
    patient_in: PatientUpdate,
    current_user = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Update a patient and their contact information
    """
    # Get patient with contact
    db_patient = db.query(PatientModel).options(
        joinedload(PatientModel.contact)
    ).filter(PatientModel.id == patient_id).first()

    if not db_patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found"
        )

    try:
        # Extract contact data if provided
        contact_data = None
        if patient_in.contact:
            contact_data = patient_in.contact.model_dump(exclude_unset=True)

        # Update patient fields (exclude contact and None values)
        patient_data = patient_in.model_dump(exclude={'contact'}, exclude_unset=True)

        # Check if medical record number is being changed and if it already exists
        if 'medical_record_number' in patient_data:
            existing_patient = db.query(PatientModel).filter(
                PatientModel.medical_record_number == patient_data['medical_record_number'],
                PatientModel.id != patient_id
            ).first()

            if existing_patient:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Medical record number already exists"
                )

        for field, value in patient_data.items():
            setattr(db_patient, field, value)
        db.add(db_patient)

        # Update or create contact if provided
        if contact_data:
            if db_patient.contact:
                # Update existing contact
                for field, value in contact_data.items():
                    setattr(db_patient.contact, field, value)
                db.add(db_patient.contact)
            else:
                # Create new contact
                db_contact = PatientContact(patient_id=patient_id, **contact_data)
                db.add(db_contact)

        db.commit()
        db.refresh(db_patient)

        # Reload with contact
        db_patient = db.query(PatientModel).options(
            joinedload(PatientModel.contact)
        ).filter(PatientModel.id == patient_id).first()

        return db_patient
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Error updating patient: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Error updating patient: {str(e)}"
        )


@router.delete("/{patient_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_patient(
    patient_id: int,
    current_user = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Delete a patient
    """
    db_patient = db.query(PatientModel).filter(PatientModel.id == patient_id).first()

    if not db_patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found"
        )

    try:
        db.delete(db_patient)
        db.commit()
        return None
    except Exception as e:
        db.rollback()
        logger.error(f"Error deleting patient: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Error deleting patient: {str(e)}"
        )


@router.get("/statistics/summary")
def get_patient_statistics(
    current_user = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get statistical information about patients
    """
    # Total patients
    total_patients = db.query(func.count(PatientModel.id)).scalar()

    # Gender breakdown
    gender_counts = db.query(
        PatientModel.gender,
        func.count(PatientModel.id)
    ).group_by(PatientModel.gender).all()

    gender_stats = {gender.value: count for gender, count in gender_counts}

    return {
        "total_patients": total_patients,
        "gender_distribution": gender_stats
    }
