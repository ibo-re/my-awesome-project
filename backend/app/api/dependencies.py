from typing import Generator, Optional, Dict
import logging
from fastapi import Depends, HTTPException, status, Header, Request, UploadFile, File
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session
from app.config import settings
from app.security import decode_access_token
import sys
import os
# Add parent directories to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from database.connection import get_db
from database.models.user import User
from database.repositories.user_repository import UserRepository
from database.repositories.patient_repository import PatientRepository
from database.repositories.study_repository import StudyRepository
import uuid

logger = logging.getLogger(__name__)

# OAuth2 scheme for token authentication
oauth2_scheme = OAuth2PasswordBearer(tokenUrl=f"{settings.API_V1_STR}/users/login/access-token")


# Database dependency is already imported from database.connection


# Dependency for pagination parameters
def get_pagination_params(skip: int = 0, limit: int = 100):
    """
    Get pagination parameters
    """
    return {"skip": skip, "limit": limit}


# Dependency for API key authentication (alternative to OAuth2)
def verify_api_key(api_key: Optional[str] = Header(None, alias="X-API-Key")):
    """
    Verify API key for simple authentication
    """
    if api_key is None:
        logger.warning("API Key is missing")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API Key is missing",
        )

    # In production, you would verify the API key against a database
    # For now, we'll use a simple check against the configuration
    if api_key != settings.SECRET_KEY:
        logger.warning(f"Invalid API Key provided: {api_key}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API Key",
        )

    logger.info("API Key verified successfully")
    return api_key


# Dependency for tracking request IDs
def get_request_id(request: Request, x_request_id: Optional[str] = Header(None)):
    """
    Get or generate a request ID for tracking
    """
    # Use provided request ID or generate one if missing
    request_id = x_request_id or getattr(request.state, 'request_id', None)
    if not request_id:
        request_id = str(uuid.uuid4())  # Generate a new request ID if none is provided
        logger.warning(f"Generated new request ID: {request_id}")
    logger.debug(f"Processing request with ID: {request_id}")
    return request_id


# Dependency for file upload size validation
def validate_file_size(max_size_mb: int = settings.MAX_UPLOAD_SIZE_MB):
    """
    Create a dependency to validate file size
    """

    def _validate(content_length: Optional[int] = Header(None, alias="content-length")):
        if content_length is None:
            logger.warning("Content-Length header not provided")
            return

        max_size_bytes = max_size_mb * 1024 * 1024
        if content_length > max_size_bytes:
            logger.error(f"File size exceeds maximum allowed size of {max_size_mb}MB")
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File size exceeds maximum allowed size of {max_size_mb}MB",
            )
        logger.info(f"File size is within the allowed limit: {content_length / 1024 / 1024:.2f} MB")

    return _validate


# Validate file type for S3 upload based on allowed extensions
def validate_file_type(allowed_extensions: list = None):
    """
    Create a dependency to validate file type based on extension for S3 uploads
    
    Args:
        allowed_extensions: List of allowed file extensions (e.g., ['.nii', '.edf'])
                           If None, defaults to common neuroimaging formats
    
    Returns:
        A dependency function that validates file extensions
    """
    if allowed_extensions is None:
        allowed_extensions = ['.nii', '.nii.gz', '.edf', '.bdf', '.dicom', '.dcm']
    
    async def _validate_file_type(file: UploadFile = File(...)):
        if not file.filename:
            logger.warning("File has no filename")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File has no filename"
            )
            
        filename = file.filename.lower()
        valid = False
        
        for ext in allowed_extensions:
            if filename.endswith(ext):
                valid = True
                break
                
        if not valid:
            valid_extensions = ', '.join(allowed_extensions)
            logger.error(f"Invalid file type: {filename}. Allowed extensions are: {valid_extensions}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid file type. Allowed extensions are: {valid_extensions}"
            )
            
        logger.info(f"Valid file type: {filename}")
        return file
    
    return _validate_file_type


# OAuth2 user dependency (current user) - async version
def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    """
    Get the current user from the OAuth2 token
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    
    try:
        # Decode JWT token
        payload = decode_access_token(token)
        email: str = payload.get("sub")
        if email is None:
            raise credentials_exception
    except Exception:
        raise credentials_exception
    
    # Get user from database
    user_repo = UserRepository()
    user = user_repo.get_by_email(db, email=email)
    
    if user is None:
        raise credentials_exception
    
    return user


def get_current_active_user(current_user: User = Depends(get_current_user)):
    """
    Get current active user (is_active=True)
    """
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Inactive user"
        )
    return current_user


def get_current_active_superuser(current_user: User = Depends(get_current_user)):
    """
    Get current active superuser (is_active=True, has ADMIN role)
    """
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Inactive user"
        )

    # Check if user has ADMIN role
    has_admin_role = any(role.name.value == "admin" for role in current_user.roles)

    if not has_admin_role:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="The user doesn't have enough privileges"
        )
    return current_user


# Dependency for PatientRepository
def get_patient_repository() -> PatientRepository:
    """
    Get an instance of PatientRepository
    """
    return PatientRepository()


# Dependency for StudyRepository
def get_study_repository() -> StudyRepository:
    """
    Get an instance of StudyRepository
    """
    return StudyRepository()