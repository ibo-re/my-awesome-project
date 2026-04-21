from typing import Optional, Dict, Any
from pydantic import BaseModel, Field, HttpUrl, model_validator
from datetime import datetime
from uuid import UUID
from enum import Enum


class UploadStatus(str, Enum):
    """Status of an uploaded file"""
    PENDING = "pending"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"


class UploadBase(BaseModel):
    """Base upload model with common attributes"""
    filename: str
    file_size: int = Field(..., gt=0, description="Size of the uploaded file in bytes")
    content_type: str
    description: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    @model_validator(mode='before')
    def check_file_size(cls, values):
        """Ensure file size doesn't exceed a maximum limit"""
        max_size = 100 * 1024 * 1024  # 100MB maximum file size
        file_size = values.get("file_size")
        if file_size and file_size > max_size:
            raise ValueError(f"File size exceeds the maximum allowed size of {max_size / 1024 / 1024} MB")
        return values


class UploadCreate(UploadBase):
    """Upload creation model"""
    user_id: UUID


class UploadInDB(UploadBase):
    """Upload model as stored in the database"""
    id: UUID
    user_id: UUID
    status: UploadStatus = UploadStatus.PENDING
    created_at: datetime
    updated_at: Optional[datetime] = None
    storage_path: str

    class Config:
        from_attributes = True

    @model_validator(mode='before')
    def validate_storage_path(cls, values):
        """Ensure storage path is valid (you could implement a real check later)"""
        storage_path = values.get("storage_path")
        if not storage_path:
            raise ValueError("Storage path must be provided")
        return values


class Upload(UploadInDB):
    """Upload model returned to clients"""
    download_url: Optional[HttpUrl] = None

    class Config:
        from_attributes = True


class FileResponse(BaseModel):
    """Response model for file upload operations"""
    id: UUID
    filename: str
    file_size: int
    content_type: str
    status: UploadStatus
    storage_path: str
    created_at: datetime
    message: str = "File uploaded successfully"

    class Config:
        from_attributes = True


class FilesListResponse(BaseModel):
    """Response model for listing files"""
    files: list[Upload]
    total: int
    page: int = 1
    page_size: int = 10

    class Config:
        from_attributes = True
