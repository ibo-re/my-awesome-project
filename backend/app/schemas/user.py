from typing import Optional, List
from pydantic import BaseModel, EmailStr, Field, field_validator
from datetime import datetime
import re


class UserBase(BaseModel):
    """Base user model with common attributes"""
    email: EmailStr
    username: str = Field(..., min_length=3, max_length=50)
    first_name: Optional[str] = Field(None, max_length=50)
    last_name: Optional[str] = Field(None, max_length=50)
    is_active: bool = True

    @field_validator('username')
    def validate_username(cls, v):
        """Ensure username is alphanumeric with underscores/hyphens only"""
        if not re.match(r'^[a-zA-Z0-9_-]+$', v):
            raise ValueError("Username must contain only letters, numbers, underscores, and hyphens.")
        return v


class UserCreate(UserBase):
    """User creation model"""
    password: str = Field(..., min_length=8)

    @field_validator('password')
    def password_strength(cls, v):
        """Ensure password is strong: at least one uppercase, one lowercase, and one number"""
        if not any(char.islower() for char in v):
            raise ValueError("Password must contain at least one lowercase letter.")
        if not any(char.isupper() for char in v):
            raise ValueError("Password must contain at least one uppercase letter.")
        if not any(char.isdigit() for char in v):
            raise ValueError("Password must contain at least one digit.")
        if not any(char in "!@#$%^&*()-_=+[]{}|;:,.<>?" for char in v):
            raise ValueError("Password must contain at least one special character.")
        return v


class UserUpdate(BaseModel):
    """User update model - all fields are optional"""
    email: Optional[EmailStr] = None
    username: Optional[str] = Field(None, min_length=3, max_length=50)
    first_name: Optional[str] = Field(None, max_length=50)
    last_name: Optional[str] = Field(None, max_length=50)
    password: Optional[str] = Field(None, min_length=8)
    is_active: Optional[bool] = None

    @field_validator('password')
    def password_strength(cls, v):
        """Ensure the password meets the security requirements if provided"""
        if v:
            if len(v) < 8:
                raise ValueError("Password must be at least 8 characters.")
            if not any(char.islower() for char in v):
                raise ValueError("Password must contain at least one lowercase letter.")
            if not any(char.isupper() for char in v):
                raise ValueError("Password must contain at least one uppercase letter.")
            if not any(char.isdigit() for char in v):
                raise ValueError("Password must contain at least one digit.")
            if not any(char in "!@#$%^&*()-_=+[]{}|;:,.<>?" for char in v):
                raise ValueError("Password must contain at least one special character.")
        return v


class UserInDB(UserBase):
    """User model as stored in the database"""
    id: int
    hashed_password: str
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class User(UserBase):
    """User model returned to clients"""
    id: int
    roles: List[str] = []
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True
