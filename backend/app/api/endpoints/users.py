import logging
from typing import Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status, Body
from fastapi.security import OAuth2PasswordRequestForm
from app.api.dependencies import get_current_user, get_current_active_superuser
from app.security import create_access_token, get_password_hash, verify_password
from app.config import settings
from app.schemas.user import User, UserCreate, UserUpdate, UserInDB
from database.repositories.user_repository import UserRepository
from database.connection import get_db
from database.models.user import Role, RoleEnum
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)
router = APIRouter()

@router.post("/login/access-token", response_model=Dict)
def login_access_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db)
):
    """
    OAuth2 compatible token login, get an access token for future requests
    """
    user_repo = UserRepository()
    user = user_repo.get_by_email(db, email=form_data.username)
    
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    access_token = create_access_token(subject=user.email)
    return {
        "access_token": access_token,
        "token_type": "bearer"
    }

@router.get("/me", response_model=User)
def read_users_me(
    current_user = Depends(get_current_user)
):
    """
    Get current user information
    """
    # Convert Role objects to role names (strings)
    user_dict = {
        "id": current_user.id,
        "email": current_user.email,
        "username": current_user.username,
        "first_name": current_user.first_name,
        "last_name": current_user.last_name,
        "is_active": current_user.is_active,
        "roles": [role.name.value for role in current_user.roles],
        "created_at": current_user.created_at,
        "updated_at": current_user.updated_at,
    }
    return user_dict

@router.put("/me", response_model=User)
def update_user_me(
    user_update: UserUpdate,
    current_user = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Update current user information
    """
    user_repo = UserRepository()

    # The repository's update method handles password hashing automatically
    updated_user = user_repo.update(db, db_obj=current_user, obj_in=user_update)
    return updated_user

@router.get("", response_model=List[User])
def read_users(
    skip: int = 0,
    limit: int = 100,
    current_user = Depends(get_current_active_superuser),
    db: Session = Depends(get_db)
):
    """
    Retrieve users - requires superuser access
    """
    user_repo = UserRepository()
    users = user_repo.get_all(db, skip=skip, limit=limit)

    # Convert Role objects to role names (strings) for each user
    users_list = []
    for user in users:
        users_list.append({
            "id": user.id,
            "email": user.email,
            "username": user.username,
            "first_name": user.first_name,
            "last_name": user.last_name,
            "is_active": user.is_active,
            "roles": [role.name.value for role in user.roles],
            "created_at": user.created_at,
            "updated_at": user.updated_at,
        })
    return users_list

@router.post("/signup", response_model=User, status_code=status.HTTP_201_CREATED)
def signup(
    user_create: UserCreate,
    db: Session = Depends(get_db)
):
    """
    Public signup endpoint - create a new user account
    No authentication required
    """
    user_repo = UserRepository()

    # Check if email already exists
    existing_user = user_repo.get_by_email(db, email=user_create.email)
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )

    # Validate password strength
    if len(user_create.password) < 8:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password must be at least 8 characters long",
        )

    # Create user in database (user_repo handles password hashing)
    new_user = user_repo.create(db, obj_in=user_create)

    # Automatically assign "doctor" role to new users
    doctor_role = db.query(Role).filter(Role.name == RoleEnum.DOCTOR).first()
    if not doctor_role:
        # Create doctor role if it doesn't exist
        doctor_role = Role(name=RoleEnum.DOCTOR, description="Access to patient data and medical reports")
        db.add(doctor_role)
        db.commit()
        db.refresh(doctor_role)

    # Assign doctor role to new user
    if doctor_role not in new_user.roles:
        new_user.roles.append(doctor_role)
        db.commit()
        db.refresh(new_user)

    logger.info(f"New user created: {new_user.email} with doctor role")

    # Return user with roles
    user_dict = {
        "id": new_user.id,
        "email": new_user.email,
        "username": new_user.username,
        "first_name": new_user.first_name,
        "last_name": new_user.last_name,
        "is_active": new_user.is_active,
        "roles": [role.name.value for role in new_user.roles],
        "created_at": new_user.created_at,
        "updated_at": new_user.updated_at,
    }
    return user_dict

@router.get("/{user_id}", response_model=User)
def read_user(
    user_id: int,
    current_user = Depends(get_current_active_superuser),
    db: Session = Depends(get_db)
):
    """
    Get user by ID - requires superuser access
    """
    user_repo = UserRepository()
    user = user_repo.get_by_id(db, user_id=user_id)

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    # Convert Role objects to role names (strings)
    user_dict = {
        "id": user.id,
        "email": user.email,
        "username": user.username,
        "first_name": user.first_name,
        "last_name": user.last_name,
        "is_active": user.is_active,
        "roles": [role.name.value for role in user.roles],
        "created_at": user.created_at,
        "updated_at": user.updated_at,
    }
    return user_dict

@router.put("/{user_id}", response_model=User)
def update_user(
    user_id: int,
    user_update: UserUpdate,
    current_user = Depends(get_current_active_superuser),
    db: Session = Depends(get_db)
):
    """
    Update user by ID - requires superuser access
    """
    user_repo = UserRepository()
    user = user_repo.get_by_id(db, user_id=user_id)

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    # The repository's update method handles password hashing automatically
    updated_user = user_repo.update(db, db_obj=user, obj_in=user_update)
    return updated_user

@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(
    user_id: int,
    current_user = Depends(get_current_active_superuser),
    db: Session = Depends(get_db)
):
    """
    Delete user by ID - requires superuser access
    """
    user_repo = UserRepository()
    user = user_repo.get_by_id(db, user_id=user_id)

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    # Prevent deleting the current user
    if str(current_user.id) == str(user_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete yourself",
        )

    user_repo.delete(db, user_id=user_id)
    return None

@router.post("/reset-password", response_model=Dict)
def reset_password(
    email: str = Body(..., embed=True),
    db: Session = Depends(get_db)
):
    """
    Password recovery - sends a password reset email
    """
    user_repo = UserRepository()
    user = user_repo.get_by_email(db, email=email)
    
    # To prevent user enumeration, always return success even if email doesn't exist
    if not user:
        return {"msg": "Password reset email sent"}
    
    # In a real app, generate reset token and send email
    # For simplicity, we're not implementing the email sending part
    # reset_token = user_repo.create_password_reset_token(user)
    
    # Here you would normally send an email with the token
    # email_service.send_password_reset_email(email=user.email, token=reset_token)
    
    return {"msg": "Password reset email sent"}

@router.post("/reset-password/{token}", response_model=Dict)
def reset_password_confirm(
    token: str,
    new_password: str = Body(..., embed=True),
    db: Session = Depends(get_db)
):
    """
    Reset password using the reset token
    """
    if len(new_password) < 8:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password must be at least 8 characters",
        )

    user_repo = UserRepository()
    
    try:
        # user = user_repo.verify_password_reset_token(token)
        # For now, just return success (implement token verification later)
        return {"msg": "Password updated successfully"}
    except Exception as e:
        logger.error(f"Error resetting password: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password reset failed",
        )