import logging
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.api.dependencies import get_current_active_superuser, get_current_user
from database.connection import get_db
from database.models.user import User, Role, RoleEnum
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter()


# Pydantic schemas
class RoleResponse(BaseModel):
    id: int
    name: str
    description: str | None

    class Config:
        from_attributes = True


class UserRoleResponse(BaseModel):
    user_id: int
    email: str
    username: str
    roles: List[RoleResponse]

    class Config:
        from_attributes = True


class AssignRoleRequest(BaseModel):
    role_name: str


@router.get("", response_model=List[RoleResponse])
def get_all_roles(
    current_user: User = Depends(get_current_active_superuser),
    db: Session = Depends(get_db)
):
    """
    Get all available roles - Admin only
    GET /api/v1/roles
    """
    roles = db.query(Role).all()

    # Convert Role enum to string for response
    result = []
    for role in roles:
        result.append({
            "id": role.id,
            "name": role.name.value,  # Convert enum to string
            "description": role.description
        })

    return result


@router.get("/users/{user_id}", response_model=List[RoleResponse])
def get_user_roles(
    user_id: int,
    current_user: User = Depends(get_current_active_superuser),
    db: Session = Depends(get_db)
):
    """
    Get roles for a specific user - Admin only
    GET /api/v1/roles/users/{user_id}
    """
    user = db.query(User).filter(User.id == user_id).first()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )

    # Convert Role enum to string for response
    result = []
    for role in user.roles:
        result.append({
            "id": role.id,
            "name": role.name.value,  # Convert enum to string
            "description": role.description
        })

    return result


@router.post("/users/{user_id}")
def assign_role_to_user(
    user_id: int,
    role_request: AssignRoleRequest,
    current_user: User = Depends(get_current_active_superuser),
    db: Session = Depends(get_db)
):
    """
    Assign a role to a user - Admin only
    POST /api/v1/roles/users/{user_id}
    """
    # Find the user
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )

    # Find the role by name
    try:
        role_enum = RoleEnum(role_request.role_name.lower())
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid role name. Valid roles are: {[r.value for r in RoleEnum]}"
        )

    role = db.query(Role).filter(Role.name == role_enum).first()

    # Create role if it doesn't exist
    if not role:
        role = Role(name=role_enum, description=f"{role_enum.value.capitalize()} role")
        db.add(role)
        db.commit()
        db.refresh(role)

    # Check if user already has this role
    if role in user.roles:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"User already has the {role_request.role_name} role"
        )

    # Assign the role
    user.roles.append(role)
    db.commit()

    logger.info(f"Role {role_request.role_name} assigned to user {user.email} by admin {current_user.email}")

    return {
        "message": f"Role {role_request.role_name} assigned successfully",
        "user_id": user_id,
        "role": role_request.role_name
    }


@router.delete("/users/{user_id}/{role_id}")
def remove_role_from_user(
    user_id: int,
    role_id: int,
    current_user: User = Depends(get_current_active_superuser),
    db: Session = Depends(get_db)
):
    """
    Remove a role from a user - Admin only
    DELETE /api/v1/roles/users/{user_id}/{role_id}
    """
    # Find the user
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )

    # Find the role
    role = db.query(Role).filter(Role.id == role_id).first()
    if not role:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Role not found"
        )

    # Check if user has this role
    if role not in user.roles:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"User doesn't have this role"
        )

    # Prevent removing admin role from yourself
    if user_id == current_user.id and role.name == RoleEnum.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot remove admin role from yourself"
        )

    # Remove the role
    user.roles.remove(role)
    db.commit()

    logger.info(f"Role {role.name.value} removed from user {user.email} by admin {current_user.email}")

    return {
        "message": f"Role {role.name.value} removed successfully",
        "user_id": user_id,
        "role_id": role_id
    }


@router.get("/users-with-roles", response_model=List[UserRoleResponse])
def get_all_users_with_roles(
    skip: int = 0,
    limit: int = 100,
    current_user: User = Depends(get_current_active_superuser),
    db: Session = Depends(get_db)
):
    """
    Get all users with their roles - Admin only
    GET /api/v1/roles/users-with-roles
    """
    users = db.query(User).offset(skip).limit(limit).all()

    result = []
    for user in users:
        roles_list = []
        for role in user.roles:
            roles_list.append({
                "id": role.id,
                "name": role.name.value,
                "description": role.description
            })

        result.append({
            "user_id": user.id,
            "email": user.email,
            "username": user.username,
            "roles": roles_list
        })

    return result
