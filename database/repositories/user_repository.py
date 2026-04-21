# database/repositories/user_repository.py
from typing import Optional, List
from sqlalchemy.orm import Session, joinedload
from sqlalchemy.exc import SQLAlchemyError
from fastapi import HTTPException, status

from ..models.user import User, Role, UserRole, RoleEnum


class UserRepository:
    """
    Repository for User-related operations (Synchronous)
    Works with regular SQLAlchemy Session - db is passed per method
    """
    def __init__(self):
        """Initialize repository - no db needed here"""
        pass

    def get_by_username(self, db: Session, username: str) -> Optional[User]:
        """Get a user by username"""
        return db.query(User).filter(User.username == username).first()

    def get_by_email(self, db: Session, email: str) -> Optional[User]:
        """Get a user by email"""
        return db.query(User).filter(User.email == email).first()

    def get_by_id(self, db: Session, user_id: int) -> Optional[User]:
        """Get a user by ID"""
        return db.query(User).filter(User.id == user_id).first()

    def get_with_roles(self, db: Session, user_id: int) -> Optional[User]:
        """Get a user with their roles loaded"""
        return db.query(User).options(joinedload(User.roles)).filter(User.id == user_id).first()

    def create(self, db: Session, obj_in) -> User:
        """
        Create a new user
        Expects obj_in to have: username, email, password, first_name (optional), last_name (optional), is_active
        """
        # Import here to avoid circular import
        from backend.app.security import get_password_hash

        try:
            # Hash the password
            hashed_password = get_password_hash(obj_in.password)

            # Create user object
            db_user = User(
                username=obj_in.username,
                email=obj_in.email,
                hashed_password=hashed_password,
                first_name=obj_in.first_name if hasattr(obj_in, 'first_name') else None,
                last_name=obj_in.last_name if hasattr(obj_in, 'last_name') else None,
                is_active=obj_in.is_active if hasattr(obj_in, 'is_active') else True,
                is_verified=False
            )
            db.add(db_user)
            db.commit()
            db.refresh(db_user)
            return db_user
        except SQLAlchemyError as e:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )

    def update(self, db: Session, db_obj: User, obj_in) -> User:
        """Update a user"""
        from backend.app.security import get_password_hash

        try:
            update_data = obj_in.dict(exclude_unset=True) if hasattr(obj_in, 'dict') else obj_in

            # Handle password hashing if provided
            if 'password' in update_data and update_data['password']:
                update_data['hashed_password'] = get_password_hash(update_data['password'])
                del update_data['password']

            for field, value in update_data.items():
                if hasattr(db_obj, field):
                    setattr(db_obj, field, value)

            db.add(db_obj)
            db.commit()
            db.refresh(db_obj)
            return db_obj
        except SQLAlchemyError as e:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )

    def get_all(self, db: Session, skip: int = 0, limit: int = 100) -> List[User]:
        """Get all users with pagination"""
        return db.query(User).offset(skip).limit(limit).all()

    def delete(self, db: Session, user_id: int) -> bool:
        """Delete a user"""
        try:
            user = self.get_by_id(db, user_id)
            if not user:
                return False
            db.delete(user)
            db.commit()
            return True
        except SQLAlchemyError as e:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
