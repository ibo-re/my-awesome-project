# database/repositories/base.py
from typing import Generic, TypeVar, Type, List, Optional, Union, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete, func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase
from fastapi import HTTPException, status
from pydantic import BaseModel


# Define a generic type T that will be used for SQLAlchemy models
ModelType = TypeVar("ModelType", bound=DeclarativeBase)
# Define a generic type C that will be used for Pydantic create schemas
CreateSchemaType = TypeVar("CreateSchemaType", bound=BaseModel)
# Define a generic type U that will be used for Pydantic update schemas
UpdateSchemaType = TypeVar("UpdateSchemaType", bound=BaseModel)

class BaseRepository(Generic[ModelType, CreateSchemaType, UpdateSchemaType]):
    """
    Base repository with common CRUD operations for async operations using SQLAlchemy 2.0 patterns
    """
    
    def __init__(self, model: Type[ModelType]):
        self.model = model
    
    def _apply_ordering(self, query, order_by: str):
        """
        Helper method to apply ordering to a query
        """
        if order_by.startswith("-"):
            order_field = order_by[1:]
            if hasattr(self.model, order_field):
                query = query.order_by(getattr(self.model, order_field).desc())
        else:
            if hasattr(self.model, order_by):
                query = query.order_by(getattr(self.model, order_by))
        return query
    
    async def get(self, db: AsyncSession, id: int) -> Optional[ModelType]:
        """
        Get a record by ID using modern SQLAlchemy 2.0 syntax
        """
        try:
            result = await db.execute(select(self.model).where(self.model.id == id))
            return result.scalars().first()
        except SQLAlchemyError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
    
    async def get_by(self, db: AsyncSession, **kwargs) -> Optional[ModelType]:
        """
        Get a record by specified field values
        """
        try:
            query = select(self.model)
            for key, value in kwargs.items():
                if hasattr(self.model, key):
                    query = query.where(getattr(self.model, key) == value)
            
            result = await db.execute(query)
            return result.scalars().first()
        except SQLAlchemyError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
    
    async def get_all(
        self, 
        db: AsyncSession, 
        *, 
        skip: int = 0, 
        limit: int = 100,
        order_by: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[ModelType]:
        """
        Get all records with optional pagination, ordering, and filtering
        """
        # Validate pagination parameters
        if skip < 0:
            skip = 0
        if limit <= 0 or limit > 1000:  # Set reasonable max limit to prevent abuse
            limit = 100
            
        try:
            query = select(self.model)
            
            # Apply filters if provided
            if filters:
                for key, value in filters.items():
                    if hasattr(self.model, key):
                        query = query.where(getattr(self.model, key) == value)
            
            # Apply ordering if provided
            if order_by:
                query = self._apply_ordering(query, order_by)
            
            # Apply pagination
            query = query.offset(skip).limit(limit)
            result = await db.execute(query)
            return result.scalars().all()
        except SQLAlchemyError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
    
    async def count(self, db: AsyncSession, filters: Optional[Dict[str, Any]] = None) -> int:
        """
        Count records with optional filtering
        """
        try:
            query = select(func.count(self.model.id))
            
            # Apply filters if provided
            if filters:
                for key, value in filters.items():
                    if hasattr(self.model, key):
                        query = query.where(getattr(self.model, key) == value)
            
            result = await db.execute(query)
            return result.scalar()
        except SQLAlchemyError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
    
    async def create(self, db: AsyncSession, *, obj_in: Union[CreateSchemaType, Dict[str, Any]]) -> ModelType:
        """
        Create a new record
        """
        try:
            if isinstance(obj_in, dict):
                obj_in_data = obj_in
            else:
                obj_in_data = obj_in.model_dump()
            
            # Validate required fields exist
            if not obj_in_data:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No data provided for creation"
                )
            
            db_obj = self.model(**obj_in_data)
            db.add(db_obj)
            await db.commit()
            await db.refresh(db_obj)
            return db_obj
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )
        except Exception as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid data provided: {str(e)}"
            )
    
    async def update(
        self, 
        db: AsyncSession, 
        *, 
        db_obj: ModelType,
        obj_in: Union[UpdateSchemaType, Dict[str, Any]]
    ) -> ModelType:
        """
        Update a record
        """
        try:
            if isinstance(obj_in, dict):
                update_data = obj_in
            else:
                update_data = obj_in.model_dump(exclude_unset=True)
            
            for field, value in update_data.items():
                if hasattr(db_obj, field):
                    setattr(db_obj, field, value)
            
            db.add(db_obj)
            await db.commit()
            await db.refresh(db_obj)
            return db_obj
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )
    
    async def delete(self, db: AsyncSession, *, id: int) -> Optional[ModelType]:
        """
        Delete a record by ID
        """
        try:
            obj = await self.get(db, id)
            if not obj:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"{self.model.__name__} with id {id} not found"
                )
            
            await db.delete(obj)
            await db.commit()
            return obj
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )
    
    async def bulk_create(self, db: AsyncSession, *, objs_in: List[Union[CreateSchemaType, Dict[str, Any]]]) -> List[ModelType]:
        """
        Create multiple records
        """
        try:
            db_objs = []
            for obj_in in objs_in:
                if isinstance(obj_in, dict):
                    obj_in_data = obj_in
                else:
                    obj_in_data = obj_in.model_dump()
                
                db_obj = self.model(**obj_in_data)
                db.add(db_obj)
                db_objs.append(db_obj)
            
            await db.commit()
            for db_obj in db_objs:
                await db.refresh(db_obj)
            
            return db_objs
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )
    
    async def bulk_update(
        self, 
        db: AsyncSession, 
        *, 
        items: List[Dict[str, Any]]
    ) -> List[ModelType]:
        """
        Update multiple records
        Each item must contain an id and the fields to update
        """
        try:
            updated_objs = []
            for item_data in items:
                # Create a copy to avoid modifying the original
                item = item_data.copy()
                if "id" not in item:
                    continue
                
                obj_id = item.pop("id")
                db_obj = await self.get(db, obj_id)
                
                if not db_obj:
                    continue
                
                for field, value in item.items():
                    if hasattr(db_obj, field):
                        setattr(db_obj, field, value)
                
                db.add(db_obj)
                updated_objs.append(db_obj)
            
            await db.commit()
            for db_obj in updated_objs:
                await db.refresh(db_obj)
            
            return updated_objs
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )

    async def bulk_delete(self, db: AsyncSession, *, ids: List[int]) -> int:
        """
        Delete multiple records by IDs
        Returns the number of deleted records
        """
        try:
            result = await db.execute(
                delete(self.model).where(self.model.id.in_(ids))
            )
            await db.commit()
            return result.rowcount
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Database error: {str(e)}"
            )