# database/repositories/notification_repository.py
from typing import List, Optional, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, desc
from sqlalchemy.exc import SQLAlchemyError
from fastapi import HTTPException, status

from ..models.notification import NotificationModel, NotificationTypeEnum
from .base import BaseRepository

class NotificationRepository(BaseRepository[NotificationModel, Any, Any]):
    """
    Repository for Notification-related operations
    """
    
    def __init__(self):
        super().__init__(NotificationModel)
    
    async def get_by_user_id(
        self, 
        db: AsyncSession, 
        user_id: int, 
        limit: int = 50, 
        offset: int = 0, 
        unread_only: bool = False
    ) -> List[NotificationModel]:
        """
        Get notifications for a specific user
        """
        try:
            query = select(NotificationModel).where(NotificationModel.user_id == user_id)
            
            if unread_only:
                query = query.where(NotificationModel.is_read == False)
            
            query = query.order_by(desc(NotificationModel.created_at)).limit(limit).offset(offset)
            result = await db.execute(query)
            return result.scalars().all()
        except SQLAlchemyError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
    
    async def get_by_study_id(
        self, 
        db: AsyncSession, 
        study_id: int, 
        limit: int = 50, 
        offset: int = 0
    ) -> List[NotificationModel]:
        """
        Get notifications for a specific study
        """
        try:
            query = select(NotificationModel).where(
                NotificationModel.study_id == study_id
            ).order_by(desc(NotificationModel.created_at)).limit(limit).offset(offset)
            
            result = await db.execute(query)
            return result.scalars().all()
        except SQLAlchemyError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
    
    async def mark_as_read(self, db: AsyncSession, notification_id: int) -> bool:
        """
        Mark a notification as read
        """
        try:
            result = await db.execute(
                update(NotificationModel)
                .where(NotificationModel.id == notification_id)
                .values(is_read=True)
            )
            await db.commit()
            return result.rowcount > 0
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
    
    async def mark_as_sent(self, db: AsyncSession, notification_id: int) -> bool:
        """
        Mark a notification as sent
        """
        try:
            result = await db.execute(
                update(NotificationModel)
                .where(NotificationModel.id == notification_id)
                .values(is_sent=True)
            )
            await db.commit()
            return result.rowcount > 0
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
    
    async def update_delivery_status(
        self, 
        db: AsyncSession, 
        notification_id: int, 
        delivery_method: str, 
        status: bool
    ) -> bool:
        """
        Update delivery status for a specific method
        """
        try:
            delivery_field = f"delivery_{delivery_method}"
            if not hasattr(NotificationModel, delivery_field):
                raise ValueError(f"Invalid delivery method: {delivery_method}")
            
            result = await db.execute(
                update(NotificationModel)
                .where(NotificationModel.id == notification_id)
                .values(**{delivery_field: status})
            )
            await db.commit()
            return result.rowcount > 0
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
    
    async def get_unread_count(self, db: AsyncSession, user_id: int) -> int:
        """
        Get count of unread notifications for a user
        """
        try:
            result = await db.execute(
                select(NotificationModel).where(
                    NotificationModel.user_id == user_id,
                    NotificationModel.is_read == False
                )
            )
            notifications = result.scalars().all()
            return len(notifications)
        except SQLAlchemyError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
    
    async def get_by_type(
        self, 
        db: AsyncSession, 
        notification_type: NotificationTypeEnum,
        limit: int = 50, 
        offset: int = 0
    ) -> List[NotificationModel]:
        """
        Get notifications by type
        """
        try:
            query = select(NotificationModel).where(
                NotificationModel.type == notification_type
            ).order_by(desc(NotificationModel.created_at)).limit(limit).offset(offset)
            
            result = await db.execute(query)
            return result.scalars().all()
        except SQLAlchemyError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )
    
    async def delete_old_notifications(
        self, 
        db: AsyncSession, 
        days_old: int = 30
    ) -> int:
        """
        Delete notifications older than specified days
        """
        try:
            from datetime import datetime, timedelta
            cutoff_date = datetime.utcnow() - timedelta(days=days_old)
            
            result = await db.execute(
                select(NotificationModel).where(
                    NotificationModel.created_at < cutoff_date
                )
            )
            notifications = result.scalars().all()
            
            for notification in notifications:
                await db.delete(notification)
            
            await db.commit()
            return len(notifications)
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Database error: {str(e)}"
            )