# database/models/notification.py
from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, ForeignKey, Enum
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import enum
from datetime import datetime, timezone

from ..connection import Base

class NotificationTypeEnum(enum.Enum):
    """Enumeration for notification types"""
    PROCESSING_COMPLETE = "processing_complete"
    REPORT_READY = "report_ready"
    STUDY_UPDATED = "study_updated"
    SYSTEM_ALERT = "system_alert"
    ERROR_ALERT = "error_alert"

class DeliveryMethodEnum(enum.Enum):
    """Enumeration for delivery methods"""
    EMAIL = "email"
    SMS = "sms"
    PUSH = "push"
    WEBHOOK = "webhook"
    IN_APP = "in_app"

class NotificationModel(Base):
    """Notification model for system notifications"""
    __tablename__ = "notifications"
    
    # Use consistent Integer ID like other models
    id = Column(Integer, primary_key=True, index=True)
    
    # Fix foreign key types to match target tables
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    study_id = Column(Integer, ForeignKey("studies.id"), nullable=True, index=True)
    
    # Notification content
    type = Column(Enum(NotificationTypeEnum), nullable=False)
    subject = Column(String(255), nullable=False)
    message = Column(Text, nullable=False)
    data = Column(Text, nullable=True)  # JSON string or S3 path for notification data
    
    # Status tracking
    is_read = Column(Boolean, nullable=False, default=False)
    is_sent = Column(Boolean, nullable=False, default=False)
    sent_at = Column(DateTime(timezone=True), nullable=True)
    read_at = Column(DateTime(timezone=True), nullable=True)
    
    # Delivery method tracking
    delivery_email = Column(Boolean, nullable=True, default=False)
    delivery_sms = Column(Boolean, nullable=True, default=False)
    delivery_push = Column(Boolean, nullable=True, default=False)
    delivery_webhook = Column(Boolean, nullable=True, default=False)
    delivery_in_app = Column(Boolean, nullable=True, default=True)
    
    # Error tracking
    delivery_error = Column(Text, nullable=True)
    retry_count = Column(Integer, default=0)
    max_retries = Column(Integer, default=3)
    
    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    expires_at = Column(DateTime(timezone=True), nullable=True)
    
    # Add proper relationships
    user = relationship("User", back_populates="notifications")
    study = relationship("Study", back_populates="notifications")
    
    def __repr__(self):
        return f"<Notification {self.id}: {self.type.value} for user {self.user_id}>"
    
    @property
    def is_expired(self) -> bool:
        """Check if notification has expired"""
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc) > self.expires_at
    
    def mark_as_read(self):
        """Mark notification as read"""
        self.is_read = True
        self.read_at = func.now()
    
    def mark_as_sent(self):
        """Mark notification as sent"""
        self.is_sent = True
        self.sent_at = func.now()