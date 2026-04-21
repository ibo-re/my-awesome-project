import logging
from typing import Dict, Any, List, Optional, TYPE_CHECKING
from enum import Enum
from datetime import datetime
from uuid import uuid4
from sqlalchemy.ext.asyncio import AsyncSession
from database.repositories.notification_repository import NotificationRepository
from database.repositories.user_repository import UserRepository
from database.repositories.study_repository import StudyRepository
from database.models.notification import NotificationModel
from services.storage import StorageService
from app.config import settings

if TYPE_CHECKING:
    from services.orchestrator import OrchestrationService

logger = logging.getLogger(__name__)


class NotificationType(str, Enum):
    """Types of notifications"""
    UPLOAD_COMPLETE = "upload_complete"
    PROCESSING_STARTED = "processing_started"
    PROCESSING_COMPLETE = "processing_complete"
    PROCESSING_FAILED = "processing_failed"
    REPORT_READY = "report_ready"
    SYSTEM_ALERT = "system_alert"


class NotificationChannel(str, Enum):
    """Channels for sending notifications"""
    EMAIL = "email"
    SMS = "sms"
    PUSH = "push"
    WEBHOOK = "webhook"
    INTERNAL = "internal"

class NotificationService:
    """Service for sending notifications to users"""

    def __init__(self, orchestration_service: Optional['OrchestrationService'] = None):
        """Initialize the notification service"""
        # Avoid circular import - don't create OrchestrationService here
        self.orchestration_service = orchestration_service
        self.db = orchestration_service.db if orchestration_service else None
        self.storage_service = StorageService()
        self.notification_repository = NotificationRepository()  # No db parameter needed
        self.user_repository = UserRepository()  # No db parameter needed
        self.study_repository = StudyRepository()  # No db parameter needed
        
        self.email_enabled = getattr(settings, 'EMAIL_ENABLED', False)
        self.sms_enabled = getattr(settings, 'SMS_ENABLED', False)
        self.push_enabled = getattr(settings, 'PUSH_ENABLED', False)
        self.webhook_enabled = getattr(settings, 'WEBHOOK_ENABLED', False)

        self.email_client = None if not self.email_enabled else object()
        self.sms_client = None if not self.sms_enabled else object()
        self.push_client = None if not self.push_enabled else object()

    async def send_notification(
            self,
            user_id: str,
            notification_type: NotificationType,
            data: Dict[str, Any],
            channels: Optional[List[NotificationChannel]] = None
    ) -> Dict[str, bool]:
        """
        Send a notification to a user through specified channels

        Args:
            user_id: ID of the user to notify
            notification_type: Type of notification
            data: Notification data (may include study_id)
            channels: List of channels to use (defaults to all enabled)

        Returns:
            Dict mapping channels to success status
        """
        try:
            # Validate user_id
            user = await self.user_repository.get_by_id(user_id)
            if not user:
                raise ValueError(f"User with ID {user_id} not found")

            # Validate study_id if provided
            study_id = data.get('study_id')
            if study_id:
                study = await self.study_repository.get_by_id(study_id)
                if not study:
                    raise ValueError(f"Study with ID {study_id} not found")

            if channels is None:
                channels = self._get_enabled_channels()

            results = {}

            # Prepare notification content
            subject, message = self._prepare_notification_content(notification_type, data)
            
            # Store large data in S3
            data_id = str(uuid4())
            data_path = await self.storage_service.upload_to_s3_dict(data, data_id, 'notifications')
            data_ref = {'s3_path': data_path}

            # Create notification record
            notification_id = str(uuid4())
            notification = NotificationModel(
                id=notification_id,
                user_id=user_id,
                study_id=study_id,
                type=notification_type.value,
                subject=subject,
                message=message,
                data=data_ref,
                created_at=datetime.utcnow(),
                is_read=False
            )
            await self.notification_repository.create(notification)

            # Send through each channel
            for channel in channels:
                results[channel.value] = await self._send_via_channel(
                    channel, user_id, subject, message, data, notification_type, notification_id
                )
                
                if channel != NotificationChannel.INTERNAL:
                    await self.notification_repository.update_delivery_status(
                        notification_id, channel.value, results[channel.value]
                    )

            return results

        except (ValueError, Exception) as e:
            logger.error(f"Error sending notification to user {user_id}: {str(e)}")
            return {channel.value: False for channel in channels}

    def _get_enabled_channels(self):
        """Helper function to get all enabled notification channels"""
        channels = []
        if self.email_enabled:
            channels.append(NotificationChannel.EMAIL)
        if self.sms_enabled:
            channels.append(NotificationChannel.SMS)
        if self.push_enabled:
            channels.append(NotificationChannel.PUSH)
        if self.webhook_enabled:
            channels.append(NotificationChannel.WEBHOOK)
        # Internal is always available
        channels.append(NotificationChannel.INTERNAL)
        return channels

    async def _send_via_channel(
            self,
            channel: NotificationChannel,
            user_id: str,
            subject: str,
            message: str,
            data: Dict[str, Any],
            notification_type: NotificationType,
            notification_id: str
    ) -> bool:
        """Centralized function to handle sending notifications via channels"""
        try:
            if channel == NotificationChannel.EMAIL and self.email_enabled:
                return await self._send_email(user_id, subject, message, data)
            elif channel == NotificationChannel.SMS and self.sms_enabled:
                return await self._send_sms(user_id, message, data)
            elif channel == NotificationChannel.PUSH and self.push_enabled:
                return await self._send_push(user_id, subject, message, data)
            elif channel == NotificationChannel.WEBHOOK and self.webhook_enabled:
                return await self._send_webhook(user_id, notification_type, data)
            elif channel == NotificationChannel.INTERNAL:
                return await self._send_internal(user_id, notification_type, data, notification_id)
            else:
                logger.warning(f"Channel {channel} not supported or disabled")
                return False
        except Exception as e:
            logger.error(f"Error sending {channel} notification to {user_id}: {e}")
            return False

    def _prepare_notification_content(
            self, notification_type: NotificationType, data: Dict[str, Any]
    ) -> tuple:
        """Prepare notification content based on notification type"""
        subject, message = "", ""

        if notification_type == NotificationType.UPLOAD_COMPLETE:
            subject = "File Upload Complete"
            message = f"Your file '{data.get('filename', 'Unknown')}' has been uploaded successfully."
        elif notification_type == NotificationType.PROCESSING_STARTED:
            subject = "Processing Started"
            message = f"Processing has started for your file '{data.get('filename', 'Unknown')}'."
        elif notification_type == NotificationType.PROCESSING_COMPLETE:
            subject = "Processing Complete"
            message = f"Processing is complete for your file '{data.get('filename', 'Unknown')}'."
        elif notification_type == NotificationType.PROCESSING_FAILED:
            subject = "Processing Failed"
            message = f"Processing failed for your file '{data.get('filename', 'Unknown')}'. Error: {data.get('error', 'Unknown error')}"
        elif notification_type == NotificationType.REPORT_READY:
            subject = "Report Ready"
            message = f"Your report '{data.get('title', 'Unknown')}' is now ready to view."
        elif notification_type == NotificationType.SYSTEM_ALERT:
            subject = "System Alert"
            message = data.get('message', 'System alert notification')
        else:
            subject = "Notification"
            message = "You have a new notification."

        return subject, message

    # Notification sending methods for different channels
    async def _send_email(self, user_id: str, subject: str, message: str, data: Dict[str, Any]) -> bool:
        """Send an email notification"""
        logger.info(f"Sending email to user {user_id}: {subject}")
        # Mock implementation for email sending
        return True

    async def _send_sms(self, user_id: str, message: str, data: Dict[str, Any]) -> bool:
        """Send an SMS notification"""
        logger.info(f"Sending SMS to user {user_id}: {message[:50]}...")  # Limiting message length for log
        # Mock implementation for SMS sending
        return True

    async def _send_push(self, user_id: str, subject: str, message: str, data: Dict[str, Any]) -> bool:
        """Send a push notification"""
        logger.info(f"Sending push notification to user {user_id}: {subject}")
        # Mock implementation for push notification
        return True

    async def _send_webhook(self, user_id: str, notification_type: NotificationType, data: Dict[str, Any]) -> bool:
        """Send a webhook notification"""
        logger.info(f"Sending webhook notification to user {user_id}: {notification_type}")
        # Mock implementation for webhook sending
        return True

    async def _send_internal(self, user_id: str, notification_type: NotificationType, data: Dict[str, Any], notification_id: str) -> bool:
        """Store a notification in the internal notification system"""
        logger.info(f"Storing internal notification for user {user_id}: {notification_type}")
        # The notification is already stored in the database when created
        return True
        
    async def mark_as_read(self, notification_id: str) -> bool:
        """Mark a notification as read"""
        if self.db and self.notification_repository:
            return await self.notification_repository.mark_as_read(notification_id)
        return False
        
    async def get_user_notifications(
        self, 
        user_id: str, 
        limit: int = 20, 
        offset: int = 0, 
        unread_only: bool = False
    ) -> List[Dict[str, Any]]:
        """Get notifications for a user"""
        if self.db and self.notification_repository:
            notifications = await self.notification_repository.get_by_user_id(
                user_id, limit, offset, unread_only
            )
            return [
                {
                    "id": str(n.id),
                    "type": n.type,
                    "subject": n.subject,
                    "message": n.message,
                    "data": n.data,
                    "created_at": n.created_at.isoformat(),
                    "is_read": n.is_read
                }
                for n in notifications
            ]
        return []