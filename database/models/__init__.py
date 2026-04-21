# database/models/__init__.py
from .user import User, Role, UserRole
from .patient import Patient, PatientContact
from .study import Study, StudyType, StudyStatus
from .mri import MriScan, MriSequence, MriSegmentation
from .eeg import EegRecording, EegChannel, EegAnnotation
from .report import Report, ReportType, ReportStatus
from .notification import NotificationModel, NotificationTypeEnum, DeliveryMethodEnum
from .tvb_models import (
    TvbConnectivity,
    TvbSimulation,
    TvbSimulationResult,
    TvbParameterSweep,
    TvbStreamFrame
)

__all__ = [
    # User models
    "User", "Role", "UserRole",

    # Patient models
    "Patient", "PatientContact",

    # Study models
    "Study", "StudyType", "StudyStatus",

    # MRI models
    "MriScan", "MriSequence", "MriSegmentation",

    # EEG models
    "EegRecording", "EegChannel", "EegAnnotation",

    # Report models
    "Report", "ReportType", "ReportStatus",

    # Notification models
    "NotificationModel", "NotificationTypeEnum", "DeliveryMethodEnum",

    # TVB models
    "TvbConnectivity", "TvbSimulation", "TvbSimulationResult",
    "TvbParameterSweep", "TvbStreamFrame"
]