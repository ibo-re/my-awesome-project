# Import all schema models for easy access

# User-related schemas
from .user import User, UserCreate, UserUpdate

# Upload-related schemas
from .upload import Upload, UploadCreate, UploadStatus

# MRI-related schemas
from .mri import MRIData, MRIResult

# EEG-related schemas
from .eeg import EEGData, EEGResult

# Report-related schemas
from .report import Report, ReportCreate, ReportType

# Optionally, if you have error handling or validation logic, you can add it here:
try:
    # Check that the necessary schema files exist (this is more of a safety check)
    assert all([Upload, MRIData, EEGData, Report]), "One or more schema imports are missing."
except AssertionError as e:
    print(f"Error in schema imports: {e}")
    raise e  # You may choose to raise the error or log it

