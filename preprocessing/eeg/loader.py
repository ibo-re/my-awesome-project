"""
Loader for EEG data in EDF and SET formats.
"""
import os
import mne
from typing import List, Optional, Dict, Union
from uuid import uuid4
import json
import tempfile
import logging


from backend.services.orchestrator import OrchestrationService
from backend.services.notification import NotificationType
from database.repositories.study_repository import StudyRepository
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)
class EEGLoader:
    """
    Loader for EEG data in EDF (European Data Format) and SET (EEGLAB) formats.
    Uses MNE library for data handling.
    """
    
    def __init__(
        self,
        orchestration_service: OrchestrationService,
        channels: Optional[List[str]] = None,
        sfreq: Optional[float] = None,
        montage: Optional[str] = None,
        verbose: bool = False
    ):
        """
        Initialize the EEG loader.
        
        Args:
            orchestration_service: OrchestrationService for database and storage access
            channels: List of channel names to select. If None, load all channels.
            sfreq: Target sampling frequency for resampling. If None, keep original.
            montage: EEG montage to use. If None, use the default from the file.
            verbose: Whether to print verbose output.
        """
        self.orchestration_service = orchestration_service
        self.channels = channels
        self.sfreq = sfreq
        self.montage = montage
        self.verbose = verbose
    
    async def load_edf(self, file_id: str, study_id: str) -> mne.io.Raw:
        """
        Load EEG data from EDF file.
        
        Args:
            file_id: ID of the EDF file in the database
            study_id: ID of the associated study
            
        Returns:
            mne.io.Raw: Loaded EEG data.
        """
        study_repo = StudyRepository(self.orchestration_service.db)
        
        try:
            # Validate study_id
            study = await study_repo.get_by_id(study_id)
            if not study:
                raise ValueError(f"Study with ID {study_id} not found")

            # Validate file_id
            file_data = await study_repo.get_file_info(file_id)
            if not file_data or file_data['file_type'] != 'eeg':
                raise ValueError(f"EEG file with ID {file_id} not found or invalid type")

            # Update study status
            await study_repo.update_study_status(study_id, 'LOADING')

            # Fetch file from S3 and save to temporary file
            file_content = await self.orchestration_service.storage_service.get_file_from_s3(file_data['filepath'])
            with tempfile.NamedTemporaryFile(suffix='.edf', delete=False) as temp_file:
                temp_file.write(file_content)
                temp_file_path = temp_file.name
            
            if self.verbose:
                print(f"Loading EDF file: {file_id} for study {study_id}")
            
            # Load EDF file
            raw = mne.io.read_raw_edf(temp_file_path, preload=True, verbose=self.verbose)
            raw = await self._process_raw(raw, file_id, study_id)
            
            # Clean up temporary file
            os.unlink(temp_file_path)
            
            return raw
        
        except Exception as e:
            if 'temp_file_path' in locals():
                os.unlink(temp_file_path)
            logger.error(f"Error loading EDF file {file_id} for study {study_id}: {str(e)}")
            await study_repo.update_study_status(study_id, 'FAILED')
            await self.orchestration_service.notification_service.send_notification(
                user_id=str(study.uploaded_by),
                notification_type=NotificationType.SYSTEM_ALERT,
                data={
                    'study_id': study_id,
                    'message': f"Failed to load EDF file {file_id}: {str(e)}"
                }
            )
            raise
    
    async def load_set(self, file_id: str, study_id: str) -> mne.io.Raw:
        """
        Load EEG data from SET file (EEGLAB format).
        
        Args:
            file_id: ID of the SET file in the database
            study_id: ID of the associated study
            
        Returns:
            mne.io.Raw: Loaded EEG data.
        """
        study_repo = StudyRepository(self.orchestration_service.db)
        
        try:
            # Validate study_id
            study = await study_repo.get_by_id(study_id)
            if not study:
                raise ValueError(f"Study with ID {study_id} not found")

            # Validate file_id
            file_data = await study_repo.get_file_info(file_id)
            if not file_data or file_data['file_type'] != 'eeg':
                raise ValueError(f"EEG file with ID {file_id} not found or invalid type")

            # Update study status
            await study_repo.update_study_status(study_id, 'LOADING')

            # Fetch file from S3 and save to temporary file
            file_content = await self.orchestration_service.storage_service.get_file_from_s3(file_data['filepath'])
            with tempfile.NamedTemporaryFile(suffix='.set', delete=False) as temp_file:
                temp_file.write(file_content)
                temp_file_path = temp_file.name
            
            if self.verbose:
                print(f"Loading SET file: {file_id} for study {study_id}")
            
            # Load SET file
            raw = mne.io.read_raw_eeglab(temp_file_path, preload=True, verbose=self.verbose)
            raw = await self._process_raw(raw, file_id, study_id)
            
            # Clean up temporary file
            os.unlink(temp_file_path)
            
            return raw
        
        except Exception as e:
            if 'temp_file_path' in locals():
                os.unlink(temp_file_path)
            logger.error(f"Error loading SET file {file_id} for study {study_id}: {str(e)}")
            await study_repo.update_study_status(study_id, 'FAILED')
            await self.orchestration_service.notification_service.send_notification(
                user_id=str(study.uploaded_by),
                notification_type=NotificationType.SYSTEM_ALERT,
                data={
                    'study_id': study_id,
                    'message': f"Failed to load SET file {file_id}: {str(e)}"
                }
            )
            raise
    
    async def _process_raw(self, raw: mne.io.Raw, file_id: str, study_id: str) -> mne.io.Raw:
        """
        Process raw EEG data after loading.
        
        Args:
            raw: Raw EEG data
            file_id: ID of the EEG file
            study_id: ID of the associated study
            
        Returns:
            mne.io.Raw: Processed EEG data
        """
        study_repo = StudyRepository(self.orchestration_service.db)
        
        try:
            # Select channels if specified
            if self.channels is not None:
                existing_channels = set(raw.ch_names)
                channels_to_pick = [ch for ch in self.channels if ch in existing_channels]
                
                if len(channels_to_pick) < len(self.channels):
                    missing = set(self.channels) - existing_channels
                    if self.verbose:
                        print(f"Warning: Some requested channels not found: {missing}")
                
                if channels_to_pick:
                    raw = raw.pick_channels(channels_to_pick, ordered=True)
            
            # Apply montage if specified
            if self.montage is not None:
                try:
                    montage = mne.channels.make_standard_montage(self.montage)
                    raw.set_montage(montage)
                except ValueError as e:
                    if self.verbose:
                        print(f"Warning: Could not set montage: {e}")
            
            # Resample if specified
            if self.sfreq is not None and self.sfreq != raw.info['sfreq']:
                raw = raw.resample(self.sfreq)
            
            # Store metadata
            metadata = self.get_metadata(raw)
            metadata['file_id'] = file_id
            metadata['study_id'] = study_id
            
            metadata_id = str(uuid4())
            metadata_path = await self.orchestration_service.storage_service.upload_to_s3_dict(
                metadata, metadata_id, 'eeg_metadata'
            )
            metadata_file = {
                'id': metadata_id,
                'filename': f"eeg_metadata_{study_id}.json",
                'filepath': metadata_path,
                'file_size': len(json.dumps(metadata)),
                'description': f"EEG metadata for file {file_id} in study {study_id}",
                'uploaded_by': (await study_repo.get_by_id(study_id)).uploaded_by,
                'study_id': study_id,
                'file_type': 'eeg_metadata',
                'study': await study_repo.get_by_id(study_id)
            }
            await study_repo.add_file_to_study(study_repo.db, study_id, metadata_file)
            
            return raw
        
        except Exception as e:
            logger.error(f"Error processing EEG data for file {file_id} in study {study_id}: {str(e)}")
            await study_repo.update_study_status(study_id, 'FAILED')
            await self.orchestration_service.notification_service.send_notification(
                user_id=str((await study_repo.get_by_id(study_id)).uploaded_by),
                notification_type=NotificationType.SYSTEM_ALERT,
                data={
                    'study_id': study_id,
                    'message': f"Failed to process EEG file {file_id}: {str(e)}"
                }
            )
            raise
    
    async def load_file(self, file_id: str, study_id: str) -> mne.io.Raw:
        """
        Load EEG data from file based on its extension.
        
        Args:
            file_id: ID of the EEG file in the database
            study_id: ID of the associated study
            
        Returns:
            mne.io.Raw: Loaded EEG data
        """
        study_repo = StudyRepository(self.orchestration_service.db)
        
        try:
            # Validate file_id
            file_data = await study_repo.get_file_info(file_id)
            if not file_data or file_data['file_type'] != 'eeg':
                raise ValueError(f"EEG file with ID {file_id} not found or invalid type")
            
            ext = os.path.splitext(file_data['filename'])[1].lower()
            
            if ext == '.edf':
                return await self.load_edf(file_id, study_id)
            elif ext == '.set':
                return await self.load_set(file_id, study_id)
            else:
                raise ValueError(f"Unsupported file extension: {ext}. Supported formats: .edf, .set")
        
        except Exception as e:
            logger.error(f"Error loading EEG file {file_id} for study {study_id}: {str(e)}")
            await study_repo.update_study_status(study_id, 'FAILED')
            await self.orchestration_service.notification_service.send_notification(
                user_id=str((await study_repo.get_by_id(study_id)).uploaded_by),
                notification_type=NotificationType.SYSTEM_ALERT,
                data={
                    'study_id': study_id,
                    'message': f"Failed to load EEG file {file_id}: {str(e)}"
                }
            )
            raise
    
    def get_metadata(self, raw: mne.io.Raw) -> Dict:
        """
        Extract metadata from EEG recording.
        
        Args:
            raw: Raw EEG data
            
        Returns:
            Dict: Metadata dictionary
        """
        return {
            'channels': raw.ch_names,
            'n_channels': len(raw.ch_names),
            'sfreq': raw.info['sfreq'],
            'duration': raw.times[-1],
            'n_samples': len(raw.times)
        }