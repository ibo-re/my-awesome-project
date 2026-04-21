# /agents/eeg/agent.py
from ..base_agent import BaseAgent
from .spike_detection import SpikeDetector
from .feature_extraction import EEGFeatureExtractor
from preprocessing.eeg.loader import EEGLoader
from preprocessing.eeg.filtering import EEGFilter, FilterType
from preprocessing.eeg.artifact_removal import ArtifactRemoval, ArtifactType
import mne
import numpy as np
import json
import logging
from typing import Dict, List, Optional, Union, Any, Tuple
from datetime import datetime
from database.repositories.study_repository import StudyRepository
from database.repositories.patient_repository import PatientRepository
from backend.services.orchestrator import OrchestrationService
from backend.services.storage import StorageService
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)

class EEGAgent(BaseAgent):
    """
    Agent for processing and analyzing EEG data, including spike detection
    and feature extraction for seizure analysis. Integrates with database
    to validate metadata and store results.
    """
    
    def __init__(self, config: Optional[Dict] = None, orchestration_service: Optional[OrchestrationService] = None):
        super().__init__(name="eeg_agent", config=config)
        self.orchestration_service = orchestration_service or OrchestrationService()
        self.storage_service = StorageService()
        self._initialize_components(config)
        logger.info("EEG Agent initialized with preprocessing modules and database integration")
    
    def _initialize_components(self, config):
        """Initialize all components needed for EEG processing"""
        # Get checkpoint paths from config
        cfg = config or {}
        cnn_transformer_checkpoint = cfg.get('cnn_transformer_checkpoint')
        vae_checkpoint = cfg.get('vae_checkpoint')
        use_ml = cfg.get('use_ml', True)  # Use ML by default

        # Convert string paths to Path objects if provided
        if cnn_transformer_checkpoint:
            cnn_transformer_checkpoint = Path(cnn_transformer_checkpoint)
        if vae_checkpoint:
            vae_checkpoint = Path(vae_checkpoint)

        # Initialize spike detector with ML capabilities
        self.spike_detector = SpikeDetector(
            sampling_rate=cfg.get('sampling_rate', 256),
            threshold=cfg.get('spike_threshold', 3.0),
            use_ml=use_ml,
            cnn_transformer_checkpoint=cnn_transformer_checkpoint,
            vae_checkpoint=vae_checkpoint,
            config=cfg
        )

        self.feature_extractor = EEGFeatureExtractor(config)
        
        # Initialize EEG preprocessing components
        cfg = config or {}
        verbose = cfg.get('verbose', False)
        self.eeg_loader = EEGLoader(
            orchestration_service=self.orchestration_service,
            channels=cfg.get('channels'),
            sfreq=cfg.get('sampling_rate'),
            montage=cfg.get('montage'),
            verbose=verbose
        )
        self.eeg_filter = EEGFilter(verbose=verbose)
        self.artifact_removal = ArtifactRemoval(verbose=verbose)
    
    def load_model(self):
        """Load the model from the specified path - implemented by spike detector module."""
        logger.info("Model loading handled by SpikeDetector module")
        # Model loading is handled by the spike detector module
        pass

    async def process(self, data: Dict[str, Any], study_repo: StudyRepository, patient_repo: PatientRepository, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Process EEG data to extract features and detect abnormalities."""
        recording_uid = data.get('recording_uid')
        self.logger.info(f"Processing EEG data for recording {recording_uid or 'unknown'}")
        
        try:
            # Validate recording_uid
            if not recording_uid:
                raise ValueError("recording_uid is required")
                
            file_data = await study_repo.get_file_info(recording_uid)
            if not file_data or file_data['file_type'] != 'eeg':
                raise ValueError(f"EEG recording with ID {recording_uid} not found")
            
            # Load and preprocess EEG data
            raw = await self._load_eeg_data(data, study_repo)
            if isinstance(raw, dict) and 'error' in raw:
                return raw
                
            preprocessed_raw = self._preprocess_raw(raw, data.get('preprocessing', {}))
            preprocessed_data = preprocessed_raw.get_data()
            sampling_rate = preprocessed_raw.info['sfreq']
            channel_names = preprocessed_raw.ch_names
            
            # Process data based on requested task
            results = self._process_by_task(
                data, preprocessed_data, sampling_rate, channel_names
            )
            
            # Add metadata
            study = await study_repo.get_by_id(data.get('study_id'))
            results['metadata'] = await self._create_metadata(
                data, study, file_data, preprocessed_data, sampling_rate, channel_names
            )
            
            self.logger.info(f"Completed EEG analysis for recording {recording_uid}")
            return results
            
        except Exception as e:
            self.logger.error(f"Error processing EEG data: {str(e)}")
            return {"error": f"Processing failed: {str(e)}"}
    
    async def _load_eeg_data(self, data: Dict[str, Any], study_repo: StudyRepository) -> Union[mne.io.Raw, Dict[str, str]]:
        """Load EEG data from S3 or array"""
        recording_uid = data.get('recording_uid')
        eeg_data = data.get('eeg_data')
        
        if recording_uid:
            try:
                # Get file metadata
                file_data = await study_repo.get_file_info(recording_uid)
                if not file_data:
                    return {"error": f"Recording with ID {recording_uid} not found"}
                
                # Get EegRecording metadata
                eeg_result = await study_repo.db.execute(
                    study_repo.db.query(study_repo.EegRecording).filter(study_repo.EegRecording.recording_uid == recording_uid)
                )
                eeg_recording = eeg_result.scalars().first()
                if not eeg_recording:
                    return {"error": f"EEG recording metadata not found for ID {recording_uid}"}
                
                # Fetch file from S3
                file_content = await self.storage_service.get_file_from_s3(file_data['filepath'])
                raw = self.eeg_loader.load_data(file_content, format='edf')  # Assuming EDF format
                logger.info(f"Successfully loaded EEG data from S3 for recording {recording_uid}")
                
                # Update MNE info with EegRecording metadata
                raw.info['sfreq'] = eeg_recording.sampling_rate or raw.info['sfreq']
                if eeg_recording.channels:
                    raw.ch_names = eeg_recording.channels
                return raw
                
            except Exception as e:
                logger.error(f"Error loading EEG file from S3: {str(e)}")
                return {"error": f"Failed to load EEG file: {str(e)}"}
        elif eeg_data is not None:
            # Create MNE Raw object from numpy array
            if not recording_uid:
                return {"error": "recording_uid required for array input to associate with study"}
                
            # Get EegRecording metadata
            eeg_result = await study_repo.db.execute(
                study_repo.db.query(study_repo.EegRecording).filter(study_repo.EegRecording.recording_uid == recording_uid)
            )
            eeg_recording = eeg_result.scalars().first()
            if not eeg_recording:
                return {"error": f"EEG recording metadata not found for ID {recording_uid}"}
                
            sampling_rate = eeg_recording.sampling_rate or data.get('fs', 250.0)
            channel_names = eeg_recording.channels or data.get('channel_names', [f"CH{i+1}" for i in range(eeg_data.shape[0])])
            
            if not self._validate_eeg_data(eeg_data, sampling_rate, channel_names):
                return {"error": "Invalid EEG data format"}
            
            info = mne.create_info(
                ch_names=channel_names,
                sfreq=sampling_rate,
                ch_types=['eeg'] * len(channel_names)
            )
            
            return mne.io.RawArray(eeg_data, info)
        else:
            return {"error": "No recording_uid or eeg_data provided"}
    
    def _process_by_task(self, data, preprocessed_data, sampling_rate, channel_names):
        """Process EEG data based on the requested task"""
        task = data.get('task', 'analyze')
        results = {}
        
        # Detect spikes if requested
        if task in ['detect_spikes', 'analyze']:
            spike_results = self.spike_detector.detect_spikes(
                preprocessed_data,
                channel_names=channel_names,
                detection_threshold=data.get('spike_threshold', 3.0),
                window_size=data.get('window_size', 0.2),
                method=data.get('detection_method', 'auto')  # 'auto', 'ml', or 'traditional'
            )
            results['spike_detection'] = spike_results
            
            if spike_results.get('spikes'):
                results['spike_characteristics'] = self._characterize_spikes(
                    preprocessed_data, spike_results['spikes'], sampling_rate
                )
        
        # Extract features if requested
        if task in ['extract_features', 'analyze']:
            feature_results = self.feature_extractor.extract_features(
                preprocessed_data,
                sampling_rate=sampling_rate,
                channel_names=channel_names,
                feature_set=data.get('feature_set', 'full'),
                window_length=data.get('window_length', 4.0),
                overlap=data.get('overlap', 0.5)
            )
            results['features'] = feature_results
            
            if data.get('analyze_brain_states', False):
                results['brain_states'] = self._analyze_brain_states(feature_results)
        
        # Assess seizure risk if requested
        if data.get('assess_seizure_risk', False):
            results['seizure_risk'] = self._assess_seizure_risk(
                spike_results=results.get('spike_detection', {}),
                feature_results=results.get('features', {})
            )
        
        return results
    
    def _preprocess_raw(self, raw: mne.io.Raw, preprocessing_params: Dict) -> mne.io.Raw:
        """Apply preprocessing steps to the MNE Raw object"""
        processed_raw = raw.copy()
        
        # Apply filtering if specified
        filter_params = preprocessing_params.get('filter', {})
        if filter_params:
            processed_raw = self._apply_filtering(processed_raw, filter_params)
        
        # Apply artifact removal if specified
        artifact_params = preprocessing_params.get('artifact_removal', {})
        if artifact_params:
            processed_raw = self._apply_artifact_removal(processed_raw, artifact_params)
        
        return processed_raw
    
    def _apply_filtering(self, raw: mne.io.Raw, filter_params: Dict) -> mne.io.Raw:
        """Apply filtering to the raw data"""
        filter_type = filter_params.get('filter_type', 'bandpass')
        l_freq = filter_params.get('l_freq', 1.0)
        h_freq = filter_params.get('h_freq', 40.0)
        notch_freqs = filter_params.get('notch_freqs')
        
        if filter_type == 'bandpass':
            raw = self.eeg_filter.apply_bandpass(raw, l_freq=l_freq, h_freq=h_freq)
        elif filter_type == 'lowpass':
            raw = self.eeg_filter.apply_lowpass(raw, h_freq=h_freq)
        elif filter_type == 'highpass':
            raw = self.eeg_filter.apply_highpass(raw, l_freq=l_freq)
        elif filter_type == 'standard':
            raw = self.eeg_filter.apply_standard_filters(
                raw, bandpass_freq=(l_freq, h_freq), notch_freq=notch_freqs
            )
        
        # Apply additional notch filter if requested
        if notch_freqs and filter_type != 'standard':
            raw = self.eeg_filter.apply_notch(raw, freqs=notch_freqs)
        
        return raw
    
    def _apply_artifact_removal(self, raw: mne.io.Raw, artifact_params: Dict) -> mne.io.Raw:
        """Apply artifact removal to the raw data"""
        artifact_types = artifact_params.get('types', ['BAD_CHANNEL', 'EOG', 'ECG'])
        
        # Convert string artifact types to enum if needed
        artifact_types = [
            ArtifactType(at.lower()) if isinstance(at, str) else at 
            for at in artifact_types
        ]
        
        # Configure artifact removal parameters
        bad_channel_kwargs = {
            'threshold': artifact_params.get('bad_channel_threshold', 0.5),
            'measure': artifact_params.get('bad_channel_measure', 'variance')
        }
        
        ica_kwargs = {
            'n_components': artifact_params.get('ica_components', 0.999),
            'method': artifact_params.get('ica_method', 'fastica'),
            'random_state': artifact_params.get('random_state', 42)
        }
        
        return self.artifact_removal.process(
            raw,
            artifact_types=artifact_types,
            bad_channel_kwargs=bad_channel_kwargs,
            ica_kwargs=ica_kwargs
        )
    
    def _validate_eeg_data(self, eeg_data: np.ndarray, sampling_rate: float, channel_names: List[str]) -> bool:
        """Validate EEG data format"""
        # Basic validation checks
        if not isinstance(eeg_data, np.ndarray):
            logger.error("EEG data must be a numpy array")
            return False
        
        if eeg_data.ndim < 2:
            logger.error("EEG data must have at least 2 dimensions [channels, samples]")
            return False
        
        if len(channel_names) != eeg_data.shape[0]:
            logger.error(f"Channel names count ({len(channel_names)}) doesn't match data shape ({eeg_data.shape[0]})")
            return False
        
        if sampling_rate <= 0:
            logger.error(f"Sampling rate must be positive, got {sampling_rate}")
            return False
        
        # Warning for NaN or Inf values
        if np.isnan(eeg_data).any() or np.isinf(eeg_data).any():
            logger.warning("EEG data contains NaN or Inf values")
        
        return True
    
    def _characterize_spikes(self, eeg_data: np.ndarray, spikes: List[Dict], sampling_rate: float) -> Dict:
        """Characterize detected spikes based on their morphology"""
        characteristics = {
            'average_amplitude': [],
            'average_duration': [],
            'average_slope': [],
            'spike_count_per_channel': [],
            'spike_density': []
        }
        
        if not spikes:
            return characteristics
        
        # Group spikes by channel
        spikes_by_channel = {}
        for spike in spikes:
            channel = spike['channel']
            if channel not in spikes_by_channel:
                spikes_by_channel[channel] = []
            spikes_by_channel[channel].append(spike)
        
        window_samples = int(0.1 * sampling_rate)  # 100 ms window
        total_duration = eeg_data.shape[1] / sampling_rate
        
        for channel, channel_spikes in spikes_by_channel.items():
            self._analyze_channel_spikes(
                eeg_data, channel, channel_spikes, window_samples, 
                sampling_rate, total_duration, characteristics
            )
        
        # Calculate overall statistics
        if characteristics['average_amplitude']:
            characteristics.update({
                'overall_avg_amplitude': np.mean(characteristics['average_amplitude']),
                'overall_avg_duration': np.mean(characteristics['average_duration']),
                'overall_avg_slope': np.mean(characteristics['average_slope']),
                'overall_spike_count': sum(characteristics['spike_count_per_channel']),
                'overall_spike_density': np.mean(characteristics['spike_density'])
            })
        
        return characteristics
    
    def _analyze_channel_spikes(self, eeg_data, channel, spikes, window_samples, 
                               sampling_rate, total_duration, characteristics):
        """Analyze spikes for a specific channel"""
        # Extract spike waveforms
        spike_waveforms = []
        for spike in spikes:
            idx = spike['index']
            start_idx = max(0, idx - window_samples//2)
            end_idx = min(eeg_data.shape[1], idx + window_samples//2)
            if start_idx < eeg_data.shape[1] and end_idx > 0:
                waveform = eeg_data[channel, start_idx:end_idx]
                spike_waveforms.append(waveform)
        
        if not spike_waveforms:
            return
        
        # Calculate metrics
        amplitudes = [np.max(np.abs(waveform)) for waveform in spike_waveforms]
        avg_amplitude = np.mean(amplitudes)
        
        # Calculate durations
        durations = []
        for waveform in spike_waveforms:
            threshold = np.max(np.abs(waveform)) * 0.5
            above_threshold = np.abs(waveform) > threshold
            if np.any(above_threshold):
                duration = np.sum(above_threshold) / sampling_rate
                durations.append(duration)
        avg_duration = np.mean(durations) if durations else 0
        
        # Calculate slopes
        slopes = []
        for waveform in spike_waveforms:
            diff = np.diff(waveform)
            max_slope = np.max(np.abs(diff)) * sampling_rate
            slopes.append(max_slope)
        avg_slope = np.mean(slopes) if slopes else 0
        
        # Add to characteristics
        characteristics['average_amplitude'].append(avg_amplitude)
        characteristics['average_duration'].append(avg_duration)
        characteristics['average_slope'].append(avg_slope)
        characteristics['spike_count_per_channel'].append(len(spikes))
        characteristics['spike_density'].append(len(spikes) / total_duration)
    
    def _analyze_brain_states(self, feature_results: Dict) -> Dict:
        """Analyze brain states based on extracted features"""
        brain_states = {
            'state_transitions': [],
            'dominant_state': '',
            'state_proportions': {}
        }
        
        if 'band_powers' not in feature_results:
            return brain_states
        
        band_powers = feature_results['band_powers']
        
        # Calculate frequency band ratios
        alpha_beta_ratio = self._safe_divide(band_powers['alpha'], band_powers['beta'])
        theta_beta_ratio = self._safe_divide(band_powers['theta'], band_powers['beta'])
        delta_beta_ratio = self._safe_divide(band_powers['delta'], band_powers['beta'])
        
        # Classify brain states
        states = self._classify_brain_states(delta_beta_ratio, theta_beta_ratio, alpha_beta_ratio)
        
        # Analyze state transitions and proportions
        transitions = [(states[i-1], states[i]) for i in range(1, len(states)) if states[i] != states[i-1]]
        
        state_names = {0: 'Awake', 1: 'Drowsy', 2: 'Light_Sleep', 3: 'Deep_Sleep'}
        state_counts = np.bincount(states, minlength=4)
        total_epochs = len(states)
        
        state_proportions = {state_names[i]: count / total_epochs for i, count in enumerate(state_counts)}
        dominant_state = state_names[np.argmax(state_counts)]
        
        brain_states['state_transitions'] = transitions
        brain_states['dominant_state'] = dominant_state
        brain_states['state_proportions'] = state_proportions
        
        return brain_states
    
    def _safe_divide(self, numerator, denominator):
        """Safely divide arrays, avoiding division by zero"""
        result = np.zeros_like(numerator)
        mask = denominator != 0
        result[mask] = numerator[mask] / denominator[mask]
        return result
    
    def _classify_brain_states(self, delta_beta_ratio, theta_beta_ratio, alpha_beta_ratio):
        """Classify brain states based on frequency band ratios"""
        states = np.zeros(len(alpha_beta_ratio), dtype=int)
        
        for i in range(len(states)):
            if delta_beta_ratio[i] > 5.0:
                states[i] = 3  # Deep sleep
            elif theta_beta_ratio[i] > 2.0:
                states[i] = 2  # Light sleep
            elif alpha_beta_ratio[i] > 1.5:
                states[i] = 1  # Drowsy
            else:
                states[i] = 0  # Awake
                
        return states
    
    def _assess_seizure_risk(self, spike_results: Dict, feature_results: Dict) -> Dict:
        """Assess seizure risk based on spike detection and feature results"""
        risk_factors = []
        risk_score = 0.0
        
        # Check spike density
        if 'overall_spike_density' in spike_results:
            spike_density = spike_results['overall_spike_density']
            if spike_density > 1.0:
                risk_factors.append(f"High spike density: {spike_density:.2f} spikes/sec")
                risk_score += 0.3
            elif spike_density > 0.5:
                risk_factors.append(f"Moderate spike density: {spike_density:.2f} spikes/sec")
                risk_score += 0.15
        
        # Check band power ratios
        if 'band_power_ratios' in feature_results:
            ratios = feature_results['band_power_ratios']
            if 'theta_beta' in ratios and np.mean(ratios['theta_beta']) > 3.0:
                risk_factors.append("Elevated theta/beta ratio")
                risk_score += 0.2
            
            if 'delta_theta' in ratios and np.mean(ratios['delta_theta']) > 2.5:
                risk_factors.append("Elevated delta/theta ratio")
                risk_score += 0.15
        
        # Check HFOs and asymmetry
        if 'high_freq_power' in feature_results and np.mean(feature_results['high_freq_power']) > 0.5:
            risk_factors.append("Presence of high frequency oscillations")
            risk_score += 0.25
        
        if 'asymmetry' in feature_results and np.max(feature_results['asymmetry']) > 0.6:
            risk_factors.append("Significant hemispheric asymmetry")
            risk_score += 0.2
        
        # Determine risk level and actions
        risk_level, recommended_actions, confidence = self._determine_risk_level(risk_score)
        
        return {
            'risk_level': risk_level,
            'risk_factors': risk_factors,
            'confidence': confidence,
            'recommended_actions': recommended_actions,
            'risk_score': risk_score
        }
    
    def _determine_risk_level(self, risk_score):
        """Determine risk level based on risk score"""
        if risk_score > 0.6:
            return "high", [
                "Consult with neurologist immediately",
                "Consider video EEG monitoring",
                "Review medication compliance"
            ], min(0.9, 0.5 + risk_score / 2)
        elif risk_score > 0.3:
            return "moderate", [
                "Schedule follow-up with neurologist",
                "Monitor for clinical seizures",
                "Review medication regimen"
            ], min(0.8, 0.4 + risk_score / 2)
        else:
            return "low", [
                "Continue routine monitoring",
                "No immediate action required"
            ], min(0.7, 0.3 + risk_score / 2)
    
    async def _create_metadata(self, data, study, file_data, eeg_data, sampling_rate, channel_names):
        """Create metadata for the processing results"""
        return {
            'patient_id': study.patient_id,
            'study_id': str(study.id),
            'recording_uid': data.get('recording_uid'),
            'recording_duration': len(eeg_data[0]) / sampling_rate,
            'channel_count': len(channel_names),
            'sampling_rate': sampling_rate,
            'acquisition_date': study.acquisition_date.isoformat() if study.acquisition_date else None,
            'processing_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'preprocessing_applied': self._get_preprocessing_summary(data.get('preprocessing', {}))
        }
    
    def _get_preprocessing_summary(self, preprocessing_params: Dict) -> Dict:
        """Generate a summary of the preprocessing steps applied"""
        summary = {}
        
        # Summarize filtering
        filter_params = preprocessing_params.get('filter', {})
        if filter_params:
            summary['filtering'] = {
                'type': filter_params.get('filter_type', 'bandpass'),
                'l_freq': filter_params.get('l_freq'),
                'h_freq': filter_params.get('h_freq'),
                'notch_freqs': filter_params.get('notch_freqs')
            }
        
        # Summarize artifact removal
        artifact_params = preprocessing_params.get('artifact_removal', {})
        if artifact_params:
            summary['artifact_removal'] = {
                'types': artifact_params.get('types', []),
                'bad_channel_threshold': artifact_params.get('bad_channel_threshold')
            }
        
        return summary