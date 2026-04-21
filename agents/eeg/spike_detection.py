import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from scipy import signal
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class SpikeDetector:
    """
    Spike and seizure detection class for EEG analysis.
    Supports both traditional signal processing and ML-based detection.
    """

    def __init__(self,
                 sampling_rate: int = 256,
                 threshold: float = 3.0,
                 use_ml: bool = True,
                 cnn_transformer_checkpoint: Optional[Path] = None,
                 vae_checkpoint: Optional[Path] = None,
                 config: Optional[Dict] = None):
        """
        Initialize spike detector with parameters.

        Args:
            sampling_rate: Sampling rate in Hz
            threshold: Threshold for traditional spike detection
            use_ml: Whether to use ML models for detection
            cnn_transformer_checkpoint: Path to CNN-Transformer checkpoint
            vae_checkpoint: Path to VAE checkpoint
            config: Additional configuration dictionary
        """
        self.sampling_rate = sampling_rate
        self.threshold = threshold
        self.window_size = 200
        self.min_distance = 100
        self.use_ml = use_ml

        # Initialize ML inference if requested
        self.ml_inference = None
        if use_ml:
            try:
                from .ml_inference import EEGMLInference
                self.ml_inference = EEGMLInference(
                    cnn_transformer_checkpoint=cnn_transformer_checkpoint,
                    vae_checkpoint=vae_checkpoint
                )
                logger.info("ML-based spike detection enabled")
            except Exception as e:
                logger.warning(f"Failed to initialize ML inference: {str(e)}. Falling back to traditional methods.")
                self.use_ml = False

    def detect_spikes(self, eeg_data: np.ndarray,
                     channel_names: Optional[List[str]] = None,
                     detection_threshold: Optional[float] = None,
                     window_size: Optional[float] = None,
                     method: str = 'auto') -> Dict:
        """
        Detect spikes in EEG data using the configured method.

        Args:
            eeg_data: EEG data array with shape (n_channels, n_samples)
            channel_names: List of channel names
            detection_threshold: Threshold for spike detection
            window_size: Window size for detection
            method: 'auto', 'ml', or 'traditional'

        Returns:
            Dictionary containing spike detection results
        """
        threshold = detection_threshold or self.threshold

        # Determine method
        if method == 'auto':
            method = 'ml' if (self.use_ml and self.ml_inference) else 'traditional'

        if method == 'ml' and self.ml_inference:
            logger.info("Using ML-based seizure detection")
            return self._detect_ml(eeg_data, channel_names)
        else:
            logger.info("Using traditional spike detection")
            return self._detect_traditional(eeg_data, channel_names, threshold)

    def _detect_ml(self, eeg_data: np.ndarray,
                   channel_names: Optional[List[str]] = None) -> Dict:
        """Detect spikes using ML models."""
        try:
            # Run ML inference
            ml_results = self.ml_inference.analyze(
                eeg_data,
                sampling_rate=self.sampling_rate,
                detect_anomaly=True
            )

            # Format results to match expected output
            results = {
                'method': 'ml',
                'seizure_detection': ml_results.get('seizure_detection', {}),
                'anomaly_detection': ml_results.get('anomaly_detection', {}),
                'combined_risk': ml_results.get('combined_risk', {}),
                'spikes': self._extract_spikes_from_ml(ml_results, eeg_data, channel_names)
            }

            return results

        except Exception as e:
            logger.error(f"ML detection failed: {str(e)}. Falling back to traditional method.")
            return self._detect_traditional(eeg_data, channel_names, self.threshold)

    def _detect_traditional(self, eeg_data: np.ndarray,
                           channel_names: Optional[List[str]] = None,
                           threshold: float = 3.0) -> Dict:
        """Detect spikes using traditional signal processing."""
        return detect_spikes(
            eeg_data=eeg_data,
            sampling_rate=self.sampling_rate,
            threshold=threshold,
            window_size=self.window_size,
            min_distance=self.min_distance,
            channels=channel_names
        )

    def _extract_spikes_from_ml(self, ml_results: Dict,
                                eeg_data: np.ndarray,
                                channel_names: Optional[List[str]] = None) -> List[Dict]:
        """Extract spike information from ML results."""
        spikes = []

        # Get seizure detection results
        seizure_det = ml_results.get('seizure_detection', {})
        if seizure_det.get('predicted_class', 0) >= 1:  # Preictal or Ictal
            # Mark the entire segment as containing spikes
            spikes.append({
                'type': 'ml_detection',
                'state': seizure_det.get('class_name', 'unknown'),
                'confidence': seizure_det.get('confidence', 0.0),
                'probabilities': seizure_det.get('probabilities', []),
                'duration': eeg_data.shape[1] / self.sampling_rate
            })

        # Get anomaly detection results
        anomaly_det = ml_results.get('anomaly_detection', {})
        if anomaly_det.get('is_anomaly', False):
            spikes.append({
                'type': 'anomaly',
                'reconstruction_error': anomaly_det.get('reconstruction_error', 0.0),
                'threshold': anomaly_det.get('threshold', 0.0)
            })

        return spikes

def detect_spikes(
    eeg_data: np.ndarray, 
    sampling_rate: int = 256,
    threshold: float = 3.0,
    window_size: int = 200,
    min_distance: int = 100,
    channels: Optional[List[str]] = None
) -> Dict[str, Union[np.ndarray, List[Dict[str, Union[int, float]]]]]:
    """
    Detect spikes in EEG data using amplitude thresholding and morphology.
    
    Args:
        eeg_data: Raw EEG data array with shape (n_channels, n_samples)
        sampling_rate: Sampling rate in Hz
        threshold: Threshold for spike detection in standard deviations
        window_size: Size of the window for local standardization
        min_distance: Minimum distance between spikes in samples
        channels: List of channel names corresponding to eeg_data rows
    
    Returns:
        Dictionary containing:
            - spike_indices: Array of indices where spikes were detected
            - spike_info: List of dictionaries with spike information
    """
    if channels is None:
        channels = [f"Channel_{i}" for i in range(eeg_data.shape[0])]
    
    spike_indices = []
    spike_info = []
    
    for ch_idx, channel in enumerate(channels):
        # Extract channel data
        ch_data = eeg_data[ch_idx, :]
        
        # Apply bandpass filter (0.5 - 70 Hz) to remove noise
        b, a = signal.butter(4, [0.5, 70], btype='bandpass', fs=sampling_rate)
        filtered = signal.filtfilt(b, a, ch_data)
        
        # Compute local z-score
        z_scores = np.zeros_like(filtered)
        for i in range(len(filtered)):
            start = max(0, i - window_size // 2)
            end = min(len(filtered), i + window_size // 2)
            window = filtered[start:end]
            mean = np.mean(window)
            std = np.std(window)
            if std > 0:
                z_scores[i] = (filtered[i] - mean) / std
        
        # Find peaks above threshold
        peaks, _ = signal.find_peaks(np.abs(z_scores), height=threshold, distance=min_distance)
        
        # Collect spike information
        for peak in peaks:
            spike_indices.append(peak)
            spike_info.append({
                "channel": channel,
                "channel_index": ch_idx,
                "sample": int(peak),
                "time": peak / sampling_rate,
                "amplitude": float(ch_data[peak]),
                "z_score": float(z_scores[peak])
            })
    
    # Sort spikes by time
    spike_info = sorted(spike_info, key=lambda x: x["time"])
    
    return {
        "spike_indices": np.array(spike_indices),
        "spike_info": spike_info
    }

def detect_seizures(
    eeg_data: np.ndarray,
    sampling_rate: int = 256,
    window_size: int = 5,  # seconds
    overlap: float = 0.5,  # 50% overlap
    threshold: float = 0.7,
    min_duration: float = 3.0,  # seconds
    channels: Optional[List[str]] = None
) -> Dict[str, Union[List[Dict[str, Union[int, float]]], float]]:
    """
    Detect seizure events in EEG data using frequency-domain analysis.
    
    Args:
        eeg_data: Raw EEG data array with shape (n_channels, n_samples)
        sampling_rate: Sampling rate in Hz
        window_size: Size of the analysis window in seconds
        overlap: Overlap between consecutive windows (0-1)
        threshold: Probability threshold for seizure detection
        min_duration: Minimum seizure duration in seconds
        channels: List of channel names corresponding to eeg_data rows
    
    Returns:
        Dictionary containing:
            - seizures: List of dictionaries with seizure information
            - probability: Seizure probability time series
    """
    if channels is None:
        channels = [f"Channel_{i}" for i in range(eeg_data.shape[0])]
    
    n_channels, n_samples = eeg_data.shape
    
    # Calculate window parameters
    window_samples = int(window_size * sampling_rate)
    step_samples = int(window_samples * (1 - overlap))
    n_windows = (n_samples - window_samples) // step_samples + 1
    
    # Pre-allocate probability array
    probability = np.zeros(n_windows)
    
    # Extract features for each window
    for win_idx in range(n_windows):
        start = win_idx * step_samples
        end = start + window_samples
        
        # Extract window data
        window_data = eeg_data[:, start:end]
        
        # Compute power in different frequency bands
        # Delta (0.5-4 Hz), Theta (4-8 Hz), Alpha (8-13 Hz), Beta (13-30 Hz), Gamma (30-100 Hz)
        delta_power = np.zeros(n_channels)
        theta_power = np.zeros(n_channels)
        alpha_power = np.zeros(n_channels)
        beta_power = np.zeros(n_channels)
        gamma_power = np.zeros(n_channels)
        
        for ch_idx in range(n_channels):
            ch_data = window_data[ch_idx, :]
            
            # Calculate power spectral density
            freqs, psd = signal.welch(ch_data, fs=sampling_rate, nperseg=min(window_samples, 512))
            
            # Calculate power in each band
            delta_idx = np.logical_and(freqs >= 0.5, freqs < 4)
            theta_idx = np.logical_and(freqs >= 4, freqs < 8)
            alpha_idx = np.logical_and(freqs >= 8, freqs < 13)
            beta_idx = np.logical_and(freqs >= 13, freqs < 30)
            gamma_idx = np.logical_and(freqs >= 30, freqs <= 100)
            
            delta_power[ch_idx] = np.sum(psd[delta_idx])
            theta_power[ch_idx] = np.sum(psd[theta_idx])
            alpha_power[ch_idx] = np.sum(psd[alpha_idx])
            beta_power[ch_idx] = np.sum(psd[beta_idx])
            gamma_power[ch_idx] = np.sum(psd[gamma_idx])
        
        # Seizure detection logic
        # High theta/delta ratio and high beta/alpha ratio are indicative of seizures
        theta_delta_ratio = np.mean(theta_power / (delta_power + 1e-6))
        beta_alpha_ratio = np.mean(beta_power / (alpha_power + 1e-6))
        
        # Calculate probability (simplified model)
        # In a real system, this would be replaced with a trained classifier
        probability[win_idx] = (0.3 * theta_delta_ratio + 0.7 * beta_alpha_ratio) / 2
    
    # Threshold probability to detect seizure events
    seizure_mask = probability > threshold
    
    # Find contiguous seizure segments
    seizures = []
    if np.any(seizure_mask):
        # Find start and end of each seizure
        changes = np.diff(np.concatenate(([0], seizure_mask.astype(int), [0])))
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0] - 1
        
        # Calculate duration and keep only long enough seizures
        for start, end in zip(starts, ends):
            duration = (end - start + 1) * step_samples / sampling_rate
            if duration >= min_duration:
                seizure_start_time = start * step_samples / sampling_rate
                seizure_end_time = (end * step_samples + window_samples) / sampling_rate
                
                seizures.append({
                    "start_time": float(seizure_start_time),
                    "end_time": float(seizure_end_time),
                    "duration": float(duration),
                    "start_sample": int(start * step_samples),
                    "end_sample": int(end * step_samples + window_samples),
                    "max_probability": float(np.max(probability[start:end+1]))
                })
    
    return {
        "seizures": seizures,
        "probability": list(probability)
    }