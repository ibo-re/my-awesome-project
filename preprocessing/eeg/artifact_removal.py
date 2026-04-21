"""
EEG artifact removal module.

Provides simplified methods for detecting and removing common EEG artifacts.
"""

import mne
import numpy as np
from enum import Enum
from typing import Dict, List, Optional, Union, Tuple
from mne.preprocessing import ICA
from scipy import signal


class ArtifactType(Enum):
    """Types of artifacts that can be detected and removed."""
    MUSCLE = 'muscle'
    EOG = 'eog'  # Eye blinks/movements
    ECG = 'ecg'  # Cardiac
    LINE_NOISE = 'line_noise'
    MOVEMENT = 'movement'
    BAD_CHANNEL = 'bad_channel'


class ArtifactRemoval:
    """
    Simplified class for detecting and removing artifacts from EEG data.
    """
    
    def __init__(self, verbose: bool = False):
        """Initialize the artifact removal processor."""
        self.verbose = verbose
        self.ica = None
    
    def _log(self, message: str):
        """Log a message if verbose mode is enabled."""
        if self.verbose:
            print(message)
    
    def process(self, raw: mne.io.Raw, 
                artifact_types: List[Union[ArtifactType, str]] = None,
                bad_channel_kwargs: Dict = None,
                ica_kwargs: Dict = None) -> mne.io.Raw:
        """
        Main processing pipeline to detect and remove artifacts.
        
        Args:
            raw: Raw EEG data
            artifact_types: Types of artifacts to remove (default: all types)
            bad_channel_kwargs: Parameters for bad channel detection
            ica_kwargs: Parameters for ICA-based artifact removal
            
        Returns:
            Cleaned EEG data
        """
        # Create a copy to avoid modifying the original
        raw_cleaned = raw.copy()
        
        # Default parameters
        if artifact_types is None:
            artifact_types = list(ArtifactType)
        
        # Convert string types to enum if needed
        artifact_types = [ArtifactType(at) if isinstance(at, str) else at 
                          for at in artifact_types]
        
        # Set default parameters
        if bad_channel_kwargs is None:
            bad_channel_kwargs = {'threshold': 0.5, 'measure': 'variance'}
        
        if ica_kwargs is None:
            ica_kwargs = {'n_components': 0.999, 'method': 'fastica', 'random_state': 42}
            
        # Process bad channels if needed
        if ArtifactType.BAD_CHANNEL in artifact_types:
            self._log("Processing bad channels...")
            raw_cleaned = self._process_bad_channels(raw_cleaned, **bad_channel_kwargs)
        
        # Process ICA-based artifacts
        ica_types = [at for at in artifact_types if at in 
                     [ArtifactType.MUSCLE, ArtifactType.EOG, ArtifactType.ECG]]
        
        if ica_types:
            self._log(f"Processing ICA-based artifacts: {[at.value for at in ica_types]}")
            raw_cleaned = self._process_ica_artifacts(raw_cleaned, ica_types, **ica_kwargs)
        
        return raw_cleaned
    
    def _process_bad_channels(self, raw: mne.io.Raw, 
                             threshold: float = 0.5,
                             measure: str = 'variance',
                             interpolate: bool = True) -> mne.io.Raw:
        """Process and handle bad channels."""
        # Detect bad channels
        bad_channels = self._detect_bad_channels(raw, threshold, measure)
        
        # Mark detected channels as bad
        raw_marked = raw.copy()
        existing_bads = raw_marked.info['bads']
        new_bads = [ch for ch in bad_channels 
                   if ch in raw_marked.ch_names and ch not in existing_bads]
        
        if new_bads:
            raw_marked.info['bads'].extend(new_bads)
            self._log(f"Marked {len(new_bads)} channels as bad: {new_bads}")
        
        # Interpolate if requested
        if interpolate and raw_marked.info['bads']:
            # Check requirements for interpolation
            if len(raw_marked.ch_names) - len(raw_marked.info['bads']) < 4:
                self._log("Not enough good channels for interpolation (minimum 4 required)")
                return raw_marked
            
            if raw_marked.info['dig'] is None and raw_marked.get_montage() is None:
                self._log("Cannot interpolate without channel positions. Set a montage first.")
                return raw_marked
            
            self._log(f"Interpolating {len(raw_marked.info['bads'])} bad channels...")
            raw_marked.interpolate_bads(reset_bads=True)
        
        return raw_marked
    
    def _detect_bad_channels(self, raw: mne.io.Raw, 
                            threshold: float = 0.5,
                            measure: str = 'variance',
                            picks: str = 'eeg') -> List[str]:
        """Detect bad channels using the specified measure."""
        self._log(f"Detecting bad channels using {measure} measure...")
        
        # Get channel data
        ch_names = raw.ch_names
        if picks:
            picks_idx = mne.pick_types(raw.info, **{picks: True})
            ch_names = [raw.ch_names[idx] for idx in picks_idx]
        
        data = raw.get_data(picks=picks)
        
        # Detect using the specified measure
        if measure == 'variance':
            var = np.var(data, axis=1)
            z_scores = (var - np.mean(var)) / np.std(var)
            bad_idx = np.where(np.abs(z_scores) > threshold)[0]
            
        elif measure == 'correlation':
            corr = np.corrcoef(data)
            avg_corr = np.mean(corr, axis=1)
            z_scores = (avg_corr - np.mean(avg_corr)) / np.std(avg_corr)
            bad_idx = np.where(z_scores < -threshold)[0]
            
        elif measure == 'amplitude':
            peak_to_peak = np.ptp(data, axis=1)
            z_scores = (peak_to_peak - np.mean(peak_to_peak)) / np.std(peak_to_peak)
            bad_idx = np.where(np.abs(z_scores) > threshold)[0]
            
        else:
            raise ValueError(f"Unknown measure: {measure}. Use 'variance', 'correlation', or 'amplitude'")
        
        bad_channels = [ch_names[idx] for idx in bad_idx]
        self._log(f"Detected {len(bad_channels)} bad channels: {bad_channels}")
        
        return bad_channels
    
    def _process_ica_artifacts(self, raw: mne.io.Raw,
                              artifact_types: List[ArtifactType],
                              n_components: Union[int, float] = 0.999,
                              method: str = 'fastica',
                              random_state: int = 42,
                              filter_raw: bool = True,
                              l_freq: float = 1.0,
                              h_freq: float = 40.0) -> mne.io.Raw:
        """Process and remove artifacts using ICA."""
        # Setup and fit ICA
        self._log("Setting up and fitting ICA...")
        
        # Create and configure ICA
        ica = ICA(n_components=n_components, method=method, 
                 random_state=random_state, verbose=self.verbose)
        
        # Filter data for ICA if requested
        if filter_raw:
            filt_raw = raw.copy()
            filt_raw.filter(l_freq=l_freq, h_freq=h_freq)
        else:
            filt_raw = raw
        
        # Fit ICA
        ica.fit(filt_raw, picks='eeg', reject=dict(eeg=200e-6))
        self.ica = ica
        
        # Process each artifact type
        exclude_components = []
        
        for artifact_type in artifact_types:
            if artifact_type == ArtifactType.EOG:
                eog_idx, _ = ica.find_bads_eog(raw, threshold=3.0)
                self._log(f"Found {len(eog_idx)} EOG components: {eog_idx}")
                exclude_components.extend(eog_idx)
                
            elif artifact_type == ArtifactType.ECG:
                ecg_idx, _ = ica.find_bads_ecg(raw, threshold=3.0)
                self._log(f"Found {len(ecg_idx)} ECG components: {ecg_idx}")
                exclude_components.extend(ecg_idx)
                
            elif artifact_type == ArtifactType.MUSCLE:
                muscle_idx = self._find_muscle_components(ica, threshold=0.5)
                self._log(f"Found {len(muscle_idx)} muscle components: {muscle_idx}")
                exclude_components.extend(muscle_idx)
        
        # Remove duplicates
        exclude_components = sorted(list(set(exclude_components)))
        
        # Apply ICA to remove artifacts
        if exclude_components:
            self._log(f"Applying ICA to remove {len(exclude_components)} components: {exclude_components}")
            ica.exclude = exclude_components
            raw_cleaned = ica.apply(raw.copy())
            return raw_cleaned
        else:
            self._log("No components found to exclude")
            return raw.copy()
    
    def _find_muscle_components(self, ica: ICA, threshold: float = 0.5) -> List[int]:
        """Find ICA components related to muscle activity."""
        # Get component data
        components = ica.get_sources().get_data()
        sfreq = ica.info['sfreq']
        
        # Compute power spectra
        f, psd = signal.welch(components, sfreq, nperseg=2048)
        
        # Find high-frequency components
        muscle_indices = []
        high_freq_mask = (f > 20) & (f < 100)
        low_freq_mask = (f > 1) & (f < 15)
        
        for i in range(components.shape[0]):
            high_freq_power = np.mean(psd[i, high_freq_mask])
            low_freq_power = np.mean(psd[i, low_freq_mask])
            ratio = high_freq_power / low_freq_power
            
            if ratio > threshold:
                muscle_indices.append(i)
        
        return muscle_indices