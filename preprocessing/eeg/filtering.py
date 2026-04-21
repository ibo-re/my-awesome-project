"""
EEG signal filtering module.
"""

import mne
import numpy as np
from typing import Optional, Union, Tuple, List
from enum import Enum


class FilterType(Enum):
    """Filter types available for EEG preprocessing."""
    BANDPASS = 'bandpass'
    LOWPASS = 'lowpass'
    HIGHPASS = 'highpass'
    NOTCH = 'notch'
    BAND_STOP = 'bandstop'


class EEGFilter:
    """
    Class for filtering EEG data.
    
    Provides methods for various types of filtering (bandpass, notch, etc.)
    using MNE's filtering capabilities.
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize the EEG filter.
        
        Args:
            verbose: Whether to print verbose output.
        """
        self.verbose = verbose
    
    def apply_filter(self, 
                    raw: mne.io.Raw, 
                    filter_type: Union[FilterType, str],
                    l_freq: Optional[float] = None, 
                    h_freq: Optional[float] = None,
                    picks: Optional[Union[str, List[str]]] = None,
                    filter_length: str = 'auto',
                    method: str = 'fir',
                    phase: str = 'zero',
                    fir_window: str = 'hamming',
                    fir_design: str = 'firwin',
                    skip_by_annotation: Optional[Union[str, List[str]]] = ('edge', 'bad_acq_skip')) -> mne.io.Raw:
        """
        Apply a filter to the EEG data.
        
        Args:
            raw: Raw EEG data.
            filter_type: Type of filter to apply.
            l_freq: Lower cutoff frequency in Hz. Set to None to disable.
            h_freq: Higher cutoff frequency in Hz. Set to None to disable.
            picks: Channels to include in filtering. None for all channels.
            filter_length: Length of the FIR filter in samples ('auto' or specific length).
            method: Filtering method ('fir' or 'iir').
            phase: Phase of the filter ('zero' or 'zero-double').
            fir_window: Window function for FIR filter.
            fir_design: FIR design method.
            skip_by_annotation: Annotations to skip during filtering.
            
        Returns:
            mne.io.Raw: Filtered EEG data.
        """
        if isinstance(filter_type, str):
            try:
                filter_type = FilterType(filter_type)
            except ValueError:
                valid_types = [ft.value for ft in FilterType]
                raise ValueError(f"Invalid filter type: {filter_type}. Valid types: {valid_types}")
        
        # Create a copy to avoid modifying the original
        filtered = raw.copy()
        
        if self.verbose:
            print(f"Applying {filter_type.value} filter to EEG data")
            
            if l_freq is not None:
                print(f"  Lower cutoff: {l_freq} Hz")
            if h_freq is not None:
                print(f"  Upper cutoff: {h_freq} Hz")
        
        if filter_type == FilterType.NOTCH:
            filtered.notch_filter(
                freqs=l_freq,  # For notch, l_freq is the frequency to filter out
                picks=picks,
                filter_length=filter_length,
                method=method,
                phase=phase,
                fir_window=fir_window,
                fir_design=fir_design,
                verbose=self.verbose,
                skip_by_annotation=skip_by_annotation
            )
        else:
            filtered.filter(
                l_freq=l_freq,
                h_freq=h_freq,
                picks=picks,
                filter_length=filter_length,
                method=method,
                phase=phase,
                fir_window=fir_window,
                fir_design=fir_design,
                verbose=self.verbose,
                skip_by_annotation=skip_by_annotation
            )
        
        return filtered
    
    def apply_bandpass(self, 
                      raw: mne.io.Raw, 
                      l_freq: float, 
                      h_freq: float,
                      **kwargs) -> mne.io.Raw:
        """
        Apply a bandpass filter to the EEG data.
        
        Args:
            raw: Raw EEG data.
            l_freq: Lower cutoff frequency in Hz.
            h_freq: Higher cutoff frequency in Hz.
            **kwargs: Additional arguments for filtering.
            
        Returns:
            mne.io.Raw: Filtered EEG data.
        """
        return self.apply_filter(raw, FilterType.BANDPASS, l_freq=l_freq, h_freq=h_freq, **kwargs)
    
    def apply_lowpass(self, 
                     raw: mne.io.Raw, 
                     h_freq: float, 
                     **kwargs) -> mne.io.Raw:
        """
        Apply a lowpass filter to the EEG data.
        
        Args:
            raw: Raw EEG data.
            h_freq: Cutoff frequency in Hz.
            **kwargs: Additional arguments for filtering.
            
        Returns:
            mne.io.Raw: Filtered EEG data.
        """
        return self.apply_filter(raw, FilterType.LOWPASS, l_freq=None, h_freq=h_freq, **kwargs)
    
    def apply_highpass(self, 
                      raw: mne.io.Raw, 
                      l_freq: float, 
                      **kwargs) -> mne.io.Raw:
        """
        Apply a highpass filter to the EEG data.
        
        Args:
            raw: Raw EEG data.
            l_freq: Cutoff frequency in Hz.
            **kwargs: Additional arguments for filtering.
            
        Returns:
            mne.io.Raw: Filtered EEG data.
        """
        return self.apply_filter(raw, FilterType.HIGHPASS, l_freq=l_freq, h_freq=None, **kwargs)
    
    def apply_notch(self, 
                   raw: mne.io.Raw, 
                   freqs: Union[float, List[float]], 
                   **kwargs) -> mne.io.Raw:
        """
        Apply a notch filter to the EEG data.
        
        Args:
            raw: Raw EEG data.
            freqs: Frequency or frequencies to filter out (e.g., 50 Hz for line noise).
            **kwargs: Additional arguments for filtering.
            
        Returns:
            mne.io.Raw: Filtered EEG data.
        """
        return self.apply_filter(raw, FilterType.NOTCH, l_freq=freqs, **kwargs)
    
    def apply_standard_filters(self, 
                             raw: mne.io.Raw,
                             bandpass_freq: Tuple[float, float] = (1.0, 40.0),
                             notch_freq: Optional[Union[float, List[float]]] = 50.0,
                             **kwargs) -> mne.io.Raw:
        """
        Apply standard filtering to EEG data (bandpass + optional notch).
        
        Args:
            raw: Raw EEG data.
            bandpass_freq: Tuple of (low_cutoff, high_cutoff) in Hz for bandpass.
            notch_freq: Frequency to notch filter (typically line noise, e.g., 50 Hz).
                        Set to None to skip notch filtering.
            **kwargs: Additional arguments for filtering.
            
        Returns:
            mne.io.Raw: Filtered EEG data.
        """
        filtered = self.apply_bandpass(raw, l_freq=bandpass_freq[0], h_freq=bandpass_freq[1], **kwargs)
        
        if notch_freq is not None:
            filtered = self.apply_notch(filtered, freqs=notch_freq, **kwargs)
        
        return filtered