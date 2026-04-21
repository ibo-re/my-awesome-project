import numpy as np
from scipy import signal
import pywt
import pandas as pd


class EEGFeatureExtractor:
    """
    Extracts features from EEG signals for analysis and classification.
    """
    
    def __init__(self, sampling_rate=256):
        """
        Initialize the feature extractor.
        
        Args:
            sampling_rate: The sampling rate of the EEG signal in Hz
        """
        self.sampling_rate = sampling_rate
        self.frequency_bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 100)
        }
    
    def extract_all_features(self, eeg_signal, window_size=2):
        """
        Extract all available features from an EEG signal.
        
        Args:
            eeg_signal: NumPy array with shape (channels, samples)
            window_size: Window size in seconds for feature extraction
            
        Returns:
            DataFrame containing all extracted features
        """
        features = {}
        
        # Time domain features
        features.update(self.extract_time_domain_features(eeg_signal))
        
        # Frequency domain features
        features.update(self.extract_frequency_domain_features(eeg_signal))
        
        # Time-frequency features
        features.update(self.extract_wavelet_features(eeg_signal))
        
        # Connectivity features
        features.update(self.extract_connectivity_features(eeg_signal))
        
        return pd.DataFrame(features)
    
    def extract_time_domain_features(self, eeg_signal):
        """
        Extract time domain features from EEG signal.
        
        Args:
            eeg_signal: NumPy array with shape (channels, samples)
            
        Returns:
            Dictionary of time domain features
        """
        features = {}
        num_channels = eeg_signal.shape[0]
        
        for ch in range(num_channels):
            channel_data = eeg_signal[ch]
            
            # Statistical features
            features[f'mean_ch{ch}'] = np.mean(channel_data)
            features[f'std_ch{ch}'] = np.std(channel_data)
            features[f'var_ch{ch}'] = np.var(channel_data)
            features[f'skew_ch{ch}'] = signal.measurements.skewness(channel_data)
            features[f'kurtosis_ch{ch}'] = signal.measurements.kurtosis(channel_data)
            
            # Hjorth parameters
            activity = np.var(channel_data)
            mobility = np.sqrt(np.var(np.diff(channel_data)) / activity)
            complexity = np.sqrt(np.var(np.diff(np.diff(channel_data))) / np.var(np.diff(channel_data))) / mobility
            
            features[f'hjorth_activity_ch{ch}'] = activity
            features[f'hjorth_mobility_ch{ch}'] = mobility
            features[f'hjorth_complexity_ch{ch}'] = complexity
            
            # Zero crossing rate
            zero_crossings = np.where(np.diff(np.signbit(channel_data)))[0].size
            features[f'zero_crossing_rate_ch{ch}'] = zero_crossings / len(channel_data)
        
        return features
    
    def extract_frequency_domain_features(self, eeg_signal):
        """
        Extract frequency domain features from EEG signal.
        
        Args:
            eeg_signal: NumPy array with shape (channels, samples)
            
        Returns:
            Dictionary of frequency domain features
        """
        features = {}
        num_channels = eeg_signal.shape[0]
        
        for ch in range(num_channels):
            channel_data = eeg_signal[ch]
            
            # Compute power spectral density
            freqs, psd = signal.welch(channel_data, fs=self.sampling_rate, nperseg=min(256, len(channel_data)))
            
            # Extract band powers
            for band_name, (low_freq, high_freq) in self.frequency_bands.items():
                idx_band = np.logical_and(freqs >= low_freq, freqs <= high_freq)
                band_power = np.mean(psd[idx_band]) if np.any(idx_band) else 0
                features[f'{band_name}_power_ch{ch}'] = band_power
            
            # Total power
            total_power = np.sum(psd)
            features[f'total_power_ch{ch}'] = total_power
            
            # Relative band powers
            for band_name in self.frequency_bands:
                rel_power = features[f'{band_name}_power_ch{ch}'] / total_power if total_power > 0 else 0
                features[f'{band_name}_relative_power_ch{ch}'] = rel_power
            
            # Spectral edge frequency (95%)
            cumsum = np.cumsum(psd)
            spectral_edge_idx = np.where(cumsum >= 0.95 * cumsum[-1])[0][0]
            features[f'spectral_edge_95_ch{ch}'] = freqs[spectral_edge_idx]
            
            # Spectral entropy
            norm_psd = psd / np.sum(psd)
            spectral_entropy = -np.sum(norm_psd * np.log2(norm_psd + 1e-16))
            features[f'spectral_entropy_ch{ch}'] = spectral_entropy
        
        return features
    
    def extract_wavelet_features(self, eeg_signal):
        """
        Extract wavelet-based time-frequency features from EEG signal.
        
        Args:
            eeg_signal: NumPy array with shape (channels, samples)
            
        Returns:
            Dictionary of wavelet features
        """
        features = {}
        num_channels = eeg_signal.shape[0]
        wavelet = 'db4'  # Daubechies wavelet
        
        for ch in range(num_channels):
            channel_data = eeg_signal[ch]
            
            # Perform wavelet decomposition
            coeffs = pywt.wavedec(channel_data, wavelet, level=5)
            
            # Extract energy features from each level
            for level, coef in enumerate(coeffs):
                energy = np.sum(coef**2) / len(coef)
                features[f'wavelet_energy_ch{ch}_level{level}'] = energy
            
            # Wavelet entropy
            total_energy = sum(np.sum(c**2) for c in coeffs)
            wavelet_entropy = 0
            for coef in coeffs:
                p = np.sum(coef**2) / total_energy if total_energy > 0 else 0
                wavelet_entropy -= p * np.log2(p + 1e-16)
            
            features[f'wavelet_entropy_ch{ch}'] = wavelet_entropy
        
        return features
    
    def extract_connectivity_features(self, eeg_signal):
        """
        Extract connectivity features between EEG channels.
        
        Args:
            eeg_signal: NumPy array with shape (channels, samples)
            
        Returns:
            Dictionary of connectivity features
        """
        features = {}
        num_channels = eeg_signal.shape[0]
        
        # Only compute connectivity features if we have multiple channels
        if num_channels < 2:
            return features
        
        # Correlation matrix
        corr_matrix = np.corrcoef(eeg_signal)
        
        # Extract upper triangle of correlation matrix (without diagonal)
        triu_indices = np.triu_indices(num_channels, k=1)
        for idx, (i, j) in enumerate(zip(triu_indices[0], triu_indices[1])):
            features[f'correlation_ch{i}_ch{j}'] = corr_matrix[i, j]
        
        # Phase synchronization using Hilbert transform
        for i in range(num_channels):
            for j in range(i+1, num_channels):
                # Get analytic signal using Hilbert transform
                analytic_i = signal.hilbert(eeg_signal[i])
                analytic_j = signal.hilbert(eeg_signal[j])
                
                # Extract instantaneous phase
                phase_i = np.angle(analytic_i)
                phase_j = np.angle(analytic_j)
                
                # Phase difference
                phase_diff = phase_i - phase_j
                
                # Phase Locking Value (PLV)
                plv = np.abs(np.mean(np.exp(1j * phase_diff)))
                features[f'plv_ch{i}_ch{j}'] = plv
        
        return features


def normalize_features(feature_df):
    """
    Normalize features to have zero mean and unit variance.
    
    Args:
        feature_df: DataFrame containing features
        
    Returns:
        DataFrame with normalized features
    """
    return (feature_df - feature_df.mean()) / feature_df.std()


def select_features(feature_df, method='variance', n_features=20):
    """
    Select most important features using various methods.
    
    Args:
        feature_df: DataFrame containing features
        method: Feature selection method ('variance', 'correlation')
        n_features: Number of features to select
        
    Returns:
        DataFrame with selected features
    """
    if method == 'variance':
        # Select features with highest variance
        variances = feature_df.var().sort_values(ascending=False)
        selected_features = variances.index[:n_features]
        return feature_df[selected_features]
    
    elif method == 'correlation':
        # Select features with lowest correlation to others (less redundancy)
        corr_matrix = feature_df.corr().abs()
        # Average correlation for each feature
        avg_corr = corr_matrix.mean(axis=0)
        # Sort by lowest average correlation
        selected_features = avg_corr.sort_values().index[:n_features]
        return feature_df[selected_features]
    
    else:
        raise ValueError(f"Unknown feature selection method: {method}")