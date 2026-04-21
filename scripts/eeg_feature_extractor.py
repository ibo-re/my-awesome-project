#!/usr/bin/env python3
"""
EEG Feature Extraction for Meaningful Annotations
Extracts clinically relevant features from EEG segments
"""

import numpy as np
from scipy import signal, stats
from scipy.fft import fft, fftfreq
import warnings
warnings.filterwarnings('ignore')


class EEGFeatureExtractor:
    """Extract clinically meaningful features from EEG segments"""

    def __init__(self, sampling_rate=256):
        self.sr = sampling_rate

        # Define frequency bands (clinically relevant)
        self.bands = {
            'delta': (0.5, 4),    # Deep sleep, abnormalities
            'theta': (4, 8),      # Drowsiness, some seizures
            'alpha': (8, 13),     # Relaxed, eyes closed
            'beta': (13, 30),     # Active thinking, anxiety
            'gamma': (30, 100),   # Cognitive processing
        }

    def extract_all_features(self, segment):
        """
        Extract comprehensive feature set from EEG segment

        Args:
            segment: (n_channels, n_samples) numpy array

        Returns:
            dict: Feature dictionary with clinical annotations
        """
        features = {}

        # 1. Spectral features (power in different bands)
        features.update(self.extract_spectral_features(segment))

        # 2. Temporal features (spikes, sharp waves)
        features.update(self.extract_temporal_features(segment))

        # 3. Spatial features (channel relationships)
        features.update(self.extract_spatial_features(segment))

        # 4. Complexity features (entropy, fractal dimension)
        features.update(self.extract_complexity_features(segment))

        # 5. Statistical features
        features.update(self.extract_statistical_features(segment))

        return features

    def extract_spectral_features(self, segment):
        """Extract power spectral density features"""

        n_channels, n_samples = segment.shape
        features = {}

        # Compute PSD for each channel, then average
        band_powers = {band: [] for band in self.bands}

        for ch in range(n_channels):
            freqs, psd = signal.welch(segment[ch], fs=self.sr, nperseg=min(256, n_samples))

            # Calculate power in each band
            for band_name, (low, high) in self.bands.items():
                idx = np.logical_and(freqs >= low, freqs <= high)
                power = np.trapz(psd[idx], freqs[idx])
                band_powers[band_name].append(power)

        # Average across channels
        for band_name in self.bands:
            features[f'{band_name}_power'] = np.mean(band_powers[band_name])
            features[f'{band_name}_power_std'] = np.std(band_powers[band_name])

        # Relative band powers (normalized)
        total_power = sum(features[f'{b}_power'] for b in self.bands)
        if total_power > 0:
            for band_name in self.bands:
                features[f'{band_name}_relative'] = features[f'{band_name}_power'] / total_power

        # Spectral edge frequency (95% of power)
        features['spectral_edge_95'] = self.spectral_edge_frequency(segment[0], 0.95)

        return features

    def spectral_edge_frequency(self, signal_data, percentage=0.95):
        """Frequency below which X% of signal power is contained"""
        freqs, psd = signal.welch(signal_data, fs=self.sr)
        cumsum_psd = np.cumsum(psd)
        cumsum_psd /= cumsum_psd[-1]
        idx = np.where(cumsum_psd >= percentage)[0]
        return freqs[idx[0]] if len(idx) > 0 else 0

    def extract_temporal_features(self, segment):
        """Detect spikes, sharp waves, and other temporal patterns"""

        features = {}
        n_channels, n_samples = segment.shape

        # 1. Spike detection (sharp transients)
        spike_counts = []
        sharp_wave_counts = []

        for ch in range(n_channels):
            # Detect spikes: high amplitude, short duration transients
            # First, bandpass filter for spike frequencies (20-70 Hz)
            sos = signal.butter(4, [20, 70], btype='band', fs=self.sr, output='sos')
            filtered = signal.sosfilt(sos, segment[ch])

            # Find peaks above threshold (3 standard deviations)
            threshold = 3 * np.std(filtered)
            peaks, properties = signal.find_peaks(
                np.abs(filtered),
                height=threshold,
                distance=int(0.02 * self.sr)  # Min 20ms between spikes
            )
            spike_counts.append(len(peaks))

            # Sharp waves: slower (2-5 Hz), higher amplitude
            sos_sharp = signal.butter(4, [2, 5], btype='band', fs=self.sr, output='sos')
            sharp_filtered = signal.sosfilt(sos_sharp, segment[ch])
            threshold_sharp = 3 * np.std(sharp_filtered)
            peaks_sharp, _ = signal.find_peaks(
                np.abs(sharp_filtered),
                height=threshold_sharp,
                distance=int(0.1 * self.sr)  # Min 100ms between sharp waves
            )
            sharp_wave_counts.append(len(peaks_sharp))

        features['spike_rate'] = np.mean(spike_counts) / (n_samples / self.sr)  # spikes per second
        features['spike_spatial_spread'] = np.sum(np.array(spike_counts) > 0)  # how many channels
        features['sharp_wave_rate'] = np.mean(sharp_wave_counts) / (n_samples / self.sr)

        # 2. Line length (measure of signal complexity)
        line_lengths = []
        for ch in range(n_channels):
            ll = np.sum(np.abs(np.diff(segment[ch])))
            line_lengths.append(ll)
        features['line_length_mean'] = np.mean(line_lengths)
        features['line_length_std'] = np.std(line_lengths)

        # 3. Zero crossing rate (indicator of frequency content)
        zero_crossings = []
        for ch in range(n_channels):
            zc = np.sum(np.diff(np.sign(segment[ch])) != 0)
            zero_crossings.append(zc / n_samples)
        features['zero_crossing_rate'] = np.mean(zero_crossings)

        # 4. Amplitude variance (seizures often show high variance)
        features['amplitude_variance'] = np.var(segment)

        return features

    def extract_spatial_features(self, segment):
        """Analyze spatial patterns across channels"""

        features = {}
        n_channels = segment.shape[0]

        # 1. Channel correlation (synchronization)
        corr_matrix = np.corrcoef(segment)

        # Average correlation (high = synchronized activity, common in seizures)
        upper_tri = corr_matrix[np.triu_indices(n_channels, k=1)]
        features['channel_correlation_mean'] = np.mean(upper_tri)
        features['channel_correlation_std'] = np.std(upper_tri)
        features['channel_correlation_max'] = np.max(upper_tri)

        # 2. Spatial variance (how different are channels)
        channel_means = np.mean(segment, axis=1)
        features['spatial_variance'] = np.var(channel_means)

        # 3. Dominant hemisphere activity (left vs right)
        # Assuming standard 10-20 system: first half = left, second half = right
        mid = n_channels // 2
        left_power = np.mean(np.var(segment[:mid], axis=1))
        right_power = np.mean(np.var(segment[mid:], axis=1))
        features['hemisphere_asymmetry'] = (left_power - right_power) / (left_power + right_power + 1e-8)

        return features

    def extract_complexity_features(self, segment):
        """Measure signal complexity and entropy"""

        features = {}

        # Use first channel for complexity measures (computationally expensive)
        signal_data = segment[0]

        # 1. Approximate Entropy (regularity of signal)
        features['approx_entropy'] = self.approximate_entropy(signal_data, m=2, r=0.2)

        # 2. Hjorth parameters (activity, mobility, complexity)
        activity, mobility, complexity = self.hjorth_parameters(signal_data)
        features['hjorth_activity'] = activity
        features['hjorth_mobility'] = mobility
        features['hjorth_complexity'] = complexity

        # 3. Spectral entropy
        features['spectral_entropy'] = self.spectral_entropy(signal_data)

        return features

    def approximate_entropy(self, signal_data, m=2, r=0.2):
        """
        Approximate Entropy - measures regularity
        Lower = more regular (e.g., seizure rhythms)
        Higher = more complex (e.g., normal EEG)
        """
        def _maxdist(x_i, x_j):
            return max([abs(ua - va) for ua, va in zip(x_i, x_j)])

        def _phi(m):
            x = [[signal_data[j] for j in range(i, i + m - 1 + 1)] for i in range(N - m + 1)]
            C = [len([1 for x_j in x if _maxdist(x_i, x_j) <= r * std]) / (N - m + 1.0) for x_i in x]
            return (N - m + 1.0)**(-1) * sum(np.log(C))

        N = len(signal_data)
        std = np.std(signal_data)

        if std == 0:
            return 0

        return abs(_phi(m + 1) - _phi(m))

    def hjorth_parameters(self, signal_data):
        """
        Hjorth parameters for EEG complexity
        Activity: variance (signal power)
        Mobility: mean frequency
        Complexity: change in frequency
        """
        # First derivative
        dx = np.diff(signal_data)
        # Second derivative
        ddx = np.diff(dx)

        # Activity
        activity = np.var(signal_data)

        # Mobility
        mobility = np.sqrt(np.var(dx) / (np.var(signal_data) + 1e-8))

        # Complexity
        complexity = np.sqrt(np.var(ddx) / (np.var(dx) + 1e-8)) / (mobility + 1e-8)

        return activity, mobility, complexity

    def spectral_entropy(self, signal_data):
        """
        Spectral Entropy - randomness in frequency domain
        Lower = more organized (seizure)
        Higher = more random (normal)
        """
        freqs, psd = signal.welch(signal_data, fs=self.sr)
        psd_norm = psd / (np.sum(psd) + 1e-8)

        # Remove zeros to avoid log(0)
        psd_norm = psd_norm[psd_norm > 0]

        return -np.sum(psd_norm * np.log2(psd_norm))

    def extract_statistical_features(self, segment):
        """Basic statistical features"""

        features = {}

        # Across all channels
        features['mean_amplitude'] = np.mean(segment)
        features['std_amplitude'] = np.std(segment)
        features['skewness'] = stats.skew(segment.flatten())
        features['kurtosis'] = stats.kurtosis(segment.flatten())

        # Peak-to-peak amplitude
        features['peak_to_peak'] = np.max(segment) - np.min(segment)

        return features

    def get_feature_names(self):
        """Return list of all feature names"""
        # Create a dummy segment to extract feature names
        dummy = np.random.randn(21, 256)
        features = self.extract_all_features(dummy)
        return list(features.keys())

    def annotate_segment(self, segment, features=None):
        """
        Create clinical annotations based on extracted features

        Returns:
            dict: Clinical annotation labels
        """
        if features is None:
            features = self.extract_all_features(segment)

        annotations = {
            'has_spikes': features['spike_rate'] > 2.0,  # >2 spikes/sec
            'has_sharp_waves': features['sharp_wave_rate'] > 0.5,
            'high_synchronization': features['channel_correlation_mean'] > 0.7,
            'high_beta_activity': features['beta_relative'] > 0.3,  # Anxiety, arousal
            'high_delta_activity': features['delta_relative'] > 0.4,  # Abnormal in awake
            'low_complexity': features['approx_entropy'] < 0.5,  # Organized, rhythmic
            'high_amplitude': features['amplitude_variance'] > np.median([features['amplitude_variance']]) * 2,
            'asymmetric_hemispheres': abs(features['hemisphere_asymmetry']) > 0.3,
        }

        # Clinical interpretation
        annotations['likely_seizure_pattern'] = (
            annotations['high_synchronization'] and
            annotations['low_complexity'] and
            annotations['high_amplitude']
        )

        annotations['likely_interictal_discharge'] = (
            annotations['has_spikes'] and
            not annotations['likely_seizure_pattern']
        )

        return annotations


if __name__ == "__main__":
    # Test the feature extractor
    print("Testing EEG Feature Extractor...")

    extractor = EEGFeatureExtractor(sampling_rate=256)

    # Create test segment (21 channels, 256 samples = 1 second)
    test_segment = np.random.randn(21, 256)

    # Extract features
    features = extractor.extract_all_features(test_segment)

    print(f"\nExtracted {len(features)} features:")
    for name, value in list(features.items())[:10]:
        print(f"  {name}: {value:.4f}")

    # Get annotations
    annotations = extractor.annotate_segment(test_segment, features)

    print(f"\nClinical Annotations:")
    for name, value in annotations.items():
        print(f"  {name}: {value}")

    print("\n✓ Feature extraction working!")
