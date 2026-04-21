"""
ML-based inference for EEG analysis using trained models.
This module integrates CNN-Transformer and VAE models for seizure detection and anomaly detection.
"""

import logging
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from models import get_model, load_checkpoint

logger = logging.getLogger(__name__)


class EEGCNNTransformerInference:
    """CNN-Transformer model inference for EEG seizure detection."""

    def __init__(self, checkpoint_path: Optional[Path] = None, device: Optional[str] = None):
        """
        Initialize CNN-Transformer inference engine.

        Args:
            checkpoint_path: Path to model checkpoint (if None, uses untrained model)
            device: Device to run inference on ('cuda', 'cpu', or None for auto-detect)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Load model
        if checkpoint_path and checkpoint_path.exists():
            logger.info(f"Loading CNN-Transformer model from checkpoint: {checkpoint_path}")
            self.model = load_checkpoint(
                "eeg_ct_epilepsy",
                checkpoint_path,
                map_device=True
            )
        else:
            logger.info("Initializing CNN-Transformer model (no checkpoint provided)")
            self.model = get_model('eeg_ct_epilepsy', device=self.device)

        self.model.eval()
        logger.info(f"CNN-Transformer inference engine initialized on {self.device}")

    def predict(self, eeg_data: np.ndarray, sampling_rate: float = 256.0) -> Dict[str, Union[int, float, List]]:
        """
        Predict seizure state from EEG data.

        Args:
            eeg_data: EEG data array with shape (n_channels, n_timepoints)
            sampling_rate: Sampling rate in Hz

        Returns:
            Dictionary containing:
                - 'predicted_class': 0=interictal, 1=preictal, 2=ictal
                - 'class_name': String name of predicted class
                - 'probabilities': Probability for each class
                - 'confidence': Max probability
        """
        # Validate input shape
        if eeg_data.ndim != 2:
            raise ValueError(f"Expected 2D array (channels, time), got shape {eeg_data.shape}")

        n_channels, n_samples = eeg_data.shape

        # Model expects (batch, channels, 256 time points)
        expected_samples = 256

        # If data is longer, segment it and average predictions
        if n_samples > expected_samples:
            return self._predict_segmented(eeg_data, sampling_rate)

        # If data is shorter, pad it
        if n_samples < expected_samples:
            pad_width = ((0, 0), (0, expected_samples - n_samples))
            eeg_data = np.pad(eeg_data, pad_width, mode='constant')

        # Normalize
        eeg_data_norm = (eeg_data - eeg_data.mean()) / (eeg_data.std() + 1e-8)

        # Convert to tensor
        eeg_tensor = torch.from_numpy(eeg_data_norm).float().unsqueeze(0)  # Add batch dimension
        eeg_tensor = eeg_tensor.to(self.device)

        # Inference
        with torch.no_grad():
            outputs = self.model(eeg_tensor)  # Shape: (batch, num_classes)

            # Handle different output shapes
            if outputs.dim() == 1:
                outputs = outputs.unsqueeze(0)  # Add batch dimension if needed

            probabilities = torch.softmax(outputs, dim=-1)
            predicted_class = int(torch.argmax(probabilities, dim=-1)[0])
            confidence = float(probabilities[0, predicted_class])

        # Map class to name
        class_names = {0: 'interictal', 1: 'preictal', 2: 'ictal'}

        return {
            'predicted_class': predicted_class,
            'class_name': class_names[predicted_class],
            'probabilities': probabilities[0].cpu().numpy().tolist(),
            'confidence': confidence,
            'method': 'cnn_transformer'
        }

    def _predict_segmented(self, eeg_data: np.ndarray, sampling_rate: float) -> Dict:
        """Predict on long EEG data by segmenting and averaging predictions."""
        n_channels, n_samples = eeg_data.shape
        segment_length = 256

        # Calculate number of segments (with 50% overlap)
        hop_length = segment_length // 2
        n_segments = (n_samples - segment_length) // hop_length + 1

        all_probabilities = []

        for i in range(n_segments):
            start_idx = i * hop_length
            end_idx = start_idx + segment_length

            if end_idx > n_samples:
                break

            segment = eeg_data[:, start_idx:end_idx]
            result = self.predict(segment, sampling_rate)
            all_probabilities.append(result['probabilities'])

        # Average probabilities across segments
        avg_probabilities = np.mean(all_probabilities, axis=0)
        predicted_class = int(np.argmax(avg_probabilities))
        confidence = float(avg_probabilities[predicted_class])

        class_names = {0: 'interictal', 1: 'preictal', 2: 'ictal'}

        return {
            'predicted_class': predicted_class,
            'class_name': class_names[predicted_class],
            'probabilities': avg_probabilities.tolist(),
            'confidence': confidence,
            'n_segments': len(all_probabilities),
            'method': 'cnn_transformer_segmented'
        }


class EEGVAEInference:
    """VAE model inference for EEG anomaly detection."""

    def __init__(self, checkpoint_path: Optional[Path] = None, device: Optional[str] = None):
        """
        Initialize VAE inference engine.

        Args:
            checkpoint_path: Path to model checkpoint (if None, uses untrained model)
            device: Device to run inference on ('cuda', 'cpu', or None for auto-detect)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Load model
        if checkpoint_path and checkpoint_path.exists():
            logger.info(f"Loading VAE model from checkpoint: {checkpoint_path}")
            self.model = load_checkpoint(
                "eeg_vae_epilepsy",
                checkpoint_path,
                map_device=True
            )
        else:
            logger.info("Initializing VAE model (no checkpoint provided)")
            self.model = get_model('eeg_vae_epilepsy', device=self.device)

        self.model.eval()

        # Anomaly detection threshold (can be tuned based on validation data)
        self.anomaly_threshold = 3.0

        logger.info(f"VAE inference engine initialized on {self.device}")

    def detect_anomaly(self, eeg_data: np.ndarray,
                      threshold: Optional[float] = None) -> Dict[str, Union[bool, float, np.ndarray]]:
        """
        Detect anomalies in EEG data using reconstruction error.

        Args:
            eeg_data: EEG data array with shape (n_channels, n_timepoints)
            threshold: Anomaly threshold (if None, uses default)

        Returns:
            Dictionary containing:
                - 'is_anomaly': Boolean indicating if anomaly detected
                - 'reconstruction_error': Overall reconstruction error
                - 'threshold': Threshold used
                - 'reconstructed_data': Reconstructed EEG signal
        """
        if threshold is None:
            threshold = self.anomaly_threshold

        # Validate input shape
        if eeg_data.ndim != 2:
            raise ValueError(f"Expected 2D array (channels, time), got shape {eeg_data.shape}")

        n_channels, n_samples = eeg_data.shape
        expected_samples = 256

        # Handle different lengths
        if n_samples > expected_samples:
            return self._detect_anomaly_segmented(eeg_data, threshold)

        if n_samples < expected_samples:
            pad_width = ((0, 0), (0, expected_samples - n_samples))
            eeg_data = np.pad(eeg_data, pad_width, mode='constant')

        # Normalize
        eeg_data_norm = (eeg_data - eeg_data.mean()) / (eeg_data.std() + 1e-8)

        # Convert to tensor
        eeg_tensor = torch.from_numpy(eeg_data_norm).float().unsqueeze(0)
        eeg_tensor = eeg_tensor.to(self.device)

        # Inference
        with torch.no_grad():
            outputs = self.model(eeg_tensor)
            reconstructed = outputs['recon']

            # Calculate reconstruction error
            mse_error = torch.nn.functional.mse_loss(
                reconstructed, eeg_tensor, reduction='none'
            )

            # Mean error across channels and time
            reconstruction_error = mse_error.mean().item()

            # Per-channel error for detailed analysis
            channel_errors = mse_error.mean(dim=2).squeeze(0).cpu().numpy()

        is_anomaly = reconstruction_error > threshold

        return {
            'is_anomaly': bool(is_anomaly),
            'reconstruction_error': float(reconstruction_error),
            'threshold': float(threshold),
            'channel_errors': channel_errors.tolist(),
            'reconstructed_data': reconstructed.squeeze(0).cpu().numpy(),
            'method': 'vae'
        }

    def _detect_anomaly_segmented(self, eeg_data: np.ndarray,
                                  threshold: float) -> Dict:
        """Detect anomalies in long EEG data by segmenting."""
        n_channels, n_samples = eeg_data.shape
        segment_length = 256
        hop_length = segment_length // 2
        n_segments = (n_samples - segment_length) // hop_length + 1

        segment_results = []

        for i in range(n_segments):
            start_idx = i * hop_length
            end_idx = start_idx + segment_length

            if end_idx > n_samples:
                break

            segment = eeg_data[:, start_idx:end_idx]
            result = self.detect_anomaly(segment, threshold)
            segment_results.append({
                'start_idx': start_idx,
                'end_idx': end_idx,
                'is_anomaly': result['is_anomaly'],
                'reconstruction_error': result['reconstruction_error']
            })

        # Overall decision: anomaly if any segment is anomalous
        any_anomaly = any(r['is_anomaly'] for r in segment_results)
        avg_error = np.mean([r['reconstruction_error'] for r in segment_results])
        max_error = np.max([r['reconstruction_error'] for r in segment_results])

        return {
            'is_anomaly': bool(any_anomaly),
            'reconstruction_error': float(avg_error),
            'max_reconstruction_error': float(max_error),
            'threshold': float(threshold),
            'n_segments': len(segment_results),
            'anomalous_segments': sum(r['is_anomaly'] for r in segment_results),
            'segment_results': segment_results,
            'method': 'vae_segmented'
        }


class EEGMLInference:
    """
    Unified ML inference for EEG analysis.
    Combines CNN-Transformer for seizure detection and VAE for anomaly detection.
    """

    def __init__(self,
                 cnn_transformer_checkpoint: Optional[Path] = None,
                 vae_checkpoint: Optional[Path] = None,
                 device: Optional[str] = None):
        """
        Initialize unified EEG ML inference engine.

        Args:
            cnn_transformer_checkpoint: Path to CNN-Transformer checkpoint
            vae_checkpoint: Path to VAE checkpoint
            device: Device to run inference on
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Initialize both models
        self.cnn_transformer = EEGCNNTransformerInference(
            checkpoint_path=cnn_transformer_checkpoint,
            device=self.device
        )

        self.vae = EEGVAEInference(
            checkpoint_path=vae_checkpoint,
            device=self.device
        )

        logger.info("Unified EEG ML inference engine initialized")

    def analyze(self, eeg_data: np.ndarray,
               sampling_rate: float = 256.0,
               detect_anomaly: bool = True) -> Dict:
        """
        Comprehensive EEG analysis using both models.

        Args:
            eeg_data: EEG data array with shape (n_channels, n_timepoints)
            sampling_rate: Sampling rate in Hz
            detect_anomaly: Whether to run anomaly detection

        Returns:
            Dictionary with results from both models
        """
        results = {}

        # Seizure detection
        try:
            seizure_result = self.cnn_transformer.predict(eeg_data, sampling_rate)
            results['seizure_detection'] = seizure_result
        except Exception as e:
            logger.error(f"Seizure detection failed: {str(e)}")
            results['seizure_detection'] = {'error': str(e)}

        # Anomaly detection
        if detect_anomaly:
            try:
                anomaly_result = self.vae.detect_anomaly(eeg_data)
                results['anomaly_detection'] = anomaly_result
            except Exception as e:
                logger.error(f"Anomaly detection failed: {str(e)}")
                results['anomaly_detection'] = {'error': str(e)}

        # Combined risk assessment
        results['combined_risk'] = self._assess_combined_risk(results)

        return results

    def _assess_combined_risk(self, results: Dict) -> Dict:
        """Assess overall seizure risk combining both models."""
        risk_score = 0.0
        risk_factors = []

        # Check seizure detection result
        seizure_det = results.get('seizure_detection', {})
        if 'predicted_class' in seizure_det:
            predicted_class = seizure_det['predicted_class']
            confidence = seizure_det['confidence']

            if predicted_class == 2:  # Ictal
                risk_score += 0.8 * confidence
                risk_factors.append(f"Ictal state detected (confidence: {confidence:.2f})")
            elif predicted_class == 1:  # Preictal
                risk_score += 0.5 * confidence
                risk_factors.append(f"Preictal state detected (confidence: {confidence:.2f})")

        # Check anomaly detection result
        anomaly_det = results.get('anomaly_detection', {})
        if 'is_anomaly' in anomaly_det and anomaly_det['is_anomaly']:
            error = anomaly_det['reconstruction_error']
            threshold = anomaly_det['threshold']
            anomaly_strength = min(error / threshold, 2.0)  # Cap at 2x threshold
            risk_score += 0.3 * anomaly_strength
            risk_factors.append(f"Anomaly detected (error: {error:.2f}, threshold: {threshold:.2f})")

        # Determine risk level
        if risk_score > 0.7:
            risk_level = "high"
            recommendation = "Immediate medical attention recommended"
        elif risk_score > 0.4:
            risk_level = "moderate"
            recommendation = "Close monitoring recommended"
        else:
            risk_level = "low"
            recommendation = "Continue routine monitoring"

        return {
            'risk_score': float(risk_score),
            'risk_level': risk_level,
            'risk_factors': risk_factors,
            'recommendation': recommendation
        }
