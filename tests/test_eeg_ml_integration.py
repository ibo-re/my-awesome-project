#!/usr/bin/env python3
"""
Test script to verify EEG ML integration.
Tests that the ML models can be loaded and used for inference.
"""

import sys
from pathlib import Path
import numpy as np
import torch

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

def test_ml_inference_module():
    """Test that ML inference module can be imported and initialized."""
    print("=" * 60)
    print("Test 1: ML Inference Module Import")
    print("=" * 60)

    try:
        from agents.eeg.ml_inference import (
            EEGCNNTransformerInference,
            EEGVAEInference,
            EEGMLInference
        )
        print("✅ ML inference classes imported successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to import ML inference classes: {str(e)}")
        return False


def test_cnn_transformer_initialization():
    """Test CNN-Transformer model initialization."""
    print("\n" + "=" * 60)
    print("Test 2: CNN-Transformer Initialization")
    print("=" * 60)

    try:
        from agents.eeg.ml_inference import EEGCNNTransformerInference

        # Initialize without checkpoint
        model = EEGCNNTransformerInference()
        print("✅ CNN-Transformer initialized successfully")
        print(f"   Device: {model.device}")

        return True
    except Exception as e:
        print(f"❌ Failed to initialize CNN-Transformer: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_vae_initialization():
    """Test VAE model initialization."""
    print("\n" + "=" * 60)
    print("Test 3: VAE Initialization")
    print("=" * 60)

    try:
        from agents.eeg.ml_inference import EEGVAEInference

        # Initialize without checkpoint
        model = EEGVAEInference()
        print("✅ VAE initialized successfully")
        print(f"   Device: {model.device}")

        return True
    except Exception as e:
        print(f"❌ Failed to initialize VAE: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_cnn_transformer_inference():
    """Test CNN-Transformer inference on synthetic data."""
    print("\n" + "=" * 60)
    print("Test 4: CNN-Transformer Inference")
    print("=" * 60)

    try:
        from agents.eeg.ml_inference import EEGCNNTransformerInference

        # Create synthetic EEG data (21 channels, 256 samples)
        eeg_data = np.random.randn(21, 256).astype(np.float32)

        # Initialize and run inference
        model = EEGCNNTransformerInference()
        results = model.predict(eeg_data)

        print("✅ CNN-Transformer inference successful")
        print(f"   Predicted class: {results['predicted_class']} ({results['class_name']})")
        print(f"   Confidence: {results['confidence']:.3f}")
        print(f"   Probabilities: {[f'{p:.3f}' for p in results['probabilities']]}")

        return True
    except Exception as e:
        print(f"❌ CNN-Transformer inference failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_vae_inference():
    """Test VAE inference on synthetic data."""
    print("\n" + "=" * 60)
    print("Test 5: VAE Anomaly Detection")
    print("=" * 60)

    try:
        from agents.eeg.ml_inference import EEGVAEInference

        # Create synthetic EEG data (21 channels, 256 samples)
        eeg_data = np.random.randn(21, 256).astype(np.float32)

        # Initialize and run inference
        model = EEGVAEInference()
        results = model.detect_anomaly(eeg_data)

        print("✅ VAE anomaly detection successful")
        print(f"   Is anomaly: {results['is_anomaly']}")
        print(f"   Reconstruction error: {results['reconstruction_error']:.3f}")
        print(f"   Threshold: {results['threshold']:.3f}")

        return True
    except Exception as e:
        print(f"❌ VAE anomaly detection failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_unified_ml_inference():
    """Test unified ML inference combining both models."""
    print("\n" + "=" * 60)
    print("Test 6: Unified ML Inference")
    print("=" * 60)

    try:
        from agents.eeg.ml_inference import EEGMLInference

        # Create synthetic EEG data (21 channels, 256 samples)
        eeg_data = np.random.randn(21, 256).astype(np.float32)

        # Initialize and run inference
        model = EEGMLInference()
        results = model.analyze(eeg_data)

        print("✅ Unified ML inference successful")
        print("\n   Seizure Detection:")
        seizure_det = results.get('seizure_detection', {})
        print(f"      Class: {seizure_det.get('class_name', 'N/A')}")
        print(f"      Confidence: {seizure_det.get('confidence', 0):.3f}")

        print("\n   Anomaly Detection:")
        anomaly_det = results.get('anomaly_detection', {})
        print(f"      Is anomaly: {anomaly_det.get('is_anomaly', False)}")
        print(f"      Error: {anomaly_det.get('reconstruction_error', 0):.3f}")

        print("\n   Combined Risk:")
        risk = results.get('combined_risk', {})
        print(f"      Risk level: {risk.get('risk_level', 'N/A')}")
        print(f"      Risk score: {risk.get('risk_score', 0):.3f}")
        print(f"      Recommendation: {risk.get('recommendation', 'N/A')}")

        return True
    except Exception as e:
        print(f"❌ Unified ML inference failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_spike_detector_integration():
    """Test that SpikeDetector can use ML models."""
    print("\n" + "=" * 60)
    print("Test 7: SpikeDetector ML Integration")
    print("=" * 60)

    try:
        from agents.eeg.spike_detection import SpikeDetector

        # Initialize with ML enabled
        detector = SpikeDetector(use_ml=True)

        # Create synthetic EEG data
        eeg_data = np.random.randn(21, 256).astype(np.float32)

        # Run detection
        results = detector.detect_spikes(eeg_data, method='ml')

        print("✅ SpikeDetector ML integration successful")
        print(f"   Method used: {results.get('method', 'unknown')}")

        if 'seizure_detection' in results:
            print(f"   Seizure state: {results['seizure_detection'].get('class_name', 'N/A')}")

        return True
    except Exception as e:
        print(f"❌ SpikeDetector ML integration failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_spike_detector_fallback():
    """Test that SpikeDetector falls back to traditional methods."""
    print("\n" + "=" * 60)
    print("Test 8: SpikeDetector Fallback to Traditional")
    print("=" * 60)

    try:
        from agents.eeg.spike_detection import SpikeDetector

        # Initialize with ML disabled
        detector = SpikeDetector(use_ml=False)

        # Create synthetic EEG data
        eeg_data = np.random.randn(21, 256).astype(np.float32)

        # Run detection (should use traditional method)
        results = detector.detect_spikes(eeg_data)

        print("✅ SpikeDetector traditional method successful")
        print(f"   Spikes detected: {len(results.get('spike_info', []))}")

        return True
    except Exception as e:
        print(f"❌ SpikeDetector traditional method failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print(" EEG ML INTEGRATION TEST SUITE")
    print("=" * 60)

    tests = [
        test_ml_inference_module,
        test_cnn_transformer_initialization,
        test_vae_initialization,
        test_cnn_transformer_inference,
        test_vae_inference,
        test_unified_ml_inference,
        test_spike_detector_integration,
        test_spike_detector_fallback
    ]

    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"\n❌ Test crashed: {str(e)}")
            import traceback
            traceback.print_exc()
            results.append(False)

    # Summary
    print("\n" + "=" * 60)
    print(" TEST SUMMARY")
    print("=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"\nPassed: {passed}/{total} tests")

    if passed == total:
        print("\n🎉 All tests passed! EEG ML integration is working correctly.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please review the errors above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
