#!/usr/bin/env python3
"""
Direct test of EEG ML inference modules without full agent dependencies.
"""

import sys
from pathlib import Path
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

def test_direct_import():
    """Test direct import of ML inference classes."""
    print("=" * 60)
    print("Test 1: Direct Import of ML Inference Modules")
    print("=" * 60)

    try:
        # Import directly from the module file
        sys.path.insert(0, str(Path(__file__).parent.parent / "agents" / "eeg"))
        import ml_inference

        print("✅ ML inference module imported successfully")
        print(f"   Available classes: {dir(ml_inference)}")
        return True
    except Exception as e:
        print(f"❌ Failed to import: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_cnn_transformer():
    """Test CNN-Transformer model."""
    print("\n" + "=" * 60)
    print("Test 2: CNN-Transformer Inference")
    print("=" * 60)

    try:
        sys.path.insert(0, str(Path(__file__).parent.parent / "agents" / "eeg"))
        from ml_inference import EEGCNNTransformerInference

        # Create synthetic data
        eeg_data = np.random.randn(21, 256).astype(np.float32)

        # Initialize and predict
        model = EEGCNNTransformerInference()
        results = model.predict(eeg_data)

        print("✅ CNN-Transformer inference successful")
        print(f"   Predicted class: {results['predicted_class']} ({results['class_name']})")
        print(f"   Confidence: {results['confidence']:.3f}")
        print(f"   Method: {results['method']}")

        return True
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_vae():
    """Test VAE anomaly detection."""
    print("\n" + "=" * 60)
    print("Test 3: VAE Anomaly Detection")
    print("=" * 60)

    try:
        sys.path.insert(0, str(Path(__file__).parent.parent / "agents" / "eeg"))
        from ml_inference import EEGVAEInference

        # Create synthetic data
        eeg_data = np.random.randn(21, 256).astype(np.float32)

        # Initialize and detect
        model = EEGVAEInference()
        results = model.detect_anomaly(eeg_data)

        print("✅ VAE anomaly detection successful")
        print(f"   Is anomaly: {results['is_anomaly']}")
        print(f"   Reconstruction error: {results['reconstruction_error']:.3f}")
        print(f"   Threshold: {results['threshold']:.3f}")
        print(f"   Method: {results['method']}")

        return True
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_unified():
    """Test unified ML inference."""
    print("\n" + "=" * 60)
    print("Test 4: Unified ML Inference")
    print("=" * 60)

    try:
        sys.path.insert(0, str(Path(__file__).parent.parent / "agents" / "eeg"))
        from ml_inference import EEGMLInference

        # Create synthetic data
        eeg_data = np.random.randn(21, 256).astype(np.float32)

        # Initialize and analyze
        model = EEGMLInference()
        results = model.analyze(eeg_data)

        print("✅ Unified ML inference successful")
        print("\n   Seizure Detection:")
        seizure = results.get('seizure_detection', {})
        print(f"      Class: {seizure.get('class_name', 'N/A')}")
        print(f"      Confidence: {seizure.get('confidence', 0):.3f}")

        print("\n   Anomaly Detection:")
        anomaly = results.get('anomaly_detection', {})
        print(f"      Is anomaly: {anomaly.get('is_anomaly', False)}")
        print(f"      Error: {anomaly.get('reconstruction_error', 0):.3f}")

        print("\n   Combined Risk:")
        risk = results.get('combined_risk', {})
        print(f"      Level: {risk.get('risk_level', 'N/A')}")
        print(f"      Score: {risk.get('risk_score', 0):.3f}")

        return True
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print(" EEG ML INTEGRATION - DIRECT TEST")
    print("=" * 60)

    tests = [
        test_direct_import,
        test_cnn_transformer,
        test_vae,
        test_unified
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
        print("\n🎉 All tests passed! EEG ML modules are working correctly.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
