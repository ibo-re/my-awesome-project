#!/usr/bin/env python3
"""
Simple test to verify brain assistant multimodal integration is working.
This script tests the REST API (not WebSocket) for quick verification.
"""

import requests
import json
import sys

BASE_URL = "http://localhost:8000"

def test_health():
    """Test basic API health."""
    print("🏥 Testing API Health...")
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            print("   ✅ API is healthy")
            return True
        else:
            print(f"   ❌ API health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"   ❌ Could not reach API: {e}")
        return False


def test_multimodal_health():
    """Test multimodal service health."""
    print("\n🧠 Testing Multimodal Service...")
    try:
        response = requests.get(f"{BASE_URL}/api/v1/multimodal/health", timeout=5)
        data = response.json()

        if data.get("model_loaded"):
            print(f"   ✅ Multimodal model loaded successfully!")
            print(f"      Status: {data.get('status')}")
            return True
        else:
            print(f"   ❌ Multimodal model not loaded")
            print(f"      Status: {data.get('status')}")
            return False
    except Exception as e:
        print(f"   ❌ Error checking multimodal service: {e}")
        return False


def get_auth_token(username="admin", password="admin"):
    """Get authentication token."""
    print(f"\n🔐 Authenticating as '{username}'...")
    try:
        response = requests.post(
            f"{BASE_URL}/api/v1/users/login/access-token",
            data={"username": username, "password": password},
            timeout=10
        )

        if response.status_code == 200:
            token = response.json().get("access_token")
            print(f"   ✅ Authentication successful")
            print(f"      Token: {token[:30]}...")
            return token
        else:
            print(f"   ❌ Authentication failed: {response.status_code}")
            print(f"      Try: python {sys.argv[0]} <username> <password>")
            return None
    except Exception as e:
        print(f"   ❌ Error during authentication: {e}")
        return None


def test_model_info(token):
    """Test model info endpoint."""
    print("\n📊 Getting Model Information...")
    try:
        headers = {"Authorization": f"Bearer {token}"}
        response = requests.get(
            f"{BASE_URL}/api/v1/multimodal/model/info",
            headers=headers,
            timeout=10
        )

        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ Model info retrieved successfully")
            print(f"      Loaded: {data.get('loaded')}")
            print(f"      Device: {data.get('device')}")
            print(f"      Fusion: {data.get('fusion_strategy')}")
            print(f"      Classes: {data.get('label_names')}")
            print(f"      Embedding dim: {data.get('embedding_dim')}")
            return True
        else:
            print(f"   ❌ Failed to get model info: {response.status_code}")
            return False
    except Exception as e:
        print(f"   ❌ Error getting model info: {e}")
        return False


def test_prediction(token, text=None, image_path=None):
    """Test prediction endpoint (mock data)."""
    print("\n🔬 Testing Prediction Capability...")

    # Use default test data if not provided
    if not text:
        text = "Patient: 72 year old male presenting with memory loss and confusion. MMSE score: 22/30. Recent decline in daily activities and spatial orientation."

    if not image_path:
        # Try to find a test image
        import os
        test_paths = [
            "/mri-data/test/AD",
            "/mri-data/test/MCI",
            "/mri-data/test/CN"
        ]
        for path in test_paths:
            if os.path.exists(path):
                dirs = os.listdir(path)
                if dirs:
                    image_path = os.path.join(path, dirs[0])
                    break

        if not image_path:
            print("   ⚠️  No test MRI data found")
            print("      Skipping prediction test")
            print("      To test predictions, provide image path as argument")
            return None

    try:
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        }

        payload = {
            "text": text,
            "image_path": image_path,
            "return_embeddings": False
        }

        print(f"   📝 Clinical text: {text[:80]}...")
        print(f"   🖼️  MRI path: {image_path}")
        print(f"   ⏳ Running inference (this may take a moment)...")

        response = requests.post(
            f"{BASE_URL}/api/v1/multimodal/predict",
            headers=headers,
            json=payload,
            timeout=60
        )

        if response.status_code == 200:
            data = response.json()
            print(f"\n   ✅ Prediction successful!")
            print(f"      Diagnosis: {data.get('diagnosis')}")
            print(f"      Confidence: {data.get('confidence'):.1%}")
            print(f"      Probabilities:")
            for label, prob in data.get('probabilities', {}).items():
                bar = "█" * int(prob * 20)
                print(f"        {label:3s}: {prob:6.1%} {bar}")
            return True
        elif response.status_code == 404:
            print(f"   ❌ Image file not found: {image_path}")
            print(f"      Make sure MRI data is mounted and accessible")
            return False
        else:
            print(f"   ❌ Prediction failed: {response.status_code}")
            print(f"      {response.text}")
            return False

    except Exception as e:
        print(f"   ❌ Error during prediction: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 70)
    print("🧪 Brain Assistant Multimodal Integration Test")
    print("=" * 70)

    # Parse command line arguments
    username = sys.argv[1] if len(sys.argv) > 1 else "admin"
    password = sys.argv[2] if len(sys.argv) > 2 else "admin"
    text = sys.argv[3] if len(sys.argv) > 3 else None
    image_path = sys.argv[4] if len(sys.argv) > 4 else None

    # Run tests
    results = []

    # Test 1: API Health
    results.append(("API Health", test_health()))

    # Test 2: Multimodal Service
    multimodal_ok = test_multimodal_health()
    results.append(("Multimodal Service", multimodal_ok))

    if not multimodal_ok:
        print("\n⚠️  Multimodal model not loaded. Skipping authenticated tests.")
        print_summary(results)
        return

    # Test 3: Authentication
    token = get_auth_token(username, password)
    results.append(("Authentication", token is not None))

    if not token:
        print("\n⚠️  Authentication failed. Skipping authenticated tests.")
        print_summary(results)
        return

    # Test 4: Model Info
    results.append(("Model Info", test_model_info(token)))

    # Test 5: Prediction (optional, needs MRI data)
    pred_result = test_prediction(token, text, image_path)
    if pred_result is not None:
        results.append(("Prediction", pred_result))

    # Print summary
    print_summary(results)


def print_summary(results):
    """Print test summary."""
    print("\n" + "=" * 70)
    print("📋 Test Summary")
    print("=" * 70)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {test_name:25s} {status}")

    print("-" * 70)
    print(f"  Total: {passed}/{total} tests passed")
    print("=" * 70)

    if passed == total:
        print("\n🎉 All tests passed! Brain assistant is ready to use!")
        print("\nNext steps:")
        print("  - Connect to WebSocket: ws://localhost:8000/api/v1/ws/brain-assistant/{session_id}")
        print("  - Send messages to analyze patients")
        print("  - Start brain simulations")
    else:
        print("\n⚠️  Some tests failed. Check the logs above for details.")

    print()


if __name__ == "__main__":
    main()
