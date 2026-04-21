#!/usr/bin/env python3
"""
Integration test script for the MedicalAI platform.
This script tests the connectivity between frontend and backend.
"""

import requests
import json
import time
import sys

# Configuration
BACKEND_URL = "http://localhost:8000"
FRONTEND_URL = "http://localhost:3000"

def test_backend_health():
    """Test backend health endpoint"""
    try:
        print("🔍 Testing backend health...")
        response = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Backend health: {data.get('status', 'unknown')}")
            return True
        else:
            print(f"❌ Backend health check failed: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Backend connection failed: {e}")
        return False

def test_backend_cors():
    """Test CORS configuration"""
    try:
        print("🔍 Testing CORS configuration...")
        headers = {
            'Origin': 'http://localhost:3000',
            'Access-Control-Request-Method': 'GET',
            'Access-Control-Request-Headers': 'Content-Type'
        }
        response = requests.options(f"{BACKEND_URL}/api/v1/users", headers=headers, timeout=5)
        
        cors_origin = response.headers.get('Access-Control-Allow-Origin')
        if cors_origin and ('*' in cors_origin or 'localhost:3000' in cors_origin):
            print(f"✅ CORS configured: {cors_origin}")
            return True
        else:
            print(f"❌ CORS not properly configured: {cors_origin}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ CORS test failed: {e}")
        return False

def test_api_endpoints():
    """Test API endpoints"""
    try:
        print("🔍 Testing API endpoints...")
        
        # Test root endpoint
        response = requests.get(f"{BACKEND_URL}/", timeout=5)
        if response.status_code == 200:
            print("✅ Root endpoint working")
        else:
            print(f"❌ Root endpoint failed: {response.status_code}")
            return False
        
        # Test API v1 endpoints (should fail without auth, but should exist)
        response = requests.get(f"{BACKEND_URL}/api/v1/users/me", timeout=5)
        if response.status_code == 401:  # Unauthorized is expected
            print("✅ Users endpoint exists (returns 401 as expected)")
            return True
        elif response.status_code == 404:
            print("❌ Users endpoint not found")
            return False
        else:
            print(f"⚠️  Users endpoint returned unexpected status: {response.status_code}")
            return True
        
    except requests.exceptions.RequestException as e:
        print(f"❌ API endpoints test failed: {e}")
        return False

def test_frontend_accessibility():
    """Test if frontend is accessible"""
    try:
        print("🔍 Testing frontend accessibility...")
        response = requests.get(FRONTEND_URL, timeout=5)
        if response.status_code == 200:
            print("✅ Frontend is accessible")
            return True
        else:
            print(f"❌ Frontend not accessible: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Frontend connection failed: {e}")
        print("💡 Make sure to run 'npm run dev' in the frontend directory")
        return False

def main():
    """Run all integration tests"""
    print("🚀 Starting MedicalAI Integration Tests\n")
    
    tests = [
        ("Backend Health", test_backend_health),
        ("Backend CORS", test_backend_cors),
        ("API Endpoints", test_api_endpoints),
        ("Frontend Accessibility", test_frontend_accessibility),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n--- {test_name} ---")
        result = test_func()
        results.append((test_name, result))
        time.sleep(1)  # Small delay between tests
    
    # Summary
    print("\n" + "="*50)
    print("📊 INTEGRATION TEST SUMMARY")
    print("="*50)
    
    passed = 0
    failed = 0
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:25} {status}")
        if result:
            passed += 1
        else:
            failed += 1
    
    print("-"*50)
    print(f"Total: {len(results)} | Passed: {passed} | Failed: {failed}")
    
    if failed == 0:
        print("\n🎉 All tests passed! The integration is working correctly.")
        print("\n📝 Next steps:")
        print("1. Start the backend: cd backend && uvicorn main:app --reload")
        print("2. Start the frontend: cd frontend && npm run dev")
        print("3. Open http://localhost:3000 in your browser")
        return 0
    else:
        print(f"\n❌ {failed} test(s) failed. Please check the setup.")
        return 1

if __name__ == "__main__":
    sys.exit(main())