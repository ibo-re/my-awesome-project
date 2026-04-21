#!/usr/bin/env python3
"""
Integration Tests for Multimodal API

Tests the multimodal inference API endpoints via HTTP requests.
Suitable for testing Docker-deployed services.

Usage:
    # Test against local Docker container
    python testing/test_multimodal_api.py --base-url http://localhost:8000

    # Test with authentication
    python testing/test_multimodal_api.py \
        --base-url http://localhost:8000 \
        --username admin \
        --password admin123

    # Run specific test
    python testing/test_multimodal_api.py --test health

    # Test with sample data
    python testing/test_multimodal_api.py \
        --text "Patient: 72 year old male. Symptoms: memory loss." \
        --image-path /data/mri/patient1
"""

import argparse
import requests
import json
import sys
from pathlib import Path
from typing import Dict, Optional
import time

# ANSI color codes for pretty output
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'


class MultimodalAPITester:
    """Integration tester for multimodal inference API."""

    def __init__(self, base_url: str, username: Optional[str] = None, password: Optional[str] = None):
        """
        Initialize API tester.

        Args:
            base_url: Base URL of the API (e.g., http://localhost:8000)
            username: Username for authentication
            password: Password for authentication
        """
        self.base_url = base_url.rstrip('/')
        self.api_base = f"{self.base_url}/api/v1"
        self.token = None
        self.username = username
        self.password = password

        self.tests_passed = 0
        self.tests_failed = 0

    def print_test(self, name: str, status: str, message: str = ""):
        """Print test result."""
        if status == "PASS":
            print(f"{GREEN}✓{RESET} {name}: {GREEN}{status}{RESET} {message}")
            self.tests_passed += 1
        elif status == "FAIL":
            print(f"{RED}✗{RESET} {name}: {RED}{status}{RESET} {message}")
            self.tests_failed += 1
        elif status == "SKIP":
            print(f"{YELLOW}○{RESET} {name}: {YELLOW}{status}{RESET} {message}")
        else:
            print(f"{BLUE}→{RESET} {name}: {status} {message}")

    def authenticate(self) -> bool:
        """Authenticate and get access token."""
        if not self.username or not self.password:
            self.print_test("Authentication", "SKIP", "No credentials provided")
            return False

        try:
            response = requests.post(
                f"{self.api_base}/users/login",
                data={
                    "username": self.username,
                    "password": self.password
                },
                timeout=10
            )

            if response.status_code == 200:
                data = response.json()
                self.token = data.get("access_token")
                self.print_test("Authentication", "PASS", f"Token: {self.token[:20]}...")
                return True
            else:
                self.print_test("Authentication", "FAIL", f"Status {response.status_code}")
                return False

        except Exception as e:
            self.print_test("Authentication", "FAIL", str(e))
            return False

    def get_headers(self) -> Dict[str, str]:
        """Get request headers with auth token."""
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def test_health_check(self) -> bool:
        """Test health check endpoint."""
        try:
            response = requests.get(
                f"{self.base_url}/health",
                timeout=10
            )

            if response.status_code == 200:
                data = response.json()
                status = data.get("status")
                self.print_test("Health Check", "PASS", f"Status: {status}")
                return True
            else:
                self.print_test("Health Check", "FAIL", f"Status {response.status_code}")
                return False

        except Exception as e:
            self.print_test("Health Check", "FAIL", str(e))
            return False

    def test_multimodal_health(self) -> bool:
        """Test multimodal service health."""
        try:
            response = requests.get(
                f"{self.api_base}/multimodal/health",
                timeout=10
            )

            if response.status_code == 200:
                data = response.json()
                model_loaded = data.get("model_loaded", False)
                status = "Model loaded" if model_loaded else "Model not loaded"
                self.print_test("Multimodal Health", "PASS", status)
                return model_loaded
            else:
                self.print_test("Multimodal Health", "FAIL", f"Status {response.status_code}")
                return False

        except Exception as e:
            self.print_test("Multimodal Health", "FAIL", str(e))
            return False

    def test_model_info(self) -> bool:
        """Test model info endpoint."""
        if not self.token:
            self.print_test("Model Info", "SKIP", "Authentication required")
            return False

        try:
            response = requests.get(
                f"{self.api_base}/multimodal/model/info",
                headers=self.get_headers(),
                timeout=10
            )

            if response.status_code == 200:
                data = response.json()
                loaded = data.get("loaded", False)
                if loaded:
                    device = data.get("device", "unknown")
                    fusion = data.get("fusion_strategy", "unknown")
                    self.print_test("Model Info", "PASS", f"Device: {device}, Fusion: {fusion}")
                else:
                    self.print_test("Model Info", "PASS", "Model not loaded")
                return True
            else:
                self.print_test("Model Info", "FAIL", f"Status {response.status_code}")
                return False

        except Exception as e:
            self.print_test("Model Info", "FAIL", str(e))
            return False

    def test_prediction(self, text: str, image_path: str) -> bool:
        """Test prediction endpoint."""
        if not self.token:
            self.print_test("Prediction", "SKIP", "Authentication required")
            return False

        try:
            payload = {
                "text": text,
                "image_path": image_path,
                "return_embeddings": False
            }

            response = requests.post(
                f"{self.api_base}/multimodal/predict",
                headers=self.get_headers(),
                json=payload,
                timeout=60  # Longer timeout for inference
            )

            if response.status_code == 200:
                data = response.json()
                diagnosis = data.get("diagnosis", "unknown")
                confidence = data.get("confidence", 0)
                probs = data.get("probabilities", {})

                result_str = f"Diagnosis: {diagnosis} (confidence: {confidence:.3f})"
                self.print_test("Prediction", "PASS", result_str)

                # Print probabilities
                print(f"  Probabilities:")
                for label, prob in probs.items():
                    print(f"    {label}: {prob:.4f}")

                return True
            elif response.status_code == 404:
                self.print_test("Prediction", "FAIL", "Image path not found")
                return False
            elif response.status_code == 503:
                self.print_test("Prediction", "FAIL", "Model not loaded")
                return False
            else:
                error = response.json().get("detail", "Unknown error")
                self.print_test("Prediction", "FAIL", f"Status {response.status_code}: {error}")
                return False

        except Exception as e:
            self.print_test("Prediction", "FAIL", str(e))
            return False

    def test_batch_prediction(self, samples: list) -> bool:
        """Test batch prediction endpoint."""
        if not self.token:
            self.print_test("Batch Prediction", "SKIP", "Authentication required")
            return False

        try:
            payload = {"samples": samples}

            response = requests.post(
                f"{self.api_base}/multimodal/predict/batch",
                headers=self.get_headers(),
                json=payload,
                timeout=120  # Longer timeout for batch
            )

            if response.status_code == 200:
                data = response.json()
                count = len(data)
                self.print_test("Batch Prediction", "PASS", f"Processed {count} samples")

                # Print results
                for i, result in enumerate(data, 1):
                    if "error" in result:
                        print(f"  Sample {i}: ERROR - {result['error']}")
                    else:
                        diagnosis = result.get("diagnosis", "unknown")
                        confidence = result.get("confidence", 0)
                        print(f"  Sample {i}: {diagnosis} (confidence: {confidence:.3f})")

                return True
            else:
                error = response.json().get("detail", "Unknown error")
                self.print_test("Batch Prediction", "FAIL", f"Status {response.status_code}: {error}")
                return False

        except Exception as e:
            self.print_test("Batch Prediction", "FAIL", str(e))
            return False

    def run_all_tests(self, text: Optional[str] = None, image_path: Optional[str] = None):
        """Run all tests."""
        print(f"\n{BLUE}{'='*60}{RESET}")
        print(f"{BLUE}Multimodal API Integration Tests{RESET}")
        print(f"{BLUE}{'='*60}{RESET}\n")
        print(f"Base URL: {self.base_url}")
        print(f"API Base: {self.api_base}\n")

        # Test 1: Health check
        self.test_health_check()

        # Test 2: Multimodal health
        model_loaded = self.test_multimodal_health()

        # Test 3: Authentication
        if self.username and self.password:
            self.authenticate()
        else:
            print(f"{YELLOW}⚠{RESET} Skipping authenticated tests (no credentials)")

        # Test 4: Model info
        self.test_model_info()

        # Test 5: Prediction (if sample data provided)
        if text and image_path and model_loaded:
            self.test_prediction(text, image_path)
        elif text or image_path:
            print(f"{YELLOW}⚠{RESET} Prediction test requires both --text and --image-path")

        # Test 6: Batch prediction (if samples provided)
        if text and image_path and model_loaded:
            samples = [
                {"text": text, "image_path": image_path}
            ]
            self.test_batch_prediction(samples)

        # Print summary
        print(f"\n{BLUE}{'='*60}{RESET}")
        print(f"{BLUE}Test Summary{RESET}")
        print(f"{BLUE}{'='*60}{RESET}")
        print(f"{GREEN}Passed:{RESET} {self.tests_passed}")
        print(f"{RED}Failed:{RESET} {self.tests_failed}")
        print(f"Total: {self.tests_passed + self.tests_failed}\n")

        return self.tests_failed == 0


def main():
    parser = argparse.ArgumentParser(
        description='Integration tests for multimodal inference API'
    )

    # API connection
    parser.add_argument('--base-url', default='http://localhost:8000',
                       help='Base URL of the API')

    # Authentication
    parser.add_argument('--username', help='Username for authentication')
    parser.add_argument('--password', help='Password for authentication')

    # Test selection
    parser.add_argument('--test', choices=['health', 'model', 'predict', 'batch', 'all'],
                       default='all', help='Specific test to run')

    # Sample data
    parser.add_argument('--text', help='Clinical text for prediction test')
    parser.add_argument('--image-path', help='Image path for prediction test')

    args = parser.parse_args()

    # Create tester
    tester = MultimodalAPITester(
        base_url=args.base_url,
        username=args.username,
        password=args.password
    )

    # Run tests
    if args.test == 'all':
        success = tester.run_all_tests(args.text, args.image_path)
    elif args.test == 'health':
        success = tester.test_health_check()
    elif args.test == 'model':
        if tester.username and tester.password:
            tester.authenticate()
        success = tester.test_model_info()
    elif args.test == 'predict':
        if not args.text or not args.image_path:
            print(f"{RED}ERROR:{RESET} --text and --image-path required for prediction test")
            sys.exit(1)
        if tester.username and tester.password:
            tester.authenticate()
        success = tester.test_prediction(args.text, args.image_path)
    elif args.test == 'batch':
        if not args.text or not args.image_path:
            print(f"{RED}ERROR:{RESET} --text and --image-path required for batch test")
            sys.exit(1)
        if tester.username and tester.password:
            tester.authenticate()
        samples = [{"text": args.text, "image_path": args.image_path}]
        success = tester.test_batch_prediction(samples)

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
