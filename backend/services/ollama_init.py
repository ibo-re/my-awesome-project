"""
Ollama Initialization Service

Automatically pulls required Ollama models on application startup.
Runs asynchronously in background to avoid blocking application.
"""

import logging
import os
import time
import requests
from typing import Optional
import asyncio
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


class OllamaInitializer:
    """
    Service to initialize Ollama on application startup.

    Responsibilities:
    - Wait for Ollama service to be ready
    - Pull required model if not already available
    - Run in background without blocking startup
    """

    def __init__(self):
        self.host = os.getenv('OLLAMA_HOST', 'ollama')
        self.port = os.getenv('OLLAMA_PORT', '11434')
        self.base_url = f"http://{self.host}:{self.port}"
        self.model = os.getenv('OLLAMA_MODEL', 'llama3.2:3b')
        self.enabled = os.getenv('OLLAMA_ENABLED', 'true').lower() == 'true'
        self.max_wait_attempts = 30  # Wait up to 60 seconds for Ollama to start
        self.initialized = False

    def wait_for_ollama(self) -> bool:
        """
        Wait for Ollama service to become available.

        Returns:
            bool: True if Ollama is available, False otherwise
        """
        if not self.enabled:
            logger.info("Ollama is disabled, skipping initialization")
            return False

        logger.info(f"Waiting for Ollama service at {self.base_url}...")

        for attempt in range(1, self.max_wait_attempts + 1):
            try:
                response = requests.get(f"{self.base_url}/api/tags", timeout=2)
                if response.status_code == 200:
                    logger.info(f"✓ Ollama service is ready!")
                    return True
            except Exception as e:
                if attempt % 5 == 0:  # Log every 5 attempts
                    logger.debug(f"Waiting for Ollama... attempt {attempt}/{self.max_wait_attempts}")

            time.sleep(2)

        logger.warning(f"Ollama service not available after {self.max_wait_attempts} attempts")
        return False

    def is_model_available(self) -> bool:
        """
        Check if the required model is already pulled.

        Returns:
            bool: True if model is available, False otherwise
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                data = response.json()
                models = data.get('models', [])

                # Check if our model is in the list
                for model in models:
                    if model.get('name') == self.model:
                        return True

                return False
        except Exception as e:
            logger.error(f"Error checking Ollama models: {str(e)}")
            return False

    def pull_model(self) -> bool:
        """
        Pull the required Ollama model.

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            logger.info(f"Pulling Ollama model: {self.model}")
            logger.info("This may take a few minutes depending on your internet speed...")

            # Use Ollama's pull API endpoint
            payload = {
                "name": self.model,
                "stream": False
            }

            response = requests.post(
                f"{self.base_url}/api/pull",
                json=payload,
                timeout=600  # 10 minutes timeout for model download
            )

            if response.status_code == 200:
                logger.info(f"✓ Successfully pulled model: {self.model}")
                return True
            else:
                logger.error(f"Failed to pull model: {response.status_code} - {response.text}")
                return False

        except Exception as e:
            logger.error(f"Error pulling Ollama model: {str(e)}")
            return False

    def initialize(self) -> bool:
        """
        Initialize Ollama: wait for service and pull model if needed.

        This is a synchronous blocking operation intended to run in a thread.

        Returns:
            bool: True if initialization successful, False otherwise
        """
        try:
            # Step 1: Wait for Ollama service to be ready
            if not self.wait_for_ollama():
                logger.warning("Ollama service not available - AI explanations will not work")
                return False

            # Step 2: Check if model is already available
            if self.is_model_available():
                logger.info(f"✓ Model {self.model} is already available")
                self.initialized = True
                return True

            # Step 3: Pull the model
            logger.info(f"Model {self.model} not found, pulling...")
            success = self.pull_model()

            if success:
                self.initialized = True
                logger.info("✓ Ollama initialization complete")
                return True
            else:
                logger.error("✗ Ollama initialization failed")
                return False

        except Exception as e:
            logger.error(f"Unexpected error during Ollama initialization: {str(e)}")
            return False


# Global instance
_ollama_initializer: Optional[OllamaInitializer] = None


def get_ollama_initializer() -> OllamaInitializer:
    """Get or create the global Ollama initializer instance."""
    global _ollama_initializer
    if _ollama_initializer is None:
        _ollama_initializer = OllamaInitializer()
    return _ollama_initializer


async def initialize_ollama_async():
    """
    Asynchronously initialize Ollama in the background.

    This function should be called during application startup
    using asyncio.create_task() to avoid blocking.
    """
    initializer = get_ollama_initializer()

    logger.info("Starting Ollama initialization in background...")

    # Run blocking initialization in thread pool
    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor() as executor:
        success = await loop.run_in_executor(executor, initializer.initialize)

    if success:
        logger.info("✓ Ollama is ready for AI-powered explanations")
    else:
        logger.warning("✗ Ollama initialization failed - using template responses")
