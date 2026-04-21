"""
Ollama Service

Service for interacting with Ollama for AI-powered text generation.
Provides natural language explanations of diagnosis results and conversational capabilities.
"""

import logging
import os
import requests
from typing import Dict, Optional, List, Generator
import json

logger = logging.getLogger(__name__)


class OllamaService:
    """
    Service for interacting with Ollama LLM.

    Features:
    - Generate diagnosis explanations
    - Answer follow-up questions
    - Stream responses for real-time feedback
    """

    def __init__(self):
        """Initialize Ollama service with configuration from environment."""
        self.host = os.getenv('OLLAMA_HOST', 'localhost')
        self.port = os.getenv('OLLAMA_PORT', '11434')
        self.base_url = f"http://{self.host}:{self.port}"
        self.model = os.getenv('OLLAMA_MODEL', 'llama3.2:3b')
        self.enabled = os.getenv('OLLAMA_ENABLED', 'true').lower() == 'true'
        self.timeout = int(os.getenv('OLLAMA_TIMEOUT', '60'))

        logger.info(f"OllamaService initialized: {self.base_url}, model={self.model}, enabled={self.enabled}")

    def is_available(self) -> bool:
        """Check if Ollama service is available."""
        if not self.enabled:
            return False

        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"Ollama service not available: {str(e)}")
            return False

    def list_models(self) -> List[str]:
        """List available Ollama models."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                data = response.json()
                return [model['name'] for model in data.get('models', [])]
            return []
        except Exception as e:
            logger.error(f"Failed to list Ollama models: {str(e)}")
            return []

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False
    ) -> str:
        """
        Generate text using Ollama.

        Args:
            prompt: The prompt to send to the model
            system_prompt: Optional system prompt for context
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response

        Returns:
            Generated text response
        """
        if not self.enabled:
            logger.warning("Ollama is disabled")
            return ""

        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": stream,
                "options": {
                    "temperature": temperature,
                }
            }

            if system_prompt:
                payload["system"] = system_prompt

            if max_tokens:
                payload["options"]["num_predict"] = max_tokens

            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
                stream=stream
            )

            if response.status_code != 200:
                logger.error(f"Ollama API error: {response.status_code} - {response.text}")
                return ""

            if stream:
                # For streaming, we'll handle this differently
                return response
            else:
                result = response.json()
                return result.get('response', '')

        except Exception as e:
            logger.error(f"Ollama generation failed: {str(e)}")
            return ""

    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> Generator[str, None, None]:
        """
        Generate text with streaming for real-time response.

        Args:
            prompt: The prompt to send to the model
            system_prompt: Optional system prompt for context
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Yields:
            Text chunks as they are generated
        """
        if not self.enabled:
            logger.warning("Ollama is disabled")
            return

        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": True,
                "options": {
                    "temperature": temperature,
                }
            }

            if system_prompt:
                payload["system"] = system_prompt

            if max_tokens:
                payload["options"]["num_predict"] = max_tokens

            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
                stream=True
            )

            if response.status_code != 200:
                logger.error(f"Ollama API error: {response.status_code}")
                return

            for line in response.iter_lines():
                if line:
                    try:
                        data = json.loads(line)
                        if 'response' in data:
                            yield data['response']
                        if data.get('done', False):
                            break
                    except json.JSONDecodeError:
                        continue

        except Exception as e:
            logger.error(f"Ollama streaming failed: {str(e)}")

    def explain_diagnosis(
        self,
        model_type: str,
        diagnosis: str,
        confidence: float,
        probabilities: Dict[str, float],
        clinical_context: Optional[str] = None
    ) -> str:
        """
        Generate a natural language explanation of a diagnosis.

        Args:
            model_type: Type of diagnostic model (alzheimers, epilepsy)
            diagnosis: The predicted diagnosis
            confidence: Confidence score (0-1)
            probabilities: Dictionary of class probabilities
            clinical_context: Optional clinical notes for context

        Returns:
            Natural language explanation
        """
        # Build context-aware system prompt
        system_prompt = """You are a medical AI assistant helping explain diagnostic results.
Your role is to:
- Explain the diagnosis clearly and accurately
- Provide context about what the results mean
- Suggest appropriate next steps
- Be empathetic and supportive
- Use professional medical language while remaining accessible

Important: Always emphasize that AI predictions should be reviewed by qualified healthcare professionals."""

        # Build the prompt based on model type
        if model_type == 'alzheimers':
            prompt = f"""Based on multimodal analysis of brain MRI and clinical notes, our AI model predicts:

Diagnosis: {diagnosis}
Confidence: {confidence:.1%}

Class Probabilities:
"""
            for class_name, prob in probabilities.items():
                prompt += f"- {class_name}: {prob:.1%}\n"

            if clinical_context:
                prompt += f"\nClinical Context:\n{clinical_context}\n"

            prompt += """
Please provide a clear, empathetic explanation of these results including:
1. What the diagnosis means
2. The significance of the confidence level
3. Recommended next steps
4. Important considerations

Keep the response concise (3-4 paragraphs) and accessible to patients while maintaining medical accuracy."""

        elif model_type == 'epilepsy':
            prompt = f"""Based on EEG analysis and clinical data, our AI model detects:

Detection Result: {diagnosis}
Confidence: {confidence:.1%}

Detection Probabilities:
"""
            for class_name, prob in probabilities.items():
                prompt += f"- {class_name}: {prob:.1%}\n"

            if clinical_context:
                prompt += f"\nClinical Context:\n{clinical_context}\n"

            prompt += """
Please provide a clear, empathetic explanation of these EEG findings including:
1. What the detection result indicates
2. The clinical significance
3. Recommended follow-up actions
4. Important safety considerations

Keep the response concise (3-4 paragraphs) and accessible while maintaining medical accuracy."""

        else:
            prompt = f"Explain this medical diagnosis: {diagnosis} with {confidence:.1%} confidence."

        return self.generate(prompt, system_prompt=system_prompt, temperature=0.5)

    def answer_question(
        self,
        question: str,
        context: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """
        Answer a medical question with context awareness.

        Args:
            question: The user's question
            context: Optional context (e.g., recent diagnosis)
            conversation_history: Optional list of previous messages

        Returns:
            Answer to the question
        """
        system_prompt = """You are a knowledgeable medical AI assistant.
Provide accurate, evidence-based information while:
- Being clear and accessible
- Acknowledging limitations
- Recommending professional medical consultation when appropriate
- Staying within your expertise
- Being empathetic and supportive"""

        # Build prompt with context
        prompt = ""

        if context:
            prompt += f"Context: {context}\n\n"

        if conversation_history:
            prompt += "Previous conversation:\n"
            for msg in conversation_history[-3:]:  # Last 3 messages for context
                role = msg.get('role', 'user')
                content = msg.get('content', '')
                prompt += f"{role}: {content}\n"
            prompt += "\n"

        prompt += f"Question: {question}"

        return self.generate(prompt, system_prompt=system_prompt, temperature=0.6)


# Global instance
_ollama_service = None


def get_ollama_service() -> OllamaService:
    """Get or create the global Ollama service instance."""
    global _ollama_service
    if _ollama_service is None:
        _ollama_service = OllamaService()
    return _ollama_service
