# agents/diagnostic/__init__.py
from .agent import DiagnosticAgent
from .inference import DiagnosticInferenceEngine
from .prompts import BIOGPT_PROMPTS
from pathlib import Path
from models import ModelRegistry
import torch

class DiagnosticAgent:
    def __init__(self):
        self.model = ModelRegistry.load_checkpoint(
            "biogpt-epilepsy-v1",
            Path("models/checkpoints/diagnostic/biogpt/epilepsy_v1.pt"),
            map_device=True  # Auto GPU detection
        )
        self.model.eval()  # Set to inference mode

    def analyze_clinical_text(self, text):
        inputs = self.model.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs
__all__ = ['DiagnosticAgent', 'DiagnosticInferenceEngine', 'BIOGPT_PROMPTS']