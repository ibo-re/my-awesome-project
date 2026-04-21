# /agents/eeg/__init__.py
from .agent import EEGAgent
from pathlib import Path
from models import ModelRegistry

class EEGAgent:
    def __init__(self):
        self.model = ModelRegistry.load_checkpoint(
            "eeg_ct_epilepsy",
            Path("models/checkpoints/eeg/cnn_transformer/seizure_v3.pt"),
            strict=True  # Ensure architecture match
        )
        self.model.eval()
        self.threshold = 2.5  # Clinical validation threshold

    def detect_anomalies(self, eeg_window):
        features = self.model(eeg_window)
        return features > self.threshold
__all__ = ['EEGAgent']