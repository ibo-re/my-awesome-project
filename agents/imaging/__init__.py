# /agents/imaging/__init__.py
from .agent import ImagingAgent
from pathlib import Path
from models import ModelRegistry
import torch
class ImagingAgent:
    def __init__(self, device="auto"):
        self.device = self._get_device(device)
        self.model = ModelRegistry.load_checkpoint(
            "unet3d-epilepsy",
            Path("models/checkpoints/imaging/unet3d/hippocampus_v2.pt"),
            map_device=self.device
        )
        self.model.eval()

    def _get_device(self, device):
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def segment_mri(self, scan):
        scan = scan.to(self.device)
        with torch.no_grad():
            return self.model(scan)
__all__ = ['ImagingAgent']