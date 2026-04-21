# models/imaging/__init__.py
from .unet3d import UNet3D
from .segmentation import MedicalSegmentationModel
from .resnet3d import ResNet3D, ResNet3D34, ResNet3D50, ResNet3DSmall
from ..model_registry import ModelRegistry
register_model = ModelRegistry.register

# Auto-register models with epilepsy-specific configurations
@register_model("unet3d-epilepsy", config={
    "in_channels": 1,
    "out_channels": 4,  # WM/GM/CSF/Lesion
    "init_features": 32,
    "depth": 4
})
class UNet3DEpilepsy(UNet3D):
    """3D U-Net specialized for epilepsy lesion segmentation"""
    pass

@register_model("hippocampus-segmentation", config={
    "encoder_name": "resnet34",
    "classes": 3  # Hippocampus proper/DG/Subiculum
})
class HippocampusSegmentation(MedicalSegmentationModel):
    """DeepLabV3+ for hippocampal subfield segmentation"""
    pass

__all__ = [
    'UNet3D',
    'MedicalSegmentationModel',
    'UNet3DEpilepsy',
    'HippocampusSegmentation',
    'ResNet3D',
    'ResNet3D34',
    'ResNet3D50',
    'ResNet3DSmall'
]

# Auto-initialize medical imaging models
try:
    from . import unet3d, segmentation, resnet3d  # Trigger registry
except ImportError as e:
    raise RuntimeError(f"Medical imaging models failed to initialize: {str(e)}") from e