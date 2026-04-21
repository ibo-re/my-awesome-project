import torch
import torch.nn as nn
import torch.nn.functional as F
from ..model_registry import ModelRegistry


@ModelRegistry.register("segmentation")
class MedicalSegmentationModel(nn.Module):
    """
    Medical image segmentation model for various imaging modalities.
    Supports different segmentation tasks and can be adapted for different organs.
    """

    def __init__(self, backbone="unet3d", num_classes=3, pretrained=True, in_channels=1):
        """
        Initializes the segmentation model.

        Args:
            backbone: The backbone architecture to use (default: 'unet3d')
            num_classes: Number of classes for segmentation (default: 3)
            pretrained: Whether to use a pretrained model (default: True)
            in_channels: Number of input channels (default: 1)
        """
        super(MedicalSegmentationModel, self).__init__()

        self.backbone_name = backbone
        self.in_channels = in_channels
        self.num_classes = num_classes

        # Select the backbone architecture
        if backbone == "unet3d":
            from .unet3d import UNet3D
            # Remove pretrained parameter as it's not supported in the UNet3D implementation
            self.backbone = UNet3D(
                in_channels=self.in_channels, 
                out_channels=self.num_classes,
                feature_maps=[32, 64, 128, 256]  # Default feature maps
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Additional layers or modifications can be added here for specific tasks
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        """
        Forward pass through the model.

        Args:
            x: Input tensor of shape (batch_size, in_channels, D, H, W)

        Returns:
            Logits during training, or probability map during inference.
        """
        x = self.backbone(x)

        if self.training:
            return x  # Return logits during training
        else:
            return self.softmax(x)  # Apply softmax during inference

    def predict_mask(self, image):
        """
        Generate a segmentation mask from the input image.

        Args:
            image: The input image tensor (should be of shape (in_channels, D, H, W))

        Returns:
            Segmentation mask (2D or 3D depending on input shape).
        """
        self.eval()  # Set the model to evaluation mode
        with torch.no_grad():
            # Add batch dimension for inference
            output = self.forward(image.unsqueeze(0))  # (1, in_channels, D, H, W)

        # Squeeze the batch dimension and get the predicted mask
        return output.squeeze(0).argmax(dim=0)  # Return the class with the highest probability for each pixel/voxel

    def predict(self, image):
        """
        Generate the segmentation output for a batch of images.

        Args:
            image: Input tensor of shape (batch_size, in_channels, D, H, W)

        Returns:
            Segmentation output as softmax probabilities or logits.
        """
        self.eval()
        with torch.no_grad():
            return self.forward(image)  # Return softmax probabilities if in eval mode

