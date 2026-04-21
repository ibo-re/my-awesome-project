# models/imaging/resnet3d.py
"""
3D ResNet for volumetric medical image classification.

Designed for brain MRI classification tasks (e.g., CN vs MCI vs AD).
Follows the same registration pattern as other models in this project.

Architecture based on:
- "Learning Spatiotemporal Features with 3D Convolutional Networks" (Tran et al.)
- Adapted for medical imaging with smaller input sizes
"""

import torch
import torch.nn as nn
from ..model_registry import ModelRegistry

register_model = ModelRegistry.register


class ResNet3DBlock(nn.Module):
    """
    Basic 3D ResNet block with residual connection.

    Uses pre-activation design (BN -> ReLU -> Conv) for better gradient flow.
    """

    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 downsample: nn.Module = None):
        super().__init__()

        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm3d(out_channels)

        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(out_channels)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet3DBottleneck(nn.Module):
    """
    Bottleneck block for deeper 3D ResNet (ResNet-50+).

    Uses 1x1x1 -> 3x3x3 -> 1x1x1 convolution pattern.
    """

    expansion = 4

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 downsample: nn.Module = None):
        super().__init__()

        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)

        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(out_channels)

        self.conv3 = nn.Conv3d(
            out_channels, out_channels * self.expansion,
            kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm3d(out_channels * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


@register_model("resnet3d-18", config={
    "in_channels": 1,
    "num_classes": 3,
    "layers": [2, 2, 2, 2],
    "block_type": "basic",
    "dropout": 0.5
})
@register_model("resnet3d-classification", config={
    "in_channels": 1,
    "num_classes": 3,
    "layers": [2, 2, 2, 2],
    "block_type": "basic",
    "dropout": 0.5
})
class ResNet3D(nn.Module):
    """
    3D ResNet for volumetric medical image classification.

    Supports ResNet-18, ResNet-34 (basic blocks) and ResNet-50+ (bottleneck blocks).
    Optimized for brain MRI with single-channel input.

    Args:
        in_channels: Number of input channels (1 for MRI)
        num_classes: Number of output classes (3 for CN/MCI/AD)
        layers: Number of blocks in each layer [layer1, layer2, layer3, layer4]
        block_type: 'basic' for ResNet-18/34, 'bottleneck' for ResNet-50+
        dropout: Dropout rate before final classifier

    Example:
        >>> model = ResNet3D(in_channels=1, num_classes=3)
        >>> x = torch.randn(2, 1, 64, 64, 64)  # (batch, channel, D, H, W)
        >>> logits = model(x)  # (2, 3)
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 3,
        layers: list = None,
        block_type: str = "basic",
        dropout: float = 0.5,
        **kwargs  # Accept extra args for compatibility
    ):
        super().__init__()

        if layers is None:
            layers = [2, 2, 2, 2]  # ResNet-18 default

        # Select block type
        if block_type == "basic":
            block = ResNet3DBlock
        elif block_type == "bottleneck":
            block = ResNet3DBottleneck
        else:
            raise ValueError(f"Unknown block_type: {block_type}")

        self.in_planes = 64
        self.dropout_rate = dropout

        # Initial convolution - smaller kernel for medical images
        self.conv1 = nn.Conv3d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # Residual layers
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Classification head
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Feature dimension (for multimodal fusion)
        self.feature_dim = 512 * block.expansion

        # Initialize weights
        self._initialize_weights()

    def _make_layer(self, block, planes: int, num_blocks: int, stride: int = 1):
        """Create a residual layer with multiple blocks."""
        downsample = None

        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(
                    self.in_planes, planes * block.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm3d(planes * block.expansion)
            )

        layers = []
        layers.append(block(self.in_planes, planes, stride, downsample))
        self.in_planes = planes * block.expansion

        for _ in range(1, num_blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """Initialize weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, channels, depth, height, width)

        Returns:
            Logits of shape (batch, num_classes)
        """
        # Input validation
        if x.dim() != 5:
            raise ValueError(
                f"Expected 5D input (batch, channels, D, H, W), got {x.dim()}D"
            )

        # Feature extraction
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)

        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before the final classifier.

        Useful for multimodal fusion where we need embeddings, not logits.

        Args:
            x: Input tensor of shape (batch, channels, depth, height, width)

        Returns:
            Features of shape (batch, feature_dim)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        return x

    def get_attention_maps(self, x: torch.Tensor) -> dict:
        """
        Get activation maps from each layer for interpretability.

        Args:
            x: Input tensor

        Returns:
            Dictionary with activation maps from each layer
        """
        activations = {}

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        activations['stem'] = x.clone()

        x = self.layer1(x)
        activations['layer1'] = x.clone()

        x = self.layer2(x)
        activations['layer2'] = x.clone()

        x = self.layer3(x)
        activations['layer3'] = x.clone()

        x = self.layer4(x)
        activations['layer4'] = x.clone()

        return activations


@register_model("resnet3d-34", config={
    "in_channels": 1,
    "num_classes": 3,
    "layers": [3, 4, 6, 3],
    "block_type": "basic",
    "dropout": 0.5
})
class ResNet3D34(ResNet3D):
    """ResNet-34 variant for deeper feature extraction."""
    pass


@register_model("resnet3d-50", config={
    "in_channels": 1,
    "num_classes": 3,
    "layers": [3, 4, 6, 3],
    "block_type": "bottleneck",
    "dropout": 0.5
})
class ResNet3D50(ResNet3D):
    """ResNet-50 variant with bottleneck blocks."""
    pass


# Lightweight version for limited GPU memory
@register_model("resnet3d-small", config={
    "in_channels": 1,
    "num_classes": 3,
    "layers": [1, 1, 1, 1],
    "block_type": "basic",
    "dropout": 0.3
})
class ResNet3DSmall(ResNet3D):
    """
    Lightweight ResNet-3D for limited GPU memory.

    Good for:
    - Initial experimentation
    - Limited dataset sizes
    - Low-memory GPUs
    """
    pass
