import torch
from torch import nn
from ..model_registry import ModelRegistry
register_model = ModelRegistry.register


@register_model("unet3d-epilepsy", config={
    "in_channels": 1,
    "out_channels": 4,
    "feature_maps": [32, 64, 128, 256],
    "dropout": 0.5,  # Dropout rate in the decoder (optional)
    "batch_norm": True,  # Whether to use batch normalization
    "activation": "softmax"  # Activation function after the final layer
})
class UNet3D(nn.Module):
    def __init__(self, in_channels, out_channels, feature_maps, dropout=0.5, batch_norm=True, activation="softmax", **kwargs):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.dropout_rate = dropout
        self.batch_norm = batch_norm
        self.activation = activation

        # Encoder
        for features in feature_maps:
            self.encoder.append(
                nn.Sequential(
                    nn.Conv3d(in_channels, features, 3, padding=1),
                    nn.BatchNorm3d(features) if batch_norm else nn.Identity(),
                    nn.ReLU(),
                    nn.MaxPool3d(2)
                )
            )
            in_channels = features

        # Decoder
        reversed_features = list(reversed(feature_maps[:-1]))
        for features in reversed_features:
            self.decoder.append(
                nn.Sequential(
                    nn.ConvTranspose3d(features * 2, features, 2, stride=2),
                    nn.BatchNorm3d(features) if batch_norm else nn.Identity(),
                    nn.ReLU(),
                    nn.Conv3d(features, features, 3, padding=1),
                    nn.BatchNorm3d(features) if batch_norm else nn.Identity(),
                    nn.ReLU(),
                    nn.Dropout3d(self.dropout_rate) if self.dropout_rate > 0 else nn.Identity()  # Optional dropout
                )
            )

        # Final output layer
        self.final = nn.Conv3d(feature_maps[0], out_channels, 1)

    def forward(self, x):
        # Input validation
        if x.dim() != 5:
            raise ValueError(f"Expected 5D input tensor (batch, channels, depth, height, width), got {x.dim()}D tensor")
        
        batch_size, channels, depth, height, width = x.shape
        if channels != self.encoder[0][0].in_channels:
            raise ValueError(f"Expected {self.encoder[0][0].in_channels} input channels, got {channels}")
        
        # Check minimum dimensions for valid processing
        if depth < 8 or height < 8 or width < 8:
            raise ValueError(f"Input dimensions too small: {depth}x{height}x{width}. Minimum required: 8x8x8")
        
        skip_connections = []

        # Encoding
        for module in self.encoder:
            x = module(x)
            skip_connections.append(x)

        # Decoding
        for i, module in enumerate(self.decoder):
            x = module(torch.cat([x, skip_connections[-i - 1]], dim=1))

        x = self.final(x)

        # Apply activation function (Softmax for multi-class segmentation, Sigmoid for binary)
        if self.activation == "softmax":
            return torch.softmax(x, dim=1)  # Multi-class probability map
        elif self.activation == "sigmoid":
            return torch.sigmoid(x)  # Binary segmentation (single class)
        else:
            return x  # No activation, raw logits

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
