# models/eeg/cnn_transformer.py
import math
import torch
import torch.nn as nn
from ..model_registry import ModelRegistry
register_model = ModelRegistry.register


class EEGCNNEncoder(nn.Module):
    """EEG-optimized CNN encoder with temporal-spatial processing"""

    def __init__(self, in_channels=21, embed_dim=128, sampling_rate=256):
        super().__init__()
        self.sampling_rate = sampling_rate

        # Temporal convolution (5ms window at 256Hz)
        self.temp_conv = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=int(0.005 * sampling_rate)),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.MaxPool1d(2)
        )

        # Spatial convolution across channels
        self.spatial_conv = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.ELU(),
            nn.MaxPool1d(2)
        )

        # Multiscale feature fusion
        self.final_conv = nn.Conv1d(128, embed_dim, kernel_size=3, padding=1)

    def forward(self, x):
        # x shape: (batch, channels, time)
        x = self.temp_conv(x)  # Capture temporal patterns
        x = self.spatial_conv(x)  # Capture spatial correlations
        return self.final_conv(x)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for EEG time series"""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (seq_len, batch, d_model)
        seq_len = x.size(0)
        x = x + self.pe[:seq_len, :].unsqueeze(1)
        return self.dropout(x)


class EEGTransformerBlock(nn.Module):
    """Epilepsy-optimized transformer block with residual connections"""

    def __init__(self, embed_dim=128, num_heads=4, ff_dim=512, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim)
        )
        self.pos_encoder = PositionalEncoding(embed_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.pos_encoder(x)
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.ff(x)
        return self.norm2(x + self.dropout(ff_output))


@register_model("eeg_ct_epilepsy", config={
    "in_channels": 21,  # Standard 10-20 EEG channels
    "num_classes": 3,  # Interictal/Ictal/Preictal states
    "embed_dim": 128,
    "num_heads": 4,  # Optimal for medical time series
    "num_blocks": 3,
    "sampling_rate": 256,  # Typical clinical EEG sampling rate
    "dropout": 0.2
})
class CNNTransformerEEG(nn.Module):
    """Hybrid CNN-Transformer for epileptic seizure detection and analysis"""

    def __init__(self, in_channels, num_classes, embed_dim, num_heads,
                 num_blocks, sampling_rate, dropout, **kwargs):
        """
        Initialize CNN-Transformer model.

        Args:
            in_channels: Number of EEG channels
            num_classes: Number of output classes
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            num_blocks: Number of transformer blocks
            sampling_rate: Sampling rate in Hz
            dropout: Dropout rate
            **kwargs: Additional config parameters (ignored for compatibility)
        """
        super().__init__()

        self.cnn = EEGCNNEncoder(in_channels, embed_dim, sampling_rate)
        self.transformer = nn.ModuleList([
            EEGTransformerBlock(embed_dim, num_heads, embed_dim * 4, dropout)
            for _ in range(num_blocks)
        ])

        # Attention-based temporal pooling
        self.pool_attention = nn.MultiheadAttention(embed_dim, 1)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

        # Feature hooks for multimodal fusion
        self.feature_hook = None

    def forward(self, x):
        # Input validation
        if x.dim() != 3:
            raise ValueError(f"Expected 3D input tensor (batch, channels, time), got {x.dim()}D tensor")
        
        batch_size, channels, time_len = x.shape
        if channels != self.cnn.temp_conv[0].in_channels:
            raise ValueError(f"Expected {self.cnn.temp_conv[0].in_channels} input channels, got {channels}")
        
        if time_len < 32:  # Minimum time length for valid processing
            raise ValueError(f"Input time dimension too small: {time_len}. Minimum required: 32")
        
        # Input shape: (batch, channels, time)
        x = self.cnn(x)  # (batch, embed_dim, time//4)

        # Transformer processing
        x = x.permute(2, 0, 1)  # (time, batch, embed_dim)
        for block in self.transformer:
            x = block(x)

        # Temporal attention pooling
        query = torch.mean(x, dim=0, keepdim=True)
        context, _ = self.pool_attention(query, x, x)

        # Store features for downstream tasks
        self.feature_hook = context.squeeze(0)

        return self.classifier(self.feature_hook)

    def get_attention_maps(self, x):
        """Extract attention maps for clinical interpretation"""
        with torch.no_grad():
            x = self.cnn(x).permute(2, 0, 1)
            attention_maps = []
            for block in self.transformer:
                x = block(x)
                _, attn_weights = block.attention(x, x, x)
                attention_maps.append(attn_weights)
            return attention_maps