# eeg/anomaly_detector.py
import torch
import torch.nn as nn
from torch.nn import functional as F
from ..model_registry import ModelRegistry
register_model = ModelRegistry.register


class EEGEncoder(nn.Module):
    """Temporal-spatial encoder for EEG signals"""

    def __init__(self, input_channels=21, hidden_size=128, latent_size=32):
        super().__init__()
        self.conv_stack = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=15, padding=7),  # Temporal conv
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=7, padding=3),
            nn.BatchNorm1d(128),
            nn.ELU(),
            nn.MaxPool1d(2),

            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc_mu = nn.Linear(256, latent_size)
        self.fc_logvar = nn.Linear(256, latent_size)

    def forward(self, x):
        # x shape: (batch, channels, time)
        x = self.conv_stack(x)
        x = x.view(x.size(0), -1)
        return self.fc_mu(x), self.fc_logvar(x)


class EEGDecoder(nn.Module):
    """EEG signal reconstruction decoder"""

    def __init__(self, latent_size=32, hidden_size=128, output_channels=21, output_length=256):
        super().__init__()
        self.output_length = output_length
        self.fc = nn.Sequential(
            nn.Linear(latent_size, 256),
            nn.ELU(),
            nn.Linear(256, 256 * output_length // 4),
            nn.ELU()
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose1d(256, 128, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(128),
            nn.ELU(),

            nn.ConvTranspose1d(128, 64, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(64),
            nn.ELU(),

            nn.Conv1d(64, output_channels, kernel_size=3, padding=1)
        )

    def forward(self, z):
        z = self.fc(z)
        z = z.view(z.size(0), 256, -1)
        return self.deconv(z)


@register_model("eeg_vae_epilepsy", config={
    "input_channels": 21,  # Standard EEG electrode count
    "latent_size": 32,  # Compressed representation
    "recon_loss_weight": 0.7,  # Weight for reconstruction vs KL loss
    "beta": 0.1,  # KL loss weight
    "input_length": 256  # 1s of data at 256Hz
})
class EEGAnomalyDetector(nn.Module):
    """VAE-based EEG anomaly detector optimized for epileptiform activity"""

    def __init__(self, input_channels, latent_size, recon_loss_weight, beta, input_length, **kwargs):
        """
        Initialize VAE anomaly detector.

        Args:
            input_channels: Number of EEG channels
            latent_size: Size of latent representation
            recon_loss_weight: Weight for reconstruction loss
            beta: Weight for KL divergence loss
            input_length: Input sequence length
            **kwargs: Additional config parameters (ignored for compatibility)
        """
        super().__init__()
        self.encoder = EEGEncoder(input_channels, latent_size=latent_size)
        self.decoder = EEGDecoder(latent_size, output_channels=input_channels,
                                  output_length=input_length)
        self.recon_loss_weight = recon_loss_weight
        self.beta = beta

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # Input validation
        if x.dim() != 3:
            raise ValueError(f"Expected 3D input tensor (batch, channels, time), got {x.dim()}D tensor")
        
        batch_size, channels, time_len = x.shape
        if channels != self.encoder.conv_stack[0].in_channels:
            raise ValueError(f"Expected {self.encoder.conv_stack[0].in_channels} input channels, got {channels}")
        
        if time_len != 256:  # Expected input length for this model
            raise ValueError(f"Expected input time length of 256, got {time_len}")
        
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)

        # Reconstruction loss (MSE + spectral contrast)
        recon_loss = (F.mse_loss(x_recon, x) + 
                      0.3 * self.spectral_contrast_loss(x_recon, x))

        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        return {
            "recon": x_recon,
            "loss": self.recon_loss_weight * recon_loss + self.beta * kl_loss,
            "mu": mu,
            "logvar": logvar
        }

    def spectral_contrast_loss(self, recon, original):
        """Penalize spectral distribution discrepancies"""
        orig_spectra = torch.fft.rfft(original, dim=-1).abs()
        recon_spectra = torch.fft.rfft(recon, dim=-1).abs()
        return F.kl_div(
            F.log_softmax(recon_spectra, dim=-1),
            F.softmax(orig_spectra, dim=-1),
            reduction='batchmean'
        )

    def detect_anomaly(self, x, threshold=3.0):
        """Detect epileptiform activity using reconstruction error"""
        with torch.no_grad():
            outputs = self.forward(x)
            error = F.mse_loss(outputs['recon'], x, reduction='none')
            return error.mean(dim=(1, 2)) > threshold