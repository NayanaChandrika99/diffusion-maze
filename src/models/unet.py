"""
U-Net model for maze diffusion with timestep embeddings.

Architecture:
- Encoder-decoder with skip connections
- Conv -> GroupNorm -> SiLU blocks
- Sinusoidal time embeddings with MLP
- Input: 4 channels [noisy_path, walls, start, end]
- Output: 1 channel (predicted noise)
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal time embedding for diffusion models."""

    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: timestep tensor of shape [B]

        Returns:
            Time embedding of shape [B, embedding_dim]
        """
        half_dim = self.embedding_dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return emb


class TimeMLP(nn.Module):
    """MLP for processing time embeddings."""

    def __init__(self, time_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(time_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim)
        )

    def forward(self, time_emb: torch.Tensor) -> torch.Tensor:
        return self.mlp(time_emb)


class ConvBlock(nn.Module):
    """Convolutional block with time embedding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        groups: int = 8
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels)

        # Time embedding projection
        self.time_mlp = nn.Linear(time_dim, out_channels)

        # Residual connection
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, C, H, W]
            time_emb: Time embedding [B, time_dim]

        Returns:
            Output tensor [B, out_channels, H, W]
        """
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.silu(h)

        # Add time embedding
        time_emb = self.time_mlp(time_emb)[:, :, None, None]  # [B, C, 1, 1]
        h = h + time_emb

        h = self.conv2(h)
        h = self.norm2(h)
        h = F.silu(h)

        # Residual connection
        return h + self.residual_conv(x)


class Downsample(nn.Module):
    """Downsample by factor of 2 using strided convolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Upsample by factor of 2 using nearest neighbor + conv."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Nearest neighbor upsampling
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net model for maze diffusion.

    Input: [B, 4, H, W] - noisy_path + walls + start + end
    Output: [B, 1, H, W] - predicted noise
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 1,
        model_dim: int = 128,
        time_dim: int = 128,
        num_levels: int = 3,
        groups: int = 8
    ):
        super().__init__()

        self.model_dim = model_dim
        self.time_dim = time_dim
        self.num_levels = num_levels

        # Time embedding
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)

        # Initial projection
        self.input_proj = nn.Conv2d(in_channels, model_dim, 3, padding=1)

        # Encoder
        self.encoder_blocks = nn.ModuleList()
        self.encoder_downsamples = nn.ModuleList()

        channels = [model_dim] + [model_dim * (2 ** i) for i in range(num_levels)]

        for i in range(num_levels):
            in_ch, out_ch = channels[i], channels[i + 1]
            self.encoder_blocks.append(
                ConvBlock(in_ch, out_ch, time_dim, groups)
            )
            if i < num_levels - 1:  # Don't downsample after last level
                self.encoder_downsamples.append(Downsample(out_ch))

        # Middle block
        self.middle_block = ConvBlock(
            channels[-1], channels[-1], time_dim, groups
        )

        # Decoder
        self.decoder_blocks = nn.ModuleList()
        self.decoder_upsamples = nn.ModuleList()

        for i in range(num_levels):
            in_ch = channels[-1 - i] + channels[-2 - i] if i > 0 else channels[-1]
            out_ch = channels[-2 - i] if i > 0 else model_dim
            self.decoder_blocks.append(
                ConvBlock(in_ch, out_ch, time_dim, groups)
            )
            if i < num_levels - 1:  # Don't upsample after last level
                self.decoder_upsamples.append(Upsample(out_ch))

        # Output projection
        self.output_proj = nn.Conv2d(model_dim, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, in_channels, H, W]
            t: Timestep tensor [B]

        Returns:
            Predicted noise [B, out_channels, H, W]
        """
        # Time embedding
        time_emb = self.time_embedding(t)  # [B, time_dim]

        # Initial projection
        h = self.input_proj(x)  # [B, model_dim, H, W]

        # Encoder
        encoder_features = []
        for i, encoder_block in enumerate(self.encoder_blocks):
            h = encoder_block(h, time_emb)
            encoder_features.append(h)
            if i < len(self.encoder_downsamples):
                h = self.encoder_downsamples[i](h)

        # Middle block
        h = self.middle_block(h, time_emb)

        # Decoder
        for i, decoder_block in enumerate(self.decoder_blocks):
            # Skip connection
            if i < len(encoder_features):
                skip = encoder_features[-(i + 1)]
                h = torch.cat([h, skip], dim=1)

            h = decoder_block(h, time_emb)
            if i < len(self.decoder_upsamples):
                h = self.decoder_upsamples[i](h)

        # Output projection
        return self.output_proj(h)


def test_unet():
    """Test U-Net model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create model
    model = UNet(
        in_channels=4,
        out_channels=1,
        model_dim=64,  # Smaller for testing
        time_dim=64,
        num_levels=2
    ).to(device)

    # Test forward pass
    batch_size = 4
    height, width = 32, 32
    x = torch.randn(batch_size, 4, height, width).to(device)
    t = torch.randint(0, 1000, (batch_size,)).to(device)

    with torch.no_grad():
        output = model(x, t)

    print(f"Input shape: {x.shape}")
    print(f"Timestep shape: {t.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {num_params:,}")

    return model


if __name__ == "__main__":
    # Test the model
    model = test_unet()
    print("U-Net test completed successfully!")