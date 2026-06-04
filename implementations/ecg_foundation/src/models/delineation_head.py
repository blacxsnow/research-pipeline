from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DelineationHead(nn.Module):
    """Per-sample convolution head for 9-landmark delineation.

    Input:  encoder features (B, hidden_dim, T')
    Output: 9-channel probability maps (B, 9, T'), interpolated to (B, 9, T)
    """

    def __init__(self, hidden_dim: int = 32, n_landmarks: int = 9):
        super().__init__()
        self.conv = nn.Conv1d(hidden_dim, n_landmarks, kernel_size=1)
        self.n_landmarks = n_landmarks

    def forward(self, features: torch.Tensor, target_length: int) -> torch.Tensor:
        """Forward pass.

        Args:
            features: (B, hidden_dim, T') from encoder
            target_length: original window length T for interpolation

        Returns:
            (B, 9, T) probability maps in [0, 1]
        """
        x = self.conv(features)            # (B, 9, T')
        x = F.interpolate(
            x, size=target_length, mode="linear", align_corners=False
        )                                   # (B, 9, T)
        return torch.sigmoid(x)


class DelineationModel(nn.Module):
    """Full delineation model: ResNet1D encoder + DelineationHead.

    Reuses the encoder from RPeakDetector for feature extraction.
    """

    def __init__(self, in_channels: int = 1, hidden_dim: int = 32,
                 n_blocks: int = 4, n_landmarks: int = 9):
        super().__init__()
        from src.models.rpeak_detector import ResNet1DEncoder
        self.encoder = ResNet1DEncoder(
            in_channels=in_channels, hidden_dim=hidden_dim, n_blocks=n_blocks
        )
        self.head = DelineationHead(hidden_dim=hidden_dim, n_landmarks=n_landmarks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, 1, T) input signal

        Returns:
            (B, 9, T) probability maps
        """
        features = self.encoder(x)                  # (B, hidden_dim, T//8)
        return self.head(features, x.shape[-1])     # (B, 9, T)
