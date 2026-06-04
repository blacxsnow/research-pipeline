from __future__ import annotations

import torch
import torch.nn as nn


class CNNEncoder(nn.Module):
    """CNN encoder for ECG signal feature extraction.
    
    Input: (batch, in_channels, window_size)
    Output: (batch, hidden_dim, feature_map_size)
    """
    
    def __init__(self, in_channels: int = 1, hidden_dim: int = 64):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(64, hidden_dim, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(32)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))  # (batch, 32, window)
        x = self.pool(x)                         # (batch, 32, window/2)
        x = self.relu(self.bn2(self.conv2(x)))  # (batch, 64, window/2)
        x = self.pool(x)                         # (batch, 64, window/4)
        x = self.relu(self.bn3(self.conv3(x)))  # (batch, hidden_dim, window/4)
        return x


class ResBlock1D(nn.Module):
    """1D Residual block with two Conv-BN-ReLU layers and skip connection."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class ResNet1DEncoder(nn.Module):
    """1D ResNet encoder preserving temporal dimension.

    Architecture: stem conv -> 3 residual stages (stride 2 downsample) -> no pooling.

    Input:  (batch, in_channels, window_size)
    Output: (batch, hidden_dim, window_size // 8)
    """

    def __init__(self, in_channels: int = 1, hidden_dim: int = 32, n_blocks: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        self.stage1 = self._make_stage(32, 64, n_blocks=n_blocks)
        self.stage2 = self._make_stage(64, hidden_dim, n_blocks=n_blocks)
        self.stage3 = self._make_stage(hidden_dim, hidden_dim, n_blocks=n_blocks)

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, n_blocks: int) -> nn.Sequential:
        layers: list[nn.Module] = [
            nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
        ]
        for _ in range(n_blocks):
            layers.append(ResBlock1D(out_ch))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)       # (batch, 32, W)
        x = self.stage1(x)     # (batch, 64, W//2)
        x = self.stage2(x)     # (batch, hidden_dim, W//4)
        x = self.stage3(x)     # (batch, hidden_dim, W//8)
        return x


class RPeakHead(nn.Module):
    """R-Peak detection head.

    Input: (batch, hidden_dim, feature_map_size)
    Output: (batch, 1, feature_map_size)
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.conv = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.sigmoid(x)
        return x


class RPeakDetector(nn.Module):
    """Complete R-Peak detection model.

    Input: (batch, n_leads, window_size)
    Output: (batch, 1, window_size)
    """

    def __init__(self, in_channels: int = 1, hidden_dim: int = 32, encoder: str = "resnet", n_blocks: int = 4):
        super().__init__()
        if encoder == "resnet":
            self.encoder = ResNet1DEncoder(in_channels=in_channels, hidden_dim=hidden_dim, n_blocks=n_blocks)
        else:
            self.encoder = CNNEncoder(in_channels=in_channels, hidden_dim=hidden_dim)
        self.head = RPeakHead(hidden_dim=hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        output = self.head(features)
        output = nn.functional.interpolate(
            output, size=x.shape[-1], mode='linear', align_corners=False
        )
        return output

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Get intermediate features for visualization."""
        return self.encoder(x)
