from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EncoderEntry:
    name: str
    description: str
    params: dict
    implemented: bool = False


ENCODER_REGISTRY: dict[str, EncoderEntry | None] = {
    "cnn1d": EncoderEntry(
        name="cnn1d",
        description="Basic 1D convolutional stack (3 Conv-BN-ReLU-MaxPool blocks)",
        params={"channels": (32, 64, 64), "kernel_sizes": (7, 5, 3)},
        implemented=True,
    ),
    "resnet1d": EncoderEntry(
        name="resnet1d",
        description="1D ResNet with residual blocks (stem + 3 stages, adaptive avg pool)",
        params={"stage_channels": (32, 64, 128), "blocks_per_stage": 2},
        implemented=True,
    ),
    "cnn_bilstm": None,
    "hybrid_cnn_transformer": None,
}
