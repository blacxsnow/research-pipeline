from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class RPeakTargetConfig:
    method: str = "gaussian"
    sigma_ms: float = 8.0
    kernel_radius_ms: float = 24.0

    def __post_init__(self):
        assert self.method in ("gaussian", "binary", "triangular"), (
            f"unknown method '{self.method}'"
        )
        assert self.sigma_ms > 0, "sigma_ms must be positive"
        assert self.kernel_radius_ms > 0, "kernel_radius_ms must be positive"


class TargetGenerator:
    """Convert raw annotations into training target tensors."""

    @staticmethod
    def r_peak_map(
        peaks: np.ndarray,
        signal_length: int,
        sampling_rate: int,
        config: RPeakTargetConfig | None = None,
    ) -> np.ndarray:
        """Generate (1, T) target probability map from peak locations.

        Parameters
        ----------
        peaks : np.ndarray
            1D array of sample indices.
        signal_length : int
            Total number of samples in the signal.
        sampling_rate : int
            Sampling rate in Hz.
        config : RPeakTargetConfig or None
            Target generation configuration. Defaults to Gaussian, sigma=8ms,
            radius=24ms.

        Returns
        -------
        np.ndarray
            Shape (1, signal_length), float32.
        """
        if config is None:
            config = RPeakTargetConfig()

        target = np.zeros(signal_length, dtype=np.float32)

        sigma_s = config.sigma_ms / 1000.0
        sigma_samples = sigma_s * sampling_rate
        radius_s = config.kernel_radius_ms / 1000.0
        radius_samples = int(radius_s * sampling_rate)

        if radius_samples < 1:
            radius_samples = 1

        for p in peaks:
            p = int(p)
            if p < 0 or p >= signal_length:
                continue
            start = max(0, p - radius_samples)
            end = min(signal_length, p + radius_samples + 1)
            rng = np.arange(start, end, dtype=np.float32)

            if config.method == "binary":
                target[p] = 1.0
            elif config.method == "gaussian":
                g = np.exp(-0.5 * ((rng - p) / sigma_samples) ** 2)
                target[start:end] = np.maximum(target[start:end], g)
            elif config.method == "triangular":
                tri = 1.0 - np.abs(rng - p) / radius_samples
                tri = np.clip(tri, 0.0, 1.0)
                target[start:end] = np.maximum(target[start:end], tri)

        return target.reshape(1, -1)


# ---------------------------------------------------------------------------
# Delineation target generation
# ---------------------------------------------------------------------------

# Landmark order: must match Delineation dataclass field order
DELINEATION_LANDMARKS = [
    "p_onset", "p_peak", "p_offset",
    "qrs_onset", "r_peak", "qrs_offset",
    "t_onset", "t_peak", "t_offset",
]


@dataclass(frozen=True)
class DelineationTargetConfig:
    method: str = "gaussian"
    sigma_ms: float = 20.0
    kernel_radius_ms: float = 60.0


def delineation_map(
    delineation,
    r_peak: np.ndarray,
    signal_length: int,
    sampling_rate: int,
    config: DelineationTargetConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 9-channel Gaussian target maps for delineation landmarks.

    Parameters
    ----------
    delineation : Delineation
        Delineation dataclass with per-landmark arrays.
    r_peak : np.ndarray
        R-peak sample positions (used to identify which beats are in window).
    signal_length : int
        Window length T in samples.
    sampling_rate : int
        Sampling rate in Hz.
    config : DelineationTargetConfig or None
        Target generation configuration.

    Returns
    -------
    target : np.ndarray
        Shape (9, T), float32. Gaussian peaks at each landmark position.
    mask : np.ndarray
        Shape (9,), bool. True if landmark has valid annotation (> -1)
        for the current window.
    """
    if config is None:
        config = DelineationTargetConfig()

    n_landmarks = 9
    target = np.zeros((n_landmarks, signal_length), dtype=np.float32)
    mask = np.zeros(n_landmarks, dtype=bool)

    sigma_samples = (config.sigma_ms / 1000.0) * sampling_rate
    radius_samples = int((config.kernel_radius_ms / 1000.0) * sampling_rate)
    if radius_samples < 1:
        radius_samples = 1

    for lm_idx, lm_name in enumerate(DELINEATION_LANDMARKS):
        arr = getattr(delineation, lm_name, None)
        if arr is None:
            continue

        # Find which beats have this landmark in the current window
        # The window covers r_peak positions; we use the same indexing
        valid_vals = arr[arr >= 0]
        if len(valid_vals) == 0:
            continue

        mask[lm_idx] = True

        for val in valid_vals:
            p = int(val)
            if p < 0 or p >= signal_length:
                continue
            start = max(0, p - radius_samples)
            end = min(signal_length, p + radius_samples + 1)
            rng = np.arange(start, end, dtype=np.float32)

            if config.method == "gaussian":
                g = np.exp(-0.5 * ((rng - p) / sigma_samples) ** 2)
                target[lm_idx, start:end] = np.maximum(target[lm_idx, start:end], g)
            elif config.method == "binary":
                target[lm_idx, p] = 1.0

    return target, mask
