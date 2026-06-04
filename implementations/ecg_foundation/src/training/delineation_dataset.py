from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from src.training.target_generator import (
    DelineationTargetConfig,
    delineation_map,
)

logger = logging.getLogger(__name__)

# Landmark names — matches Delineation dataclass field order
LANDMARKS = [
    "p_onset", "p_peak", "p_offset",
    "qrs_onset", "r_peak", "qrs_offset",
    "t_onset", "t_peak", "t_offset",
]

# Multi-task R-peak: split signed (LUDB/QTDB) and abs (ISP) conventions
LANDMARKS_MT = [
    "p_onset", "p_peak", "p_offset",
    "qrs_onset", "r_peak_signed", "qrs_offset",
    "t_onset", "t_peak", "t_offset",
    "r_peak_abs",
]


@dataclass
class WindowInfo:
    record_id: str
    start: int
    end: int
    r_peak_positions: np.ndarray  # positions within window
    beat_landmarks: dict          # landmark_name -> list of (value_in_window,)
    mask: np.ndarray              # (9,) bool — which landmarks are valid
    fs: int = 250                 # sampling rate for this window


class DelineationDataset(Dataset):
    """Dataset for delineation training.

    Produces windows centered on R-peaks with N-channel Gaussian targets
    and a mask indicating which landmarks have annotations.
    N=9 (LANDMARKS) or N=10 (LANDMARKS_MT for multi-task R-peak).

    Returns:
        signal: (1, W) float32
        target: (n_landmarks, W) float32 — Gaussian maps per landmark
        mask:   (n_landmarks,) bool — True if landmark is annotated
    """

    def __init__(
        self,
        records: list,
        window_size: int = 256,
        lead_name: str | None = None,
        target_config: DelineationTargetConfig | None = None,
        augment: bool = False,
        random_offset: bool = True,
        multi_task_rpeak: bool = False,
    ):
        self.window_size = window_size
        self.lead_name = lead_name
        self.target_config = target_config or DelineationTargetConfig()
        self.augment = augment
        self.random_offset = random_offset
        self.fs = 250  # default, updated from records
        self.multi_task_rpeak = multi_task_rpeak
        if self.multi_task_rpeak:
            self.landmarks = LANDMARKS_MT
            self.n_landmarks = 10
        else:
            self.landmarks = LANDMARKS
            self.n_landmarks = 9

        self.windows: list[WindowInfo] = []
        self.signal_cache: dict[str, np.ndarray] = {}
        self._prepare_data(records)

    def _prepare_data(self, records):
        """Extract windows from records.

        Uses beat index (not window bounds) to look up landmarks,
        ensuring each window's landmarks belong to the correct beat.
        """
        margin = self.window_size // 8  # 32 for W=256

        for rec in records:
            if rec.delineation is None or rec.r_peaks is None:
                continue

            # Get signal — use primary lead of each dataset
            if self.lead_name and self.lead_name in rec.metadata.lead_names:
                lead = self.lead_name
            else:
                lead = rec.metadata.primary_lead
            lead_idx = rec.metadata.lead_names.index(lead)

            signal = rec.signal[lead_idx]
            fs = rec.metadata.source_fs
            self.fs = fs  # store for target generation

            # Cache signal
            rec_id = getattr(rec, "record_id", "unknown")
            self.signal_cache[rec_id] = signal

            # Get delineation for the resolved lead
            del_dict = rec.delineation
            if isinstance(del_dict, dict):
                del_obj = del_dict.get(lead, list(del_dict.values())[0])
            else:
                del_obj = del_dict

            r_peaks = rec.r_peaks.get(lead, np.array([], dtype=np.int64))
            if len(r_peaks) == 0:
                continue

            n_samples = len(signal)

            # Check if delineation arrays match r_peaks by length
            delim_len = len(getattr(del_obj, "r_peak", []))
            arrays_match = delim_len == len(r_peaks)

            if not arrays_match and delim_len > 0:
                # QTDB: sparse delineation (~30 beats) vs ATR r_peaks (~1100 beats).
                # Match by position within 150ms tolerance (1:1, greedy).
                q1c_r_peaks = del_obj.r_peak
                align_tol = int(0.150 * fs)
                used_q1c = set()
                atr_to_q1c = {}

                for atr_idx, atr_pos in enumerate(r_peaks):
                    dists = np.abs(q1c_r_peaks - atr_pos)
                    best_q1c = np.argmin(dists)
                    if best_q1c not in used_q1c and dists[best_q1c] <= align_tol:
                        atr_to_q1c[atr_idx] = best_q1c
                        used_q1c.add(best_q1c)

                # Build aligned arrays: matched beats get Q1C values, else -1
                lm_arrays = {}
                for lm_name in LANDMARKS:
                    arr = getattr(del_obj, lm_name, None)
                    if arr is not None:
                        aligned = np.full(len(r_peaks), -1, dtype=np.int64)
                        for atr_idx, q1c_idx in atr_to_q1c.items():
                            if q1c_idx < len(arr):
                                aligned[atr_idx] = arr[q1c_idx]
                        lm_arrays[lm_name] = aligned

                iter_indices = sorted(atr_to_q1c.keys())
            else:
                # LUDB: arrays match r_peaks by length
                lm_arrays = {}
                for lm_name in LANDMARKS:
                    arr = getattr(del_obj, lm_name, None)
                    if arr is not None and len(arr) == len(r_peaks):
                        lm_arrays[lm_name] = arr
                iter_indices = range(len(r_peaks))

            # Iterate by beat index
            for beat_idx in iter_indices:
                peak_pos = int(r_peaks[beat_idx])

                # Center window on R-peak (with optional random offset)
                if self.random_offset:
                    offset = np.random.randint(-margin, margin + 1)
                    center = peak_pos + offset
                else:
                    center = peak_pos

                start = center - self.window_size // 2
                end = start + self.window_size

                if start < 0 or end > n_samples:
                    continue

                # Look up landmarks by beat index
                beat_landmarks = {}
                mask = np.zeros(9, dtype=bool)

                r_rel = peak_pos - start
                beat_landmarks["r_peak"] = np.array([r_rel], dtype=np.int64)
                mask[LANDMARKS.index("r_peak")] = True

                for lm_idx, lm_name in enumerate(LANDMARKS):
                    if lm_name == "r_peak":
                        continue
                    if lm_name not in lm_arrays:
                        continue

                    val = int(lm_arrays[lm_name][beat_idx])
                    if val < 0:
                        continue  # missing landmark

                    rel_val = val - start
                    if 0 <= rel_val < self.window_size:
                        beat_landmarks[lm_name] = np.array([rel_val], dtype=np.int64)
                        mask[lm_idx] = True

                # Multi-task R-peak: remap r_peak based on dataset origin
                if self.multi_task_rpeak:
                    is_isp_abs = rec_id.startswith("isp_") and not rec_id.startswith("isp_signed_")
                    beat_landmarks_mt = {}
                    mask_mt = np.zeros(len(LANDMARKS_MT), dtype=bool)
                    for mt_name in LANDMARKS_MT:
                        if mt_name in ("r_peak_signed", "r_peak_abs"):
                            continue
                        if mt_name in beat_landmarks:
                            beat_landmarks_mt[mt_name] = beat_landmarks[mt_name]
                            mask_mt[LANDMARKS_MT.index(mt_name)] = mask[LANDMARKS.index(mt_name)]
                    if "r_peak" in beat_landmarks:
                        if is_isp_abs:
                            beat_landmarks_mt["r_peak_abs"] = beat_landmarks["r_peak"]
                            mask_mt[LANDMARKS_MT.index("r_peak_abs")] = True
                        else:
                            beat_landmarks_mt["r_peak_signed"] = beat_landmarks["r_peak"]
                            mask_mt[LANDMARKS_MT.index("r_peak_signed")] = True
                    beat_landmarks = beat_landmarks_mt
                    mask = mask_mt

                self.windows.append(WindowInfo(
                    record_id=rec_id,
                    start=start,
                    end=end,
                    r_peak_positions=np.array([r_rel]),
                    beat_landmarks=beat_landmarks,
                    mask=mask,
                    fs=fs,
                ))

        logger.info(
            "DelineationDataset: %d windows from %d records",
            len(self.windows),
            len([w for w in set(w.record_id for w in self.windows)]),
        )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        win = self.windows[idx]

        # Load signal window (will be loaded from pre-cached data in practice)
        # For now, store signal slices in __init__
        signal = self._get_signal_window(win)

        # Generate 9-channel target
        target, mask = self._make_target(win)

        # Augmentation
        if self.augment:
            signal, target = self._augment(signal, target)

        # Per-window z-score
        mean = signal.mean()
        std = signal.std() + 1e-8
        signal = (signal - mean) / std

        # Reshape
        signal_t = torch.FloatTensor(signal).unsqueeze(0)         # (1, W)
        target_t = torch.FloatTensor(target)                      # (n_landmarks, W)
        mask_t = torch.BoolTensor(mask)                           # (n_landmarks,)

        return signal_t, target_t, mask_t, int(win.fs)

    def _get_signal_window(self, win: WindowInfo) -> np.ndarray:
        """Get signal from cache."""
        if win.record_id in self.signal_cache:
            return self.signal_cache[win.record_id][win.start:win.end].copy()
        return np.zeros(self.window_size, dtype=np.float32)

    def _make_target(self, win: WindowInfo) -> tuple[np.ndarray, np.ndarray]:
        """Generate target and mask for a window."""
        target = np.zeros((self.n_landmarks, self.window_size), dtype=np.float32)
        mask = np.zeros(self.n_landmarks, dtype=bool)

        sigma_samples = (self.target_config.sigma_ms / 1000.0) * win.fs
        radius_samples = int((self.target_config.kernel_radius_ms / 1000.0) * win.fs)
        if radius_samples < 1:
            radius_samples = 1

        for lm_idx, lm_name in enumerate(self.landmarks):
            if lm_name not in win.beat_landmarks:
                continue

            vals = win.beat_landmarks[lm_name]
            if len(vals) == 0:
                continue

            mask[lm_idx] = True

            for p in vals:
                p = int(p)
                if p < 0 or p >= self.window_size:
                    continue
                start = max(0, p - radius_samples)
                end = min(self.window_size, p + radius_samples + 1)
                rng = np.arange(start, end, dtype=np.float32)
                g = np.exp(-0.5 * ((rng - p) / sigma_samples) ** 2)
                target[lm_idx, start:end] = np.maximum(target[lm_idx, start:end], g)

        return target, mask

    def _augment(self, signal: np.ndarray, target: np.ndarray):
        """Apply augmentation: Gaussian noise + random time shift."""
        if np.random.random() < 0.5:
            signal = signal + np.random.normal(0, 0.01, signal.shape).astype(np.float32)
        if np.random.random() < 0.5:
            shift = np.random.randint(-10, 11)
            signal = np.roll(signal, shift)
            target = np.roll(target, shift, axis=1)
        return signal, target


class DelineationDatasetCached(DelineationDataset):
    """DelineationDataset with pre-cached signal windows for fast training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cache_signals()

    def _cache_signals(self):
        """Pre-cache all signal windows into memory."""
        # Group windows by record
        records_cache = {}
        for win in self.windows:
            rid = win.record_id
            if rid not in records_cache:
                records_cache[rid] = None  # placeholder

        self.signal_cache = {}
        # Will be populated by caller
        logger.info("Signal cache ready for %d records", len(records_cache))

    def set_signal_cache(self, record_id: str, signal: np.ndarray):
        """Set cached signal for a record."""
        self.signal_cache[record_id] = signal

    def _get_signal_window(self, win: WindowInfo) -> np.ndarray:
        """Get signal from cache."""
        if win.record_id in self.signal_cache:
            return self.signal_cache[win.record_id][win.start:win.end].copy()
        return np.zeros(self.window_size, dtype=np.float32)
