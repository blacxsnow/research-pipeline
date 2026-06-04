from __future__ import annotations

import numpy as np
import pytest

from src.training.target_generator import TargetGenerator, RPeakTargetConfig


class TestRPeakTargetConfig:
    def test_default(self):
        cfg = RPeakTargetConfig()
        assert cfg.method == "gaussian"
        assert cfg.sigma_ms == 8.0
        assert cfg.kernel_radius_ms == 24.0

    def test_invalid_method(self):
        with pytest.raises(AssertionError):
            RPeakTargetConfig(method="invalid")

    def test_negative_sigma(self):
        with pytest.raises(AssertionError):
            RPeakTargetConfig(sigma_ms=-1.0)

    def test_zero_radius(self):
        with pytest.raises(AssertionError):
            RPeakTargetConfig(kernel_radius_ms=-1.0)


class TestBinaryTarget:
    def test_single_peak(self):
        cfg = RPeakTargetConfig(method="binary")
        target = TargetGenerator.r_peak_map(
            peaks=np.array([5000], dtype=np.float64),
            signal_length=10000,
            sampling_rate=500,
            config=cfg,
        )
        assert target.shape == (1, 10000)
        assert target[0, 5000] == 1.0
        assert target[0, 4999] == 0.0
        assert target[0, 5001] == 0.0
        assert target.sum() == 1.0

    def test_multi_peak(self):
        cfg = RPeakTargetConfig(method="binary")
        target = TargetGenerator.r_peak_map(
            peaks=np.array([100, 200, 300], dtype=np.float64),
            signal_length=1000,
            sampling_rate=500,
            config=cfg,
        )
        assert target[0, 100] == 1.0
        assert target[0, 200] == 1.0
        assert target[0, 300] == 1.0
        assert target.sum() == 3.0

    def test_empty_peaks(self):
        cfg = RPeakTargetConfig(method="binary")
        target = TargetGenerator.r_peak_map(
            peaks=np.array([], dtype=np.float64),
            signal_length=1000,
            sampling_rate=500,
            config=cfg,
        )
        assert target.shape == (1, 1000)
        assert target.sum() == 0.0


class TestGaussianTarget:
    def test_peak_at_center(self):
        cfg = RPeakTargetConfig(method="gaussian", sigma_ms=8.0, kernel_radius_ms=24.0)
        target = TargetGenerator.r_peak_map(
            peaks=np.array([500], dtype=np.float64),
            signal_length=1000,
            sampling_rate=500,
            config=cfg,
        )
        assert target.shape == (1, 1000)
        assert target[0, 500] == pytest.approx(1.0, abs=1e-3), "peak should be 1.0"
        # Should decay symmetrically
        r = int(24e-3 * 500)
        assert target[0, 500 - r] > 0
        assert target[0, 500 + r] > 0
        assert target[0, 500 - r - 1] == 0.0
        assert target[0, 500 + r + 1] == 0.0

    def test_two_peaks_overlap(self):
        cfg = RPeakTargetConfig(method="gaussian", sigma_ms=8.0, kernel_radius_ms=24.0)
        target = TargetGenerator.r_peak_map(
            peaks=np.array([500, 510], dtype=np.float64),
            signal_length=1000,
            sampling_rate=500,
            config=cfg,
        )
        # At the midpoint (505) the max of two Gaussians should be > each single Gaussian at that point
        assert target[0, 505] > 0


class TestTriangularTarget:
    def test_peak_at_center(self):
        cfg = RPeakTargetConfig(method="triangular", kernel_radius_ms=20.0)
        target = TargetGenerator.r_peak_map(
            peaks=np.array([500], dtype=np.float64),
            signal_length=1000,
            sampling_rate=500,
            config=cfg,
        )
        assert target.shape == (1, 1000)
        assert target[0, 500] == pytest.approx(1.0, abs=1e-6)
        # 20ms radius at 500Hz = 10 samples
        # sample 495: distance=5, value=1-5/10=0.5
        assert target[0, 495] == pytest.approx(0.5, abs=1e-6)
        assert target[0, 505] == pytest.approx(0.5, abs=1e-6)
        # sample 490: distance=10, value=1-10/10=0.0
        assert target[0, 490] == pytest.approx(0.0, abs=1e-6)
        assert target[0, 510] == pytest.approx(0.0, abs=1e-6)

    def test_value_range(self):
        cfg = RPeakTargetConfig(method="triangular", kernel_radius_ms=20.0)
        target = TargetGenerator.r_peak_map(
            peaks=np.array([500], dtype=np.float64),
            signal_length=1000,
            sampling_rate=500,
            config=cfg,
        )
        assert np.all(target >= 0.0)
        assert np.all(target <= 1.0)


class TestEdgeCases:
    def test_peak_at_start(self):
        cfg = RPeakTargetConfig(method="binary")
        target = TargetGenerator.r_peak_map(
            peaks=np.array([0], dtype=np.float64),
            signal_length=100,
            sampling_rate=500,
            config=cfg,
        )
        assert target[0, 0] == 1.0

    def test_peak_at_end(self):
        cfg = RPeakTargetConfig(method="binary")
        target = TargetGenerator.r_peak_map(
            peaks=np.array([99], dtype=np.float64),
            signal_length=100,
            sampling_rate=500,
            config=cfg,
        )
        assert target[0, 99] == 1.0

    def test_peak_outside_range(self):
        cfg = RPeakTargetConfig(method="binary")
        target = TargetGenerator.r_peak_map(
            peaks=np.array([-1, 1000], dtype=np.float64),  # both invalid
            signal_length=100,
            sampling_rate=500,
            config=cfg,
        )
        assert target.sum() == 0.0

    def test_single_sample_signal(self):
        cfg = RPeakTargetConfig(method="binary")
        target = TargetGenerator.r_peak_map(
            peaks=np.array([0], dtype=np.float64),
            signal_length=1,
            sampling_rate=500,
            config=cfg,
        )
        assert target.shape == (1, 1)
        assert target[0, 0] == 1.0
