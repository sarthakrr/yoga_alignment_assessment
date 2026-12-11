"""Temporal smoothing, outlier rejection, and hysteresis utilities."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional

import numpy as np
from scipy.signal import savgol_filter


class TemporalAngleFilter:
    """Per-joint smoothing and outlier rejection for consecutive video frames."""

    def __init__(
        self,
        alpha: float = 0.35,
        window_size: int = 5,
        max_jump_deg: float = 40.0,
    ) -> None:
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self.window_size = max(3, int(window_size))
        self.max_jump_deg = float(max_jump_deg)
        self._ema_values: Dict[str, float] = {}
        self._histories: Dict[str, Deque[float]] = {}
        self._consecutive_outliers: Dict[str, int] = {}

    def reset(self) -> None:
        """Clear all filter buffers."""
        self._ema_values.clear()
        self._histories.clear()
        self._consecutive_outliers.clear()

    def update(self, key: str, raw_value: Optional[float]) -> Optional[float]:
        """Update filter state for `key` and return smoothed angle (or None)."""
        if raw_value is None or not np.isfinite(raw_value):
            return self._ema_values.get(key)

        history = self._histories.setdefault(key, deque(maxlen=self.window_size))
        prev_ema = self._ema_values.get(key)

        # Reject isolated single-frame spikes unless confirmed across consecutive frames.
        if prev_ema is not None and abs(raw_value - prev_ema) > self.max_jump_deg:
            outliers = self._consecutive_outliers.get(key, 0) + 1
            self._consecutive_outliers[key] = outliers
            if outliers < 3:
                return prev_ema
        self._consecutive_outliers[key] = 0

        history.append(float(raw_value))
        median_val = float(np.median(list(history)))

        if prev_ema is None:
            smoothed = median_val
        else:
            # Blend EMA with rolling median to suppress jitter while staying responsive.
            blended_input = 0.65 * float(raw_value) + 0.35 * median_val
            smoothed = self.alpha * blended_input + (1.0 - self.alpha) * prev_ema

        self._ema_values[key] = float(smoothed)
        return self._ema_values[key]

    @staticmethod
    def smooth_series(values: list[float], window_length: int = 7, polyorder: int = 2) -> list[float]:
        """Apply Savitzky-Golay smoothing to an offline angle time-series."""
        arr = np.asarray(values, dtype=float)
        n = len(arr)
        if n < 5:
            return arr.tolist()
        win = min(window_length, n if n % 2 == 1 else n - 1)
        if win <= polyorder:
            return arr.tolist()
        return savgol_filter(arr, window_length=win, polyorder=polyorder).tolist()


class HysteresisGate:
    """Prevents flickering corrective messages when angles hover near boundaries."""

    def __init__(self, min_persistence_frames: int = 5) -> None:
        self.min_persistence_frames = max(1, int(min_persistence_frames))
        self._active_key: Optional[str] = None
        self._candidate_key: Optional[str] = None
        self._candidate_count: int = 0

    def reset(self) -> None:
        self._active_key = None
        self._candidate_key = None
        self._candidate_count = 0

    def update(self, desired_key: Optional[str]) -> Optional[str]:
        """Switch active message key only after `min_persistence_frames` consecutive observations."""
        if desired_key == self._active_key:
            self._candidate_key = None
            self._candidate_count = 0
            return self._active_key

        if self._active_key is None:
            self._active_key = desired_key
            return self._active_key

        if desired_key == self._candidate_key:
            self._candidate_count += 1
        else:
            self._candidate_key = desired_key
            self._candidate_count = 1

        if self._candidate_count >= self.min_persistence_frames:
            self._active_key = desired_key
            self._candidate_key = None
            self._candidate_count = 0

        return self._active_key
