"""Leakage-free sliding window construction and train-only robust scaling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from source.metrosense.config import FailureEpisode


@dataclass
class WindowBatch:
    windows: np.ndarray  # shape (N, W, C), float32
    start_times: np.ndarray  # shape (N,), datetime64[us]
    end_times: np.ndarray  # shape (N,), datetime64[us]
    has_gap: np.ndarray  # shape (N,), bool
    raw_means: np.ndarray  # shape (N, C), float32


def load_partition_range(
    partitions_dir: str | Path,
    start_iso: str,
    end_iso: str,
    sensor_names: Sequence[str],
) -> pl.DataFrame:
    """Load Parquet partitions covering [start_iso, end_iso) in chronological order."""
    part_root = Path(partitions_dir)
    files = sorted(part_root.glob("month=*/data.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet partitions found under {part_root}")

    start_dt = datetime.fromisoformat(start_iso)
    end_dt = datetime.fromisoformat(end_iso)

    frames = []
    for f in files:
        df = pl.read_parquet(f, columns=["ts", *sensor_names])
        sub = df.filter((pl.col("ts") >= start_dt) & (pl.col("ts") < end_dt))
        if sub.height > 0:
            frames.append(sub)
    if not frames:
        return pl.DataFrame({"ts": [], **{s: [] for s in sensor_names}})
    return pl.concat(frames).sort("ts")


def build_sliding_windows(
    df: pl.DataFrame,
    sensor_names: Sequence[str],
    window_size: int,
    stride: int,
    max_gap_seconds: float,
) -> WindowBatch:
    """Build sliding windows without copying unnecessarily and detect inter-sample gaps."""
    n_rows = df.height
    if n_rows < window_size:
        c = len(sensor_names)
        return WindowBatch(
            windows=np.empty((0, window_size, c), dtype=np.float32),
            start_times=np.empty((0,), dtype="datetime64[us]"),
            end_times=np.empty((0,), dtype="datetime64[us]"),
            has_gap=np.empty((0,), dtype=bool),
            raw_means=np.empty((0, c), dtype=np.float32),
        )

    values = df.select(list(sensor_names)).to_numpy().astype(np.float32, copy=False)
    ts_arr = df["ts"].to_numpy().astype("datetime64[us]")
    dt_sec = np.diff(ts_arr).astype("timedelta64[s]").astype(np.float64)
    is_gap_step = dt_sec > max_gap_seconds

    starts = np.arange(0, n_rows - window_size + 1, stride, dtype=np.int64)
    # Build strided view for fast zero-copy slicing, then copy selected strided indices
    idx = starts[:, None] + np.arange(window_size, dtype=np.int64)[None, :]
    windows = np.ascontiguousarray(values[idx], dtype=np.float32)
    start_times = ts_arr[starts]
    end_times = ts_arr[starts + window_size - 1]
    raw_means = windows.mean(axis=1)

    if len(is_gap_step) > 0:
        # Prefix sum over step gaps inside each [start, start + window_size - 1)
        prefix = np.concatenate([[0], np.cumsum(is_gap_step.astype(np.int64))])
        gap_counts = prefix[starts + window_size - 1] - prefix[starts]
        has_gap = gap_counts > 0
    else:
        has_gap = np.zeros(len(starts), dtype=bool)

    return WindowBatch(
        windows=windows,
        start_times=start_times,
        end_times=end_times,
        has_gap=has_gap,
        raw_means=raw_means,
    )


class RobustChannelScaler:
    """Train-only robust channel scaler using median and MAD/IQR/std with safe per-type floors."""

    def __init__(self, scale_floor: float = 0.25, digital_indices: Sequence[int] = ()) -> None:
        self.scale_floor = float(scale_floor)
        self.digital_indices = set(int(i) for i in digital_indices)
        self.medians: np.ndarray | None = None
        self.scales: np.ndarray | None = None
        self.fitted_sample_count: int = 0

    def fit(self, windows: np.ndarray) -> RobustChannelScaler:
        if windows.ndim != 3 or windows.shape[0] == 0:
            raise ValueError("Cannot fit scaler on empty windows")
        flat = windows.reshape(-1, windows.shape[-1]).astype(np.float64)
        med = np.median(flat, axis=0)
        mad = 1.4826 * np.median(np.abs(flat - med), axis=0)
        q75, q25 = np.percentile(flat, [75, 25], axis=0)
        iqr_scaled = (q75 - q25) / 1.349
        std = np.std(flat, axis=0)
        # Keep binary digital signals bounded (scale >= 0.5) so single-bit toggles never overwhelm analog drift
        scale = np.array(
            [
                max(std[i], 0.5) if i in self.digital_indices else max(mad[i], iqr_scaled[i], std[i], self.scale_floor)
                for i in range(flat.shape[1])
            ],
            dtype=np.float64,
        )
        self.medians = med.astype(np.float32)
        self.scales = scale.astype(np.float32)
        self.fitted_sample_count = int(flat.shape[0])
        return self

    def transform(self, windows: np.ndarray) -> np.ndarray:
        if self.medians is None or self.scales is None:
            raise RuntimeError("RobustChannelScaler must be fit before transform")
        return ((windows - self.medians) / self.scales).astype(np.float32)

    def to_dict(self) -> dict:
        if self.medians is None or self.scales is None:
            raise RuntimeError("Scaler not fit")
        return {
            "scale_floor": self.scale_floor,
            "digital_indices": sorted(self.digital_indices),
            "medians": self.medians.tolist(),
            "scales": self.scales.tolist(),
            "fitted_sample_count": self.fitted_sample_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> RobustChannelScaler:
        obj = cls(
            scale_floor=data["scale_floor"],
            digital_indices=data.get("digital_indices", ()),
        )
        obj.medians = np.asarray(data["medians"], dtype=np.float32)
        obj.scales = np.asarray(data["scales"], dtype=np.float32)
        obj.fitted_sample_count = int(data["fitted_sample_count"])
        return obj


def extract_window_summary_features(windows_norm: np.ndarray) -> np.ndarray:
    """Extract tabular summary stats (mean, std, min, max, delta) per channel for tree models."""
    means = windows_norm.mean(axis=1)
    stds = windows_norm.std(axis=1)
    mins = windows_norm.min(axis=1)
    maxs = windows_norm.max(axis=1)
    deltas = windows_norm[:, -1, :] - windows_norm[:, 0, :]
    return np.concatenate([means, stds, mins, maxs, deltas], axis=1).astype(np.float32)


def label_windows_against_episodes(
    start_times: np.ndarray,
    end_times: np.ndarray,
    episodes: Sequence[FailureEpisode],
    precursor_hours: int,
) -> tuple[list[str], list[str | None]]:
    """Classify each window into normal_ops, near_failure_precursor, or confirmed_failure."""
    n = len(start_times)
    zone_labels = ["normal_ops"] * n
    matched_episodes: list[str | None] = [None] * n

    parsed_eps = []
    for ep in episodes:
        st = np.datetime64(datetime.fromisoformat(ep.start_time), "us")
        en = np.datetime64(datetime.fromisoformat(ep.end_time), "us")
        pre = np.datetime64(datetime.fromisoformat(ep.start_time) - timedelta(hours=precursor_hours), "us")
        parsed_eps.append((ep.episode_id, pre, st, en))

    for i in range(n):
        w_s = start_times[i]
        w_e = end_times[i]
        # Priority: confirmed_failure over near_failure_precursor
        for ep_id, pre, st, en in parsed_eps:
            if w_e >= st and w_s <= en:
                zone_labels[i] = "confirmed_failure"
                matched_episodes[i] = ep_id
                break
        if zone_labels[i] == "normal_ops":
            for ep_id, pre, st, en in parsed_eps:
                if w_e >= pre and w_s < st:
                    zone_labels[i] = "near_failure_precursor"
                    matched_episodes[i] = ep_id
                    break

    return zone_labels, matched_episodes
