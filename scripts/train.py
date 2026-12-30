"""Train all three detectors strictly on Month 1 and calibrate thresholds on Month 2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.metrosense.config import load_config
from source.metrosense.features import build_sliding_windows, load_partition_range
from source.metrosense.models import train_and_calibrate_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and calibrate MetroSense anomaly detectors")
    parser.add_argument("--partitions-dir", default=str(ROOT / "data" / "partitions"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "artifacts" / "checkpoints"))
    args = parser.parse_args()

    cfg = load_config()
    sensors = cfg.sensors.all_names

    train_df = load_partition_range(args.partitions_dir, cfg.splits.train_start, cfg.splits.train_end, sensors)
    calib_df = load_partition_range(args.partitions_dir, cfg.splits.calibration_start, cfg.splits.calibration_end, sensors)

    train_batch = build_sliding_windows(
        train_df, sensors, cfg.windowing.window_size, cfg.windowing.stride, cfg.windowing.max_gap_seconds
    )
    calib_batch = build_sliding_windows(
        calib_df, sensors, cfg.windowing.window_size, cfg.windowing.stride, cfg.windowing.max_gap_seconds
    )

    print(f"Train windows: {train_batch.windows.shape}, Calib windows: {calib_batch.windows.shape}")
    bundle = train_and_calibrate_models(train_batch.windows, calib_batch.windows, cfg)
    out = bundle.save(args.checkpoint_dir)
    print(f"Saved calibrated bundle to: {out}")
    print(json.dumps(bundle.metadata, indent=2))


if __name__ == "__main__":
    main()
