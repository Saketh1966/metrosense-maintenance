"""Run untouched chronological evaluation across all three detectors on identical windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.metrosense.config import load_config
from source.metrosense.evaluate import run_benchmark_evaluation
from source.metrosense.features import build_sliding_windows, load_partition_range
from source.metrosense.models import MetroModelBundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MetroSense detectors on untouched chronological test set")
    parser.add_argument("--partitions-dir", default=str(ROOT / "data" / "partitions"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "artifacts" / "checkpoints"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()

    cfg = load_config()
    sensors = cfg.sensors.all_names
    bundle = MetroModelBundle.load(args.checkpoint_dir)

    test_df = load_partition_range(args.partitions_dir, cfg.splits.test_start, cfg.splits.test_end, sensors)
    test_batch = build_sliding_windows(
        test_df, sensors, cfg.windowing.window_size, cfg.windowing.stride, cfg.windowing.max_gap_seconds
    )

    summary = run_benchmark_evaluation(bundle, test_batch, cfg, args.reports_dir)
    print(json.dumps(summary["models"], indent=2))


if __name__ == "__main__":
    main()
