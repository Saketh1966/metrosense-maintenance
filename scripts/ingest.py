"""Ingest UCI MetroPT-3 compressor CSV, validate schema/gaps, partition to Parquet, and emit data_card.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.metrosense.config import load_config
from source.metrosense.ingest import validate_and_partition_csv, write_data_card
from source.metrosense.storage import MetroStorage


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and partition MetroPT-3 sensor CSV")
    parser.add_argument("--csv", default=str(ROOT / "data" / "raw" / "MetroPT3(AirCompressor).csv"))
    parser.add_argument("--zip", default=str(ROOT / "data" / "raw" / "metropt3.zip"))
    parser.add_argument("--partitions-dir", default=str(ROOT / "data" / "partitions"))
    parser.add_argument("--db", default=str(ROOT / "data" / "metrosense.db"))
    parser.add_argument("--data-card", default=str(ROOT / "reports" / "data_card.md"))
    args = parser.parse_args()

    cfg = load_config()
    storage = MetroStorage(args.db)
    report = validate_and_partition_csv(
        csv_path=args.csv,
        partitions_dir=args.partitions_dir,
        config=cfg,
        storage=storage,
        zip_path=args.zip,
    )
    card_path = write_data_card(report, cfg, args.data_card)
    print(f"Ingestion complete: {report['clean_row_count']:,} clean rows -> {len(report['partitions'])} partitions")
    print(f"Data card written to: {card_path}")
    print(json.dumps({k: report[k] for k in ["raw_row_count", "clean_row_count", "duplicate_timestamps", "unparseable_timestamps", "out_of_range_count", "gap_count_gt_60s", "gap_count_gt_max"]}, indent=2))


if __name__ == "__main__":
    main()
