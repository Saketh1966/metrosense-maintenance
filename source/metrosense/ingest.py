"""CSV validation, quality telemetry, and monthly Parquet partitioning for MetroPT-3."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from source.metrosense.config import MetroSenseConfig
from source.metrosense.storage import MetroStorage


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def validate_and_partition_csv(
    csv_path: str | Path,
    partitions_dir: str | Path,
    config: MetroSenseConfig,
    storage: MetroStorage | None = None,
    zip_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate MetroPT-3 CSV timestamps, channels, units, gaps, and write monthly Parquet partitions."""
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"Compressor CSV not found: {csv_file}")

    part_root = Path(partitions_dir)
    part_root.mkdir(parents=True, exist_ok=True)

    df = pl.read_csv(csv_file)
    required_sensors = config.sensors.all_names
    missing_cols = [c for c in ["timestamp", *required_sensors] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV missing required columns: {missing_cols}")

    raw_row_count = df.height
    if raw_row_count == 0:
        raise ValueError("CSV contains zero rows")

    # Parse timestamps leniently so bad rows are counted and filtered explicitly
    df = df.with_columns(
        pl.col("timestamp").cast(pl.String).str.to_datetime(strict=False).alias("_ts_parsed")
    )
    unparseable_timestamps = int(df["_ts_parsed"].null_count())
    df = df.filter(pl.col("_ts_parsed").is_not_null())
    if df.height == 0:
        raise ValueError("All rows had unparseable timestamps")

    # Cast sensors to float64 and audit nulls
    sensor_casts = [pl.col(s).cast(pl.Float64, strict=False).alias(s) for s in required_sensors]
    df = df.with_columns(sensor_casts)
    null_counts = {s: int(df[s].null_count()) for s in required_sensors}
    total_sensor_nulls = sum(null_counts.values())

    # Drop rows where all sensors are null or any required sensor is null, keeping explicit audit count
    any_null_expr = pl.any_horizontal([pl.col(s).is_null() for s in required_sensors])
    rows_with_missing_channels = int(df.filter(any_null_expr).height)
    df = df.filter(~any_null_expr)
    if df.height == 0:
        raise ValueError("No complete sensor rows remain after missing-channel audit")

    # Sort chronologically and deduplicate exact duplicate timestamps
    df = df.sort("_ts_parsed")
    pre_dedup = df.height
    df = df.unique(subset=["_ts_parsed"], keep="first", maintain_order=True)
    duplicate_timestamps = pre_dedup - df.height

    # Physical unit bounds audit (logged without silent distortion)
    out_of_range_by_sensor: dict[str, int] = {}
    specs = config.sensors.all_specs
    for s in required_sensors:
        spec = specs[s]
        cnt = int(
            df.filter((pl.col(s) < spec.min_bound) | (pl.col(s) > spec.max_bound)).height
        )
        out_of_range_by_sensor[s] = cnt
    out_of_range_count = sum(out_of_range_by_sensor.values())

    # Sampling jitter and gap statistics
    dt_sec = df["_ts_parsed"].diff().drop_nulls().dt.total_seconds().to_numpy()
    if len(dt_sec) > 0:
        jitter_stats = {
            "dt_min_s": float(np.min(dt_sec)),
            "dt_p50_s": float(np.percentile(dt_sec, 50)),
            "dt_p95_s": float(np.percentile(dt_sec, 95)),
            "dt_p99_s": float(np.percentile(dt_sec, 99)),
            "dt_max_s": float(np.max(dt_sec)),
            "nominal_hz": round(1.0 / max(float(np.percentile(dt_sec, 50)), 1e-6), 4),
            "gap_count_gt_60s": int(np.sum(dt_sec > 60.0)),
            "gap_count_gt_max": int(np.sum(dt_sec > config.windowing.max_gap_seconds)),
            "gap_count_gt_600s": int(np.sum(dt_sec > 600.0)),
        }
    else:
        jitter_stats = {
            "dt_min_s": 0.0,
            "dt_p50_s": 0.0,
            "dt_p95_s": 0.0,
            "dt_p99_s": 0.0,
            "dt_max_s": 0.0,
            "nominal_hz": 0.0,
            "gap_count_gt_60s": 0,
            "gap_count_gt_max": 0,
            "gap_count_gt_600s": 0,
        }

    # Add month partition key & normalized timestamp column
    df = df.with_columns(
        [
            pl.col("_ts_parsed").alias("ts"),
            pl.col("_ts_parsed").dt.strftime("%Y-%m").alias("month"),
        ]
    ).select(["ts", "month", *required_sensors])

    partitions_meta: list[dict[str, Any]] = []
    for month_val, part_df in df.group_by("month", maintain_order=True):
        month_str = str(month_val[0] if isinstance(month_val, tuple) else month_val)
        month_dir = part_root / f"month={month_str}"
        month_dir.mkdir(parents=True, exist_ok=True)
        out_pq = month_dir / "data.parquet"
        part_df_sorted = part_df.sort("ts")
        part_df_sorted.write_parquet(out_pq)
        p_dt = part_df_sorted["ts"].diff().drop_nulls().dt.total_seconds().to_numpy()
        p_gaps = int(np.sum(p_dt > config.windowing.max_gap_seconds)) if len(p_dt) else 0
        partitions_meta.append(
            {
                "partition_id": f"month-{month_str}",
                "month": month_str,
                "file_path": str(out_pq),
                "row_count": part_df_sorted.height,
                "min_ts": part_df_sorted["ts"].min().isoformat(),
                "max_ts": part_df_sorted["ts"].max().isoformat(),
                "gap_count": p_gaps,
            }
        )
    partitions_meta.sort(key=lambda x: x["month"])

    csv_sha = compute_sha256(csv_file)
    zip_sha = compute_sha256(Path(zip_path)) if zip_path and Path(zip_path).exists() else None
    report: dict[str, Any] = {
        "source_file": str(csv_file.name),
        "csv_size_bytes": csv_file.stat().st_size,
        "csv_sha256": csv_sha,
        "zip_sha256": zip_sha,
        "ingested_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "raw_row_count": raw_row_count,
        "clean_row_count": df.height,
        "unparseable_timestamps": unparseable_timestamps,
        "duplicate_timestamps": duplicate_timestamps,
        "rows_with_missing_channels": rows_with_missing_channels,
        "total_sensor_nulls": total_sensor_nulls,
        "null_counts_by_sensor": null_counts,
        "out_of_range_count": out_of_range_count,
        "out_of_range_by_sensor": out_of_range_by_sensor,
        "gap_count_gt_60s": jitter_stats["gap_count_gt_60s"],
        "gap_count_gt_max": jitter_stats["gap_count_gt_max"],
        "jitter_stats": jitter_stats,
        "min_ts": df["ts"].min().isoformat(),
        "max_ts": df["ts"].max().isoformat(),
        "sensor_count": len(required_sensors),
        "partitions": partitions_meta,
    }

    if storage is not None:
        storage.record_ingestion(report, partitions_meta)

    manifest_path = part_root / "manifest.json"
    manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def write_data_card(report: dict[str, Any], config: MetroSenseConfig, out_path: str | Path) -> Path:
    """Write human-readable reports/data_card.md from measured ingestion audit."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    jit = report["jitter_stats"]
    part_lines = "\n".join(
        f"| `{p['month']}` | {p['row_count']:,} | `{p['min_ts']}` | `{p['max_ts']}` | {p['gap_count']} |"
        for p in report["partitions"]
    )
    ep_lines = "\n".join(
        f"| `{e.episode_id}` | `{e.start_time}` | `{e.end_time}` | {e.failure_type} | {e.severity} | {e.maintenance_note} |"
        for e in config.failure_episodes
    )
    sensor_lines = "\n".join(
        f"| `{s.name}` | {s.unit} | [{s.min_bound}, {s.max_bound}] | {report['null_counts_by_sensor'].get(s.name, 0)} | {report['out_of_range_by_sensor'].get(s.name, 0)} | {s.description} |"
        for s in (config.sensors.analog + config.sensors.digital)
    )
    md = f"""# MetroSense Data Card — UCI MetroPT-3

## Source & License
- **Dataset**: {config.dataset.name}
- **Repository URL**: {config.dataset.url}
- **Direct Download**: {config.dataset.download_url}
- **DOI**: `{config.dataset.doi}`
- **License**: `{config.dataset.license}` (Creative Commons Attribution 4.0 International)
- **Ingestion Timestamp (UTC)**: `{report['ingested_at_utc']}`
- **Source File**: `{report['source_file']}` ({report['csv_size_bytes']:,} bytes)
- **CSV SHA-256**: `{report['csv_sha256']}`
- **Archive ZIP SHA-256**: `{report.get('zip_sha256') or 'N/A'}`

## Measured Dimensions & Integrity Audit
- **Raw Rows**: {report['raw_row_count']:,}
- **Clean Validated Rows**: {report['clean_row_count']:,}
- **Sensor Channels**: {report['sensor_count']} (7 analog + 8 digital)
- **Time Coverage**: `{report['min_ts']}` to `{report['max_ts']}`
- **Unparseable Timestamps**: {report['unparseable_timestamps']}
- **Duplicate Timestamps Removed**: {report['duplicate_timestamps']}
- **Rows Dropped for Missing Channels**: {report['rows_with_missing_channels']}
- **Out-of-Physical-Bounds Readings**: {report['out_of_range_count']}
- **Observed Sampling Interval**: p50 = `{jit['dt_p50_s']}s` ({jit['nominal_hz']} Hz), p95 = `{jit['dt_p95_s']}s`, p99 = `{jit['dt_p99_s']}s`, min = `{jit['dt_min_s']}s`, max = `{jit['dt_max_s']}s`
- **Sampling Gaps**: `>60s` = {jit['gap_count_gt_60s']}, `>{config.windowing.max_gap_seconds}s` = {jit['gap_count_gt_max']}, `>600s` = {jit['gap_count_gt_600s']}

> [!NOTE]
> The UCI dataset page abstract mentions 1 Hz onboarding logging while the attribute summary and published CSV index increments (`0, 10, 20, ...`) reflect 10:1 downsampling to **0.1 Hz (median 10.0s interval)**. All MetroSense windowing uses the measured 10.0s cadence.

## Monthly Parquet Partitions
| Month | Rows | Min Timestamp | Max Timestamp | Gaps (>{config.windowing.max_gap_seconds}s) |
| --- | ---: | --- | --- | ---: |
{part_lines}

## Chronological Split Manifest (Zero Leakage)
- **Train (Normal Month 1)**: `{config.splits.train_start}` to `{config.splits.train_end}` (scalers & all detectors fit strictly here)
- **Normal Calibration Segment**: `{config.splits.calibration_start}` to `{config.splits.calibration_end}` (threshold frozen before seeing April–August test data)
- **Untouched Chronological Test**: `{config.splits.test_start}` to `{config.splits.test_end}` (all 4 documented failure episodes)

## Documented Failure Episodes (Unlabeled Point Data)
| Episode | Start Time | End Time | Type | Severity | Reference Note |
| --- | --- | --- | --- | --- | --- |
{ep_lines}

## Sensor Schema & Quality Bounds
| Channel | Unit | Valid Bounds | Nulls | Out of Bounds | Description |
| --- | --- | --- | ---: | ---: | --- |
{sensor_lines}

## Scope & Limitations
- **Single-Asset Limitation**: All 1,516,948 rows originate from one metro train Air Production Unit (APU) compressor observed Feb–Aug 2020. Models learned on this unit do not automatically generalize across fleet units or rail networks without recalibration.
- **Unlabeled Point Data**: Ground truth consists of 4 company-reported maintenance failure windows (`Air leak`, `High stress`), not point-by-point verified sensor fault labels.
- **Non-Operational Disclaimer**: Advisory diagnostic and replay simulator only; no train control or automated maintenance dispatch.
"""
    out.write_text(md, encoding="utf-8")
    return out
