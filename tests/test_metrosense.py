"""Unit, data-quality, leakage, idempotency, restart, and FastAPI integration tests for MetroSense."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from source.metrosense.api import create_app
from source.metrosense.config import load_config
from source.metrosense.evaluate import HysteresisTracker
from source.metrosense.features import RobustChannelScaler, build_sliding_windows
from source.metrosense.ingest import validate_and_partition_csv
from source.metrosense.models import train_and_calibrate_models
from source.metrosense.storage import MetroStorage


def _make_synthetic_csv(path: Path, n_rows: int = 360, inject_anomalies: bool = False) -> Path:
    load_config()
    rng = np.random.default_rng(42)
    base_ts = datetime(2020, 2, 1, 0, 0, 0)
    rows = []
    for i in range(n_rows):
        ts = base_ts + timedelta(seconds=10 * i)
        row = {
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "TP2": float(rng.normal(0.0, 0.02)),
            "TP3": float(rng.normal(9.0, 0.3)),
            "H1": float(rng.normal(8.8, 0.3)),
            "DV_pressure": float(rng.normal(-0.02, 0.01)),
            "Reservoirs": float(rng.normal(9.0, 0.3)),
            "Oil_temperature": float(rng.normal(62.0, 1.5)),
            "Motor_current": float(rng.normal(0.05, 0.02)),
            "COMP": 1.0,
            "DV_eletric": 0.0,
            "Towers": float(i % 2),
            "MPG": 1.0,
            "LPS": 0.0,
            "Pressure_switch": 1.0,
            "Oil_level": 1.0,
            "Caudal_impulses": 1.0,
        }
        if inject_anomalies and i >= n_rows - 120:
            row["TP2"] = 8.7
            row["DV_pressure"] = 2.4
            row["Oil_temperature"] = 81.0
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_ingest_rejects_missing_channels(tmp_path: Path) -> None:
    cfg = load_config()
    bad_csv = tmp_path / "missing_col.csv"
    pd.DataFrame({"timestamp": ["2020-02-01 00:00:00"], "TP2": [0.1]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        validate_and_partition_csv(bad_csv, tmp_path / "parts", cfg)


def test_ingest_handles_duplicate_timestamps_gaps_and_bad_rows(tmp_path: Path) -> None:
    cfg = load_config()
    csv_path = _make_synthetic_csv(tmp_path / "dirty.csv", n_rows=20)
    df = pd.read_csv(csv_path)
    # Inject duplicate timestamp, unparseable timestamp, missing channel, and out-of-range value
    dup = df.iloc[[2]].copy()
    bad_ts = df.iloc[[3]].copy()
    bad_ts["timestamp"] = "not-a-timestamp"
    nan_ch = df.iloc[[4]].copy()
    nan_ch["TP2"] = None
    # Create a 5-minute timestamp gap at row 10
    df.loc[10:, "timestamp"] = [
        (datetime(2020, 2, 1, 0, 10, 0) + timedelta(seconds=10 * k)).strftime("%Y-%m-%d %H:%M:%S")
        for k in range(len(df) - 10)
    ]
    df.loc[0, "Oil_temperature"] = 999.0  # physical bound violation
    dirty = pd.concat([df, dup, bad_ts, nan_ch], ignore_index=True)
    dirty.to_csv(csv_path, index=False)

    storage = MetroStorage(tmp_path / "test.db")
    rep = validate_and_partition_csv(csv_path, tmp_path / "parts", cfg, storage=storage)
    assert rep["unparseable_timestamps"] == 1
    assert rep["rows_with_missing_channels"] == 1
    assert rep["duplicate_timestamps"] >= 1
    assert rep["out_of_range_count"] == 1
    assert rep["gap_count_gt_max"] >= 1
    assert rep["clean_row_count"] == 20


def test_sliding_windows_flag_gaps_and_scaler_uses_only_train() -> None:
    cfg = load_config()
    sensors = cfg.sensors.all_names
    n = 150
    base = datetime(2020, 2, 1, 0, 0, 0)
    times = [base + timedelta(seconds=10 * i if i < 90 else 10 * i + 500) for i in range(n)]
    data = {s: np.zeros(n, dtype=np.float32) for s in sensors}
    data["TP2"] = np.linspace(0.0, 1.0, n, dtype=np.float32)
    import polars as pl

    df = pl.DataFrame({"ts": times, **data})
    batch = build_sliding_windows(df, sensors, window_size=30, stride=10, max_gap_seconds=120.0)
    assert batch.has_gap.any()
    assert not batch.has_gap[0]

    # Train scaler strictly on first 3 windows where TP2 is small; test shift must NOT change scaler medians
    train_w = batch.windows[:3]
    test_w = batch.windows[-3:] + 500.0
    scaler_a = RobustChannelScaler().fit(train_w)
    scaler_b = RobustChannelScaler().fit(train_w)
    np.testing.assert_allclose(scaler_a.medians, scaler_b.medians)
    scaled_test = scaler_a.transform(test_w)
    assert float(scaled_test[:, :, 0].mean()) > 100.0


def test_hysteresis_deduplication_and_work_order_idempotency(tmp_path: Path) -> None:
    storage = MetroStorage(tmp_path / "idem.db")
    tracker = HysteresisTracker(trigger_k=3, clear_m=2, cooldown_minutes=60)
    t0 = datetime(2020, 4, 18, 1, 0, 0)
    events = []
    # 6 consecutive anomalous steps -> trigger on 3rd, dedup on 4th-6th
    for k in range(6):
        ev, _ = tracker.step(t0 + timedelta(minutes=2 * k), score=10.0, threshold=1.0, zone_label="confirmed_failure", episode_id="F1")
        events.append(ev)
    assert events == ["pre_trigger", "pre_trigger", "opened", "dedup_active", "dedup_active", "dedup_active"]
    assert len(tracker.history) == 1

    # Brief dip clears after 2 steps, then re-opening within 60-min cooldown coalesces instead of opening duplicate
    tracker.step(t0 + timedelta(minutes=14), score=0.2, threshold=1.0, zone_label="normal_ops", episode_id=None)
    ev_close, _ = tracker.step(t0 + timedelta(minutes=16), score=0.2, threshold=1.0, zone_label="normal_ops", episode_id=None)
    assert ev_close == "closed"
    for k in range(3):
        ev_re, _ = tracker.step(t0 + timedelta(minutes=20 + 2 * k), score=9.0, threshold=1.0, zone_label="confirmed_failure", episode_id="F1")
    assert ev_re == "reopened_cooldown"
    assert len(tracker.history) == 1

    # Idempotent work order creation
    wo1, created1 = storage.create_work_order_idempotent(
        asset_id="A1", idempotency_key="wo-key-1", alert_id=None,
        title="Check valve", priority="high", subsystem="APU",
        recommended_action="Inspect intake valve", created_by="test",
    )
    wo2, created2 = storage.create_work_order_idempotent(
        asset_id="A1", idempotency_key="wo-key-1", alert_id=None,
        title="Check valve", priority="high", subsystem="APU",
        recommended_action="Inspect intake valve", created_by="test",
    )
    assert created1 is True
    assert created2 is False
    assert wo1.work_order_id == wo2.work_order_id
    assert len(storage.list_work_orders("A1")) == 1


def test_end_to_end_replay_restart_and_api(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.windowing.window_size = 20
    cfg.windowing.stride = 5
    cfg.models["autoencoder"]["epochs"] = 2

    # Create synthetic train (Feb), calib (Mar), and test (Apr with F1 spike on 2020-04-18)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    sensors = cfg.sensors.all_names

    def _df_for(start: datetime, rows: int, spike: bool = False) -> pd.DataFrame:
        rng = np.random.default_rng(int(start.timestamp()))
        recs = []
        for i in range(rows):
            r = {"timestamp": (start + timedelta(seconds=10 * i)).strftime("%Y-%m-%d %H:%M:%S")}
            for s in sensors:
                r[s] = float(rng.normal(0.0, 0.05))
            if spike and 40 <= i < 120:
                r["TP2"] = 9.0
                r["DV_pressure"] = 3.0
                r["Oil_temperature"] = 25.0
            recs.append(r)
        return pd.DataFrame(recs)

    full_df = pd.concat(
        [
            _df_for(datetime(2020, 2, 1, 0, 0), 120),
            _df_for(datetime(2020, 3, 1, 0, 0), 120),
            _df_for(datetime(2020, 4, 18, 0, 0), 140, spike=True),
        ],
        ignore_index=True,
    )
    csv_path = raw_dir / "metro_test.csv"
    full_df.to_csv(csv_path, index=False)

    db_path = tmp_path / "app.db"
    parts_dir = tmp_path / "partitions"
    ckpt_dir = tmp_path / "ckpt"
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    storage = MetroStorage(db_path)
    validate_and_partition_csv(csv_path, parts_dir, cfg, storage=storage)

    from source.metrosense.features import load_partition_range

    tr_b = build_sliding_windows(load_partition_range(parts_dir, cfg.splits.train_start, cfg.splits.train_end, sensors), sensors, 20, 5, 120.0)
    ca_b = build_sliding_windows(load_partition_range(parts_dir, cfg.splits.calibration_start, cfg.splits.calibration_end, sensors), sensors, 20, 5, 120.0)
    bundle = train_and_calibrate_models(tr_b.windows, ca_b.windows, cfg)
    bundle.save(ckpt_dir)

    app = create_app(db_path=db_path, partitions_dir=parts_dir, checkpoint_dir=ckpt_dir, reports_dir=reports_dir, config=cfg)
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    r1 = client.post("/api/replay/run", json={"steps": 12, "model_name": "zscore", "auto_draft_work_order": True})
    assert r1.status_code == 200
    assert r1.json()["state"]["cursor_window_index"] == 12

    # Simulate process restart with new FastAPI instance pointing at same SQLite DB
    app_restarted = create_app(db_path=db_path, partitions_dir=parts_dir, checkpoint_dir=ckpt_dir, reports_dir=reports_dir, config=cfg)
    client2 = TestClient(app_restarted)
    ov = client2.get("/api/overview").json()
    assert ov["replay_state"]["cursor_window_index"] == 12

    r2 = client2.post("/api/replay/run", json={"steps": 15, "model_name": "zscore", "auto_draft_work_order": True})
    assert r2.status_code == 200
    assert r2.json()["state"]["cursor_window_index"] > 12

    alerts = client2.get("/api/alerts").json()
    assert len(alerts) >= 1
    aid = alerts[0]["alert_id"]
    rev = client2.post(f"/api/alerts/{aid}/review", json={"status": "confirmed_fault", "reviewer": "qa", "note": "Verified F1"})
    assert rev.status_code == 200
    assert rev.json()["status"] == "confirmed_fault"

    wos = client2.get("/api/work-orders").json()
    assert len(wos) >= 1
    # Replay same idempotency key does NOT duplicate
    wo_dup = client2.post("/api/work-orders", json={
        "alert_id": aid,
        "idempotency_key": wos[0]["idempotency_key"],
        "title": "Duplicate test",
        "priority": "high",
        "subsystem": "APU",
        "recommended_action": "Test",
    }).json()
    assert wo_dup["created"] is False
    assert len(client2.get("/api/work-orders").json()) == len(wos)
