"""SQLite state persistence with idempotency and restart recovery for MetroSense."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from source.metrosense.schemas import AlertRecord, ReplayStateResponse, WorkOrderRecord


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class MetroStorage:
    """Thread-safe SQLite repository for partitions, replay state, alerts, reviews, and work orders."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ingestion_runs (
                    run_id TEXT PRIMARY KEY,
                    source_file TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    duplicate_timestamps INTEGER NOT NULL,
                    unparseable_timestamps INTEGER NOT NULL,
                    gap_count_gt_60s INTEGER NOT NULL,
                    gap_count_gt_max INTEGER NOT NULL,
                    out_of_range_count INTEGER NOT NULL,
                    min_ts TEXT NOT NULL,
                    max_ts TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS partitions (
                    partition_id TEXT PRIMARY KEY,
                    month TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    min_ts TEXT NOT NULL,
                    max_ts TEXT NOT NULL,
                    gap_count INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS replay_state (
                    asset_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    cursor_partition TEXT,
                    cursor_window_index INTEGER NOT NULL DEFAULT 0,
                    last_timestamp TEXT,
                    consecutive_high INTEGER NOT NULL DEFAULT 0,
                    consecutive_low INTEGER NOT NULL DEFAULT 0,
                    active_alert_id TEXT,
                    total_windows_replayed INTEGER NOT NULL DEFAULT 0,
                    total_alerts_opened INTEGER NOT NULL DEFAULT 0,
                    total_alerts_deduplicated INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    dedup_key TEXT NOT NULL UNIQUE,
                    asset_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    closed_at TEXT,
                    peak_score REAL NOT NULL,
                    threshold REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    zone_label TEXT NOT NULL,
                    matched_episode_id TEXT,
                    top_sensors_json TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    reviewer_note TEXT,
                    reviewed_by TEXT,
                    reviewed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS alert_reviews (
                    review_id TEXT PRIMARY KEY,
                    alert_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reviewer TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(alert_id) REFERENCES alerts(alert_id)
                );

                CREATE TABLE IF NOT EXISTS work_orders (
                    work_order_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    alert_id TEXT,
                    asset_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    subsystem TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS maintenance_history (
                    event_id TEXT PRIMARY KEY,
                    asset_id TEXT NOT NULL,
                    work_order_id TEXT,
                    event_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS window_scores (
                    asset_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    window_index INTEGER NOT NULL,
                    start_time TEXT NOT NULL,
                    end_time TEXT NOT NULL,
                    score REAL NOT NULL,
                    threshold REAL NOT NULL,
                    is_above_threshold INTEGER NOT NULL,
                    has_gap INTEGER NOT NULL,
                    zone_label TEXT NOT NULL,
                    matched_episode_id TEXT,
                    top_contributors_json TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    sensor_means_json TEXT NOT NULL,
                    PRIMARY KEY (asset_id, model_name, window_index)
                );
                """
            )

    def record_ingestion(self, report: dict[str, Any], partitions: list[dict[str, Any]]) -> str:
        run_id = f"ing-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_runs (
                    run_id, source_file, sha256, row_count, duplicate_timestamps,
                    unparseable_timestamps, gap_count_gt_60s, gap_count_gt_max,
                    out_of_range_count, min_ts, max_ts, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    report["source_file"],
                    report["csv_sha256"],
                    report["clean_row_count"],
                    report["duplicate_timestamps"],
                    report["unparseable_timestamps"],
                    report["gap_count_gt_60s"],
                    report["gap_count_gt_max"],
                    report["out_of_range_count"],
                    report["min_ts"],
                    report["max_ts"],
                    json.dumps(report),
                    now,
                ),
            )
            conn.execute("DELETE FROM partitions")
            for part in partitions:
                conn.execute(
                    """
                    INSERT INTO partitions (partition_id, month, file_path, row_count, min_ts, max_ts, gap_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        part["partition_id"],
                        part["month"],
                        part["file_path"],
                        part["row_count"],
                        part["min_ts"],
                        part["max_ts"],
                        part["gap_count"],
                    ),
                )
        return run_id

    def get_latest_ingestion(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM ingestion_runs ORDER BY created_at DESC LIMIT 1").fetchone()
            if not row:
                return None
            return json.loads(row["metrics_json"])

    def list_partitions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM partitions ORDER BY month ASC").fetchall()
            return [dict(r) for r in rows]

    def get_or_init_replay_state(self, asset_id: str, default_model: str = "autoencoder") -> ReplayStateResponse:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM replay_state WHERE asset_id = ?", (asset_id,)).fetchone()
            if row:
                return ReplayStateResponse(**dict(row))
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO replay_state (
                    asset_id, model_name, cursor_partition, cursor_window_index, last_timestamp,
                    consecutive_high, consecutive_low, active_alert_id,
                    total_windows_replayed, total_alerts_opened, total_alerts_deduplicated, updated_at
                ) VALUES (?, ?, NULL, 0, NULL, 0, 0, NULL, 0, 0, 0, ?)
                """,
                (asset_id, default_model, now),
            )
            row = conn.execute("SELECT * FROM replay_state WHERE asset_id = ?", (asset_id,)).fetchone()
            return ReplayStateResponse(**dict(row))

    def save_replay_state(self, state: ReplayStateResponse) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE replay_state SET
                    model_name = ?,
                    cursor_partition = ?,
                    cursor_window_index = ?,
                    last_timestamp = ?,
                    consecutive_high = ?,
                    consecutive_low = ?,
                    active_alert_id = ?,
                    total_windows_replayed = ?,
                    total_alerts_opened = ?,
                    total_alerts_deduplicated = ?,
                    updated_at = ?
                WHERE asset_id = ?
                """,
                (
                    state.model_name,
                    state.cursor_partition,
                    state.cursor_window_index,
                    state.last_timestamp,
                    state.consecutive_high,
                    state.consecutive_low,
                    state.active_alert_id,
                    state.total_windows_replayed,
                    state.total_alerts_opened,
                    state.total_alerts_deduplicated,
                    utc_now_iso(),
                    state.asset_id,
                ),
            )

    def reset_replay(self, asset_id: str, model_name: str = "autoencoder") -> ReplayStateResponse:
        with self._connect() as conn:
            conn.execute("DELETE FROM window_scores WHERE asset_id = ?", (asset_id,))
            conn.execute("DELETE FROM alert_reviews")
            conn.execute("DELETE FROM alerts WHERE asset_id = ?", (asset_id,))
            conn.execute("DELETE FROM work_orders WHERE asset_id = ?", (asset_id,))
            conn.execute("DELETE FROM maintenance_history WHERE asset_id = ?", (asset_id,))
            conn.execute("DELETE FROM replay_state WHERE asset_id = ?", (asset_id,))
        return self.get_or_init_replay_state(asset_id, model_name)

    def record_window_score(
        self,
        asset_id: str,
        model_name: str,
        window_index: int,
        start_time: str,
        end_time: str,
        score: float,
        threshold: float,
        is_above_threshold: bool,
        has_gap: bool,
        zone_label: str,
        matched_episode_id: str | None,
        top_contributors: list[dict[str, Any]],
        explanation: str,
        sensor_means: dict[str, float],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO window_scores (
                    asset_id, model_name, window_index, start_time, end_time,
                    score, threshold, is_above_threshold, has_gap, zone_label,
                    matched_episode_id, top_contributors_json, explanation, sensor_means_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id,
                    model_name,
                    window_index,
                    start_time,
                    end_time,
                    float(score),
                    float(threshold),
                    int(is_above_threshold),
                    int(has_gap),
                    zone_label,
                    matched_episode_id,
                    json.dumps(top_contributors),
                    explanation,
                    json.dumps(sensor_means),
                ),
            )

    def list_window_scores(self, asset_id: str, limit: int = 300) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM window_scores
                WHERE asset_id = ?
                ORDER BY window_index DESC
                LIMIT ?
                """,
                (asset_id, limit),
            ).fetchall()
        out = []
        for r in reversed(rows):
            d = dict(r)
            d["top_contributors"] = json.loads(d.pop("top_contributors_json"))
            d["sensor_means"] = json.loads(d.pop("sensor_means_json"))
            d["is_above_threshold"] = bool(d["is_above_threshold"])
            d["has_gap"] = bool(d["has_gap"])
            out.append(d)
        return out

    def upsert_alert(
        self,
        dedup_key: str,
        asset_id: str,
        model_name: str,
        timestamp: str,
        score: float,
        threshold: float,
        zone_label: str,
        matched_episode_id: str | None,
        top_sensors: list[str],
        explanation: str,
    ) -> tuple[AlertRecord, bool]:
        """Insert or deduplicate an alert by dedup_key. Returns (AlertRecord, created_new)."""
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM alerts WHERE dedup_key = ?", (dedup_key,)).fetchone()
            if existing:
                new_peak = max(float(existing["peak_score"]), float(score))
                new_hits = int(existing["hit_count"]) + 1
                zone_rank = {"normal_ops": 0, "near_failure_precursor": 1, "confirmed_failure": 2}
                best_zone = zone_label if zone_rank.get(zone_label, 0) >= zone_rank.get(existing["zone_label"], 0) else existing["zone_label"]
                best_ep = matched_episode_id or existing["matched_episode_id"]
                conn.execute(
                    """
                    UPDATE alerts SET
                        last_seen_at = ?,
                        peak_score = ?,
                        hit_count = ?,
                        zone_label = ?,
                        matched_episode_id = ?,
                        top_sensors_json = ?,
                        explanation = ?
                    WHERE alert_id = ?
                    """,
                    (
                        timestamp,
                        new_peak,
                        new_hits,
                        best_zone,
                        best_ep,
                        json.dumps(top_sensors),
                        explanation,
                        existing["alert_id"],
                    ),
                )
                row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (existing["alert_id"],)).fetchone()
                return self._row_to_alert(row), False

            alert_id = f"alt-{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, dedup_key, asset_id, model_name, opened_at, last_seen_at,
                    closed_at, peak_score, threshold, hit_count, zone_label,
                    matched_episode_id, top_sensors_json, explanation, status
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, 1, ?, ?, ?, ?, 'open')
                """,
                (
                    alert_id,
                    dedup_key,
                    asset_id,
                    model_name,
                    timestamp,
                    timestamp,
                    float(score),
                    float(threshold),
                    zone_label,
                    matched_episode_id,
                    json.dumps(top_sensors),
                    explanation,
                ),
            )
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            return self._row_to_alert(row), True

    def close_alert(self, alert_id: str, closed_at: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE alerts SET closed_at = ?, status = CASE WHEN status = 'open' THEN 'resolved' ELSE status END WHERE alert_id = ?",
                (closed_at, alert_id),
            )

    def get_alert(self, alert_id: str) -> AlertRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            return self._row_to_alert(row) if row else None

    def list_alerts(self, asset_id: str | None = None, limit: int = 200) -> list[AlertRecord]:
        with self._connect() as conn:
            if asset_id:
                rows = conn.execute(
                    "SELECT * FROM alerts WHERE asset_id = ? ORDER BY opened_at DESC LIMIT ?",
                    (asset_id, limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM alerts ORDER BY opened_at DESC LIMIT ?", (limit,)).fetchall()
        return [self._row_to_alert(r) for r in rows]

    def review_alert(self, alert_id: str, status: str, reviewer: str, note: str) -> AlertRecord | None:
        now = utc_now_iso()
        review_id = f"rev-{uuid.uuid4().hex[:10]}"
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            if not existing:
                return None
            conn.execute(
                """
                UPDATE alerts SET status = ?, reviewer_note = ?, reviewed_by = ?, reviewed_at = ?
                WHERE alert_id = ?
                """,
                (status, note, reviewer, now, alert_id),
            )
            conn.execute(
                """
                INSERT INTO alert_reviews (review_id, alert_id, status, reviewer, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (review_id, alert_id, status, reviewer, note, now),
            )
            conn.execute(
                """
                INSERT INTO maintenance_history (event_id, asset_id, work_order_id, event_type, summary, actor, created_at)
                VALUES (?, ?, NULL, 'alert_review', ?, ?, ?)
                """,
                (f"evt-{uuid.uuid4().hex[:10]}", existing["asset_id"], f"Alert {alert_id} marked {status}: {note}", reviewer, now),
            )
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            return self._row_to_alert(row)

    def create_work_order_idempotent(
        self,
        asset_id: str,
        idempotency_key: str,
        alert_id: str | None,
        title: str,
        priority: str,
        subsystem: str,
        recommended_action: str,
        created_by: str,
    ) -> tuple[WorkOrderRecord, bool]:
        """Idempotently create a work-order draft keyed by idempotency_key."""
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM work_orders WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing:
                return WorkOrderRecord(**dict(existing)), False
            now = utc_now_iso()
            wo_id = f"wo-{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO work_orders (
                    work_order_id, idempotency_key, alert_id, asset_id, title, priority,
                    subsystem, recommended_action, status, created_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?, ?, ?)
                """,
                (
                    wo_id,
                    idempotency_key,
                    alert_id,
                    asset_id,
                    title,
                    priority,
                    subsystem,
                    recommended_action,
                    created_by,
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO maintenance_history (event_id, asset_id, work_order_id, event_type, summary, actor, created_at)
                VALUES (?, ?, ?, 'work_order_drafted', ?, ?, ?)
                """,
                (f"evt-{uuid.uuid4().hex[:10]}", asset_id, wo_id, f"Drafted {priority} work order: {title}", created_by, now),
            )
            row = conn.execute("SELECT * FROM work_orders WHERE work_order_id = ?", (wo_id,)).fetchone()
            return WorkOrderRecord(**dict(row)), True

    def update_work_order_status(self, work_order_id: str, status: str, note: str, actor: str = "operator") -> WorkOrderRecord | None:
        now = utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM work_orders WHERE work_order_id = ?", (work_order_id,)).fetchone()
            if not existing:
                return None
            conn.execute(
                "UPDATE work_orders SET status = ?, updated_at = ? WHERE work_order_id = ?",
                (status, now, work_order_id),
            )
            conn.execute(
                """
                INSERT INTO maintenance_history (event_id, asset_id, work_order_id, event_type, summary, actor, created_at)
                VALUES (?, ?, ?, 'work_order_updated', ?, ?, ?)
                """,
                (f"evt-{uuid.uuid4().hex[:10]}", existing["asset_id"], work_order_id, f"Status -> {status}. {note}".strip(), actor, now),
            )
            row = conn.execute("SELECT * FROM work_orders WHERE work_order_id = ?", (work_order_id,)).fetchone()
            return WorkOrderRecord(**dict(row))

    def list_work_orders(self, asset_id: str | None = None, limit: int = 200) -> list[WorkOrderRecord]:
        with self._connect() as conn:
            if asset_id:
                rows = conn.execute(
                    "SELECT * FROM work_orders WHERE asset_id = ? ORDER BY created_at DESC LIMIT ?",
                    (asset_id, limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM work_orders ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [WorkOrderRecord(**dict(r)) for r in rows]

    def list_maintenance_history(self, asset_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if asset_id:
                rows = conn.execute(
                    "SELECT * FROM maintenance_history WHERE asset_id = ? ORDER BY created_at DESC LIMIT ?",
                    (asset_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM maintenance_history ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _row_to_alert(row: sqlite3.Row) -> AlertRecord:
        d = dict(row)
        d["top_sensors"] = json.loads(d.pop("top_sensors_json"))
        return AlertRecord(**d)
