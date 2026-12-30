"""Shared hysteresis state machine and chronological benchmark evaluator."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from source.metrosense.config import MetroSenseConfig
from source.metrosense.features import WindowBatch, label_windows_against_episodes
from source.metrosense.models import MetroModelBundle


@dataclass
class AlertInterval:
    opened_at: datetime
    last_seen_at: datetime
    closed_at: datetime | None
    peak_score: float
    hit_count: int
    zone_labels_seen: set[str]
    matched_episodes: set[str]


class HysteresisTracker:
    """Shared hysteresis + cooldown deduplication state machine for evaluation and live replay."""

    def __init__(
        self,
        trigger_k: int = 3,
        clear_m: int = 5,
        cooldown_minutes: int = 180,
    ) -> None:
        self.trigger_k = int(trigger_k)
        self.clear_m = int(clear_m)
        self.cooldown = timedelta(minutes=int(cooldown_minutes))
        self.consecutive_high = 0
        self.consecutive_low = 0
        self.active: AlertInterval | None = None
        self.last_closed: AlertInterval | None = None
        self.history: list[AlertInterval] = []
        self.deduplicated_hits = 0

    def step(
        self,
        ts: datetime,
        score: float,
        threshold: float,
        zone_label: str,
        episode_id: str | None,
    ) -> tuple[str, AlertInterval | None]:
        """Advance state machine by one window. Returns (event_type, current_or_closed_interval)."""
        above = score >= threshold
        if above:
            self.consecutive_high += 1
            self.consecutive_low = 0
            if self.active is not None:
                self.active.last_seen_at = ts
                self.active.peak_score = max(self.active.peak_score, score)
                self.active.hit_count += 1
                self.active.zone_labels_seen.add(zone_label)
                if episode_id:
                    self.active.matched_episodes.add(episode_id)
                self.deduplicated_hits += 1
                return "dedup_active", self.active

            if self.consecutive_high >= self.trigger_k:
                # Check cooldown deduplication against most recently closed alert
                if self.last_closed is not None and (ts - self.last_closed.last_seen_at) <= self.cooldown:
                    reopened = self.last_closed
                    reopened.closed_at = None
                    reopened.last_seen_at = ts
                    reopened.peak_score = max(reopened.peak_score, score)
                    reopened.hit_count += 1
                    reopened.zone_labels_seen.add(zone_label)
                    if episode_id:
                        reopened.matched_episodes.add(episode_id)
                    self.active = reopened
                    self.last_closed = None
                    self.deduplicated_hits += 1
                    return "reopened_cooldown", self.active

                interval = AlertInterval(
                    opened_at=ts,
                    last_seen_at=ts,
                    closed_at=None,
                    peak_score=score,
                    hit_count=1,
                    zone_labels_seen={zone_label},
                    matched_episodes={episode_id} if episode_id else set(),
                )
                self.active = interval
                self.history.append(interval)
                return "opened", interval
            return "pre_trigger", None

        # Score below threshold
        self.consecutive_low += 1
        self.consecutive_high = 0
        if self.active is not None and self.consecutive_low >= self.clear_m:
            self.active.closed_at = ts
            closed = self.active
            self.last_closed = closed
            self.active = None
            return "closed", closed
        return "normal", self.active


def _to_py_dt(np_dt: np.datetime64) -> datetime:
    return np_dt.astype("datetime64[s]").item()


def evaluate_model_on_batch(
    model_name: str,
    bundle: MetroModelBundle,
    batch_norm: np.ndarray,
    batch: WindowBatch,
    zone_labels: Sequence[str],
    matched_episodes: Sequence[str | None],
    config: MetroSenseConfig,
) -> dict[str, Any]:
    """Evaluate one detector over identical chronological windows with latency & episode recall."""
    detector = bundle.detectors[model_name]
    threshold = float(detector.threshold)

    # Full batch timing
    t0 = time.perf_counter()
    scores, _ = detector.score_windows(batch_norm)
    batch_sec = time.perf_counter() - t0
    n_windows = len(scores)
    throughput_wps = round(n_windows / max(batch_sec, 1e-9), 1)

    # Single-window streaming latency (p50 / p95 over deterministic sample of 500 windows)
    sample_count = min(500, n_windows)
    latencies_ms = []
    if sample_count > 0:
        sample_indices = np.linspace(0, n_windows - 1, sample_count, dtype=int)
        for idx in sample_indices:
            one_w = batch_norm[idx : idx + 1]
            s0 = time.perf_counter()
            detector.score_windows(one_w)
            latencies_ms.append((time.perf_counter() - s0) * 1000.0)
    p50_ms = round(float(np.percentile(latencies_ms, 50)), 4) if latencies_ms else 0.0
    p95_ms = round(float(np.percentile(latencies_ms, 95)), 4) if latencies_ms else 0.0

    tracker = HysteresisTracker(
        trigger_k=config.decision.hysteresis_trigger_k,
        clear_m=config.decision.hysteresis_clear_m,
        cooldown_minutes=config.decision.dedup_cooldown_minutes,
    )

    alarm_active_flags = np.zeros(n_windows, dtype=bool)
    end_dts = [_to_py_dt(t) for t in batch.end_times]
    for i in range(n_windows):
        _, _active = tracker.step(
            ts=end_dts[i],
            score=float(scores[i]),
            threshold=threshold,
            zone_label=zone_labels[i],
            episode_id=matched_episodes[i],
        )
        alarm_active_flags[i] = tracker.active is not None

    # Compute time under alarm capped across true gap intervals so blackouts aren't counted as active alarms
    if n_windows > 1:
        step_secs = np.array(
            [min(max((end_dts[i] - end_dts[i - 1]).total_seconds(), 0.0), config.windowing.max_gap_seconds) for i in range(1, n_windows)]
        )
        total_monitored_hours = float(np.sum(step_secs) / 3600.0)
        alarm_hours = float(np.sum(step_secs[alarm_active_flags[1:]]) / 3600.0)
        total_span_days = max((end_dts[-1] - end_dts[0]).total_seconds() / 86400.0, 1e-6)
    else:
        total_monitored_hours = 0.0
        alarm_hours = 0.0
        total_span_days = 1.0

    # Episode recall and lead-time decomposition
    precursor_delta = timedelta(hours=config.decision.near_failure_precursor_hours)
    episode_results: list[dict[str, Any]] = []
    detected_confirmed = 0
    detected_with_precursor = 0

    for ep in config.failure_episodes:
        ep_start = datetime.fromisoformat(ep.start_time)
        ep_end = datetime.fromisoformat(ep.end_time)
        ep_pre = ep_start - precursor_delta

        overlapping_confirmed = []
        overlapping_precursor_or_failure = []
        for alt in tracker.history:
            alt_end = alt.closed_at or alt.last_seen_at
            if alt_end >= ep_start and alt.opened_at <= ep_end:
                overlapping_confirmed.append(alt)
            if alt_end >= ep_pre and alt.opened_at <= ep_end:
                overlapping_precursor_or_failure.append(alt)

        hit_confirmed = len(overlapping_confirmed) > 0
        hit_any = len(overlapping_precursor_or_failure) > 0
        if hit_confirmed:
            detected_confirmed += 1
        if hit_any:
            detected_with_precursor += 1

        first_alert = (
            min(overlapping_precursor_or_failure, key=lambda a: a.opened_at)
            if overlapping_precursor_or_failure
            else None
        )
        if first_alert is not None:
            lead_hours = round((ep_start - first_alert.opened_at).total_seconds() / 3600.0, 3)
            detection_phase = "near_failure_precursor" if first_alert.opened_at < ep_start else "confirmed_failure"
        else:
            lead_hours = None
            detection_phase = "missed"

        episode_results.append(
            {
                "episode_id": ep.episode_id,
                "start_time": ep.start_time,
                "end_time": ep.end_time,
                "detected_confirmed_window": hit_confirmed,
                "detected_precursor_or_failure": hit_any,
                "detection_phase": detection_phase,
                "first_alert_at": first_alert.opened_at.isoformat() if first_alert else None,
                "lead_time_hours": lead_hours,
                "peak_score": round(max((a.peak_score for a in overlapping_precursor_or_failure), default=0.0), 4),
            }
        )

    # Distinguish false alarms strictly outside confirmed failure vs outside failure+precursor buffer
    ep_bounds = [(datetime.fromisoformat(e.start_time), datetime.fromisoformat(e.end_time)) for e in config.failure_episodes]
    false_alarms_outside_confirmed = 0
    false_alarms_outside_buffer = 0
    near_failure_only_alerts = 0
    confirmed_failure_alerts = 0

    for alt in tracker.history:
        alt_end = alt.closed_at or alt.last_seen_at
        in_confirmed = any(alt_end >= st and alt.opened_at <= en for st, en in ep_bounds)
        in_buffer = any(alt_end >= (st - precursor_delta) and alt.opened_at <= en for st, en in ep_bounds)
        if in_confirmed:
            confirmed_failure_alerts += 1
        elif in_buffer:
            near_failure_only_alerts += 1
            false_alarms_outside_confirmed += 1
        else:
            false_alarms_outside_confirmed += 1
            false_alarms_outside_buffer += 1

    raw_above = int(np.sum(scores >= threshold))
    return {
        "model_name": model_name,
        "threshold": round(threshold, 6),
        "test_windows": n_windows,
        "raw_above_threshold_windows": raw_above,
        "alerts_opened_after_hysteresis_dedup": len(tracker.history),
        "deduplicated_window_hits": tracker.deduplicated_hits,
        "confirmed_failure_alerts": confirmed_failure_alerts,
        "near_failure_precursor_alerts": near_failure_only_alerts,
        "false_alarms_outside_buffer": false_alarms_outside_buffer,
        "false_alarms_outside_confirmed": false_alarms_outside_confirmed,
        "false_alarms_per_day_outside_buffer": round(false_alarms_outside_buffer / total_span_days, 4),
        "false_alarms_per_day_outside_confirmed": round(false_alarms_outside_confirmed / total_span_days, 4),
        "episode_recall_confirmed": round(detected_confirmed / max(len(config.failure_episodes), 1), 4),
        "episode_recall_with_precursor": round(detected_with_precursor / max(len(config.failure_episodes), 1), 4),
        "episodes_detected_confirmed": detected_confirmed,
        "episodes_detected_with_precursor": detected_with_precursor,
        "total_episodes": len(config.failure_episodes),
        "time_under_alarm_hours": round(alarm_hours, 3),
        "monitored_hours": round(total_monitored_hours, 3),
        "time_under_alarm_pct": round(100.0 * alarm_hours / max(total_monitored_hours, 1e-9), 3),
        "p50_scoring_latency_ms": p50_ms,
        "p95_scoring_latency_ms": p95_ms,
        "replay_throughput_windows_per_sec": throughput_wps,
        "episode_details": episode_results,
    }


def run_benchmark_evaluation(
    bundle: MetroModelBundle,
    test_batch: WindowBatch,
    config: MetroSenseConfig,
    reports_dir: str | Path,
) -> dict[str, Any]:
    """Run identical-window evaluation across all 3 models and save benchmark.json + benchmark.md."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_norm = bundle.scaler.transform(test_batch.windows)
    zone_labels, matched_episodes = label_windows_against_episodes(
        test_batch.start_times,
        test_batch.end_times,
        config.failure_episodes,
        config.decision.near_failure_precursor_hours,
    )

    model_results = {}
    for name in ["zscore", "isolation_forest", "autoencoder"]:
        model_results[name] = evaluate_model_on_batch(
            model_name=name,
            bundle=bundle,
            batch_norm=test_norm,
            batch=test_batch,
            zone_labels=zone_labels,
            matched_episodes=matched_episodes,
            config=config,
        )

    summary = {
        "project": "MetroSense",
        "asset_id": config.asset_id,
        "dataset": config.dataset.name,
        "split_scope": {
            "train": f"{config.splits.train_start} to {config.splits.train_end}",
            "calibration": f"{config.splits.calibration_start} to {config.splits.calibration_end}",
            "untouched_test": f"{config.splits.test_start} to {config.splits.test_end}",
            "test_windows": int(test_batch.windows.shape[0]),
            "gapped_test_windows": int(np.sum(test_batch.has_gap)),
            "window_size": config.windowing.window_size,
            "stride": config.windowing.stride,
            "calibration_quantile": config.decision.calibration_quantile,
            "hysteresis_trigger_k": config.decision.hysteresis_trigger_k,
            "hysteresis_clear_m": config.decision.hysteresis_clear_m,
            "dedup_cooldown_minutes": config.decision.dedup_cooldown_minutes,
            "near_failure_precursor_hours": config.decision.near_failure_precursor_hours,
        },
        "training_metadata": bundle.metadata,
        "models": model_results,
    }

    (out_dir / "benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build clean markdown comparison table
    rows = []
    for name in ["zscore", "isolation_forest", "autoencoder"]:
        r = model_results[name]
        rows.append(
            f"| `{name}` | {r['episodes_detected_confirmed']}/{r['total_episodes']} ({r['episode_recall_confirmed']:.2f}) | "
            f"{r['episodes_detected_with_precursor']}/{r['total_episodes']} | "
            f"{r['false_alarms_per_day_outside_buffer']:.3f} | {r['false_alarms_per_day_outside_confirmed']:.3f} | "
            f"{r['time_under_alarm_pct']:.2f}% ({r['time_under_alarm_hours']:.1f}h) | "
            f"{r['alerts_opened_after_hysteresis_dedup']} (from {r['raw_above_threshold_windows']}) | "
            f"{r['p50_scoring_latency_ms']:.3f} / {r['p95_scoring_latency_ms']:.3f} ms | {r['replay_throughput_windows_per_sec']:.0f} win/s |"
        )
    ep_rows = []
    for name in ["zscore", "isolation_forest", "autoencoder"]:
        for ep in model_results[name]["episode_details"]:
            lead = f"{ep['lead_time_hours']:+.2f}h" if ep["lead_time_hours"] is not None else "MISS"
            ep_rows.append(
                f"| `{name}` | `{ep['episode_id']}` | `{ep['detection_phase']}` | `{ep['first_alert_at'] or 'None'}` | {lead} | {ep['peak_score']:.4f} |"
            )

    md = f"""# MetroSense Chronological Benchmark Report

- **Evaluation Window**: `{config.splits.test_start}` to `{config.splits.test_end}` ({test_batch.windows.shape[0]:,} identical sliding windows; {int(np.sum(test_batch.has_gap))} contain inter-sample gaps > {config.windowing.max_gap_seconds}s)
- **Train / Calibration Separation**: Scaler & models fit ONLY on Feb 2020 (`{bundle.metadata.get('train_window_count', 0):,}` windows); thresholds frozen at `{config.decision.calibration_quantile}` quantile on Mar 2020 (`{bundle.metadata.get('calib_window_count', 0):,}` windows).
- **Hysteresis & Dedup**: Trigger `{config.decision.hysteresis_trigger_k}` consecutive anomalous windows, clear `{config.decision.hysteresis_clear_m}` normal windows, cooldown `{config.decision.dedup_cooldown_minutes}` min. Precursor buffer `{config.decision.near_failure_precursor_hours}h` before failure onset.

## Model Comparison (Identical Windows)
| Model | Confirmed Failure Recall | With Precursor Recall | False Alarms / Day (Out Buffer) | False Alarms / Day (Out Failure) | Time Under Alarm | Alerts Opened (Raw Windows) | Latency p50 / p95 | Replay Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

## Per-Episode Recall & Lead Time
| Model | Episode | Phase | First Alert | Lead Time (+ = before start) | Peak Score |
| --- | --- | --- | --- | ---: | ---: |
{chr(10).join(ep_rows)}

> [!NOTE]
> Positive lead time indicates an alert opened inside the `{config.decision.near_failure_precursor_hours}h` near-failure precursor window prior to documented start time; negative lead time indicates detection after failure onset inside the failure interval.
"""
    (out_dir / "benchmark.md").write_text(md, encoding="utf-8")
    return summary
