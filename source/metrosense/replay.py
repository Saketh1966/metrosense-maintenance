"""Stateful replay worker with sensor explanations, alert dedup, restart recovery, and work-order drafting."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from source.metrosense.config import MetroSenseConfig
from source.metrosense.evaluate import HysteresisTracker
from source.metrosense.features import (
    WindowBatch,
    build_sliding_windows,
    label_windows_against_episodes,
    load_partition_range,
)
from source.metrosense.models import MetroModelBundle
from source.metrosense.schemas import AlertRecord, ReplayStateResponse, SensorContribution, WindowScoreRecord
from source.metrosense.storage import MetroStorage


def _build_explanation(
    top_contribs: list[SensorContribution],
    score: float,
    threshold: float,
    zone_label: str,
    episode_id: str | None,
    has_gap: bool,
) -> str:
    top_str = ", ".join(f"{c.sensor} ({c.mean_value:.2f} {c.unit})" for c in top_contribs[:3])
    status = "ANOMALY" if score >= threshold else "NOMINAL"
    gap_note = " [contains sampling gap]" if has_gap else ""
    ep_note = f" overlapping {episode_id} ({zone_label})" if episode_id else ""
    return f"{status} score={score:.3f} vs thr={threshold:.3f}{ep_note}; primary drivers: {top_str}.{gap_note}"


class ReplayEngine:
    """Replays ingested sensor partitions window-by-window with persisted cursor & idempotent alerts."""

    def __init__(
        self,
        config: MetroSenseConfig,
        storage: MetroStorage,
        bundle: MetroModelBundle,
        partitions_dir: str | Path,
    ) -> None:
        self.config = config
        self.storage = storage
        self.bundle = bundle
        self.partitions_dir = Path(partitions_dir)
        self._cached_key: tuple[str, str] | None = None
        self._cached_batch: WindowBatch | None = None
        self._cached_labels: tuple[list[str], list[str | None]] | None = None

    def _load_windows(self, start_iso: str, end_iso: str) -> tuple[WindowBatch, list[str], list[str | None]]:
        key = (start_iso, end_iso)
        if self._cached_key == key and self._cached_batch is not None and self._cached_labels is not None:
            return self._cached_batch, self._cached_labels[0], self._cached_labels[1]
        df = load_partition_range(
            self.partitions_dir,
            start_iso=start_iso,
            end_iso=end_iso,
            sensor_names=self.config.sensors.all_names,
        )
        batch = build_sliding_windows(
            df,
            sensor_names=self.config.sensors.all_names,
            window_size=self.config.windowing.window_size,
            stride=self.config.windowing.stride,
            max_gap_seconds=self.config.windowing.max_gap_seconds,
        )
        labels = label_windows_against_episodes(
            batch.start_times,
            batch.end_times,
            self.config.failure_episodes,
            self.config.decision.near_failure_precursor_hours,
        )
        self._cached_key = key
        self._cached_batch = batch
        self._cached_labels = labels
        return batch, labels[0], labels[1]

    def _restore_tracker(self, state: ReplayStateResponse) -> HysteresisTracker:
        tracker = HysteresisTracker(
            trigger_k=self.config.decision.hysteresis_trigger_k,
            clear_m=self.config.decision.hysteresis_clear_m,
            cooldown_minutes=self.config.decision.dedup_cooldown_minutes,
        )
        tracker.consecutive_high = state.consecutive_high
        tracker.consecutive_low = state.consecutive_low
        if state.active_alert_id:
            active_alert = self.storage.get_alert(state.active_alert_id)
            if active_alert:
                from source.metrosense.evaluate import AlertInterval

                tracker.active = AlertInterval(
                    opened_at=datetime.fromisoformat(active_alert.opened_at),
                    last_seen_at=datetime.fromisoformat(active_alert.last_seen_at),
                    closed_at=datetime.fromisoformat(active_alert.closed_at) if active_alert.closed_at else None,
                    peak_score=active_alert.peak_score,
                    hit_count=active_alert.hit_count,
                    zone_labels_seen={active_alert.zone_label},
                    matched_episodes={active_alert.matched_episode_id} if active_alert.matched_episode_id else set(),
                )
        return tracker

    def seek_near_episode(self, episode_id: str, hours_before: int = 12, model_name: str = "autoencoder") -> ReplayStateResponse:
        """Reset cursor right before a documented episode for rapid operator demonstration."""
        target = next((e for e in self.config.failure_episodes if e.episode_id == episode_id), None)
        if not target:
            raise ValueError(f"Unknown episode_id: {episode_id}")
        batch, _, _ = self._load_windows(self.config.splits.test_start, self.config.splits.test_end)
        ep_start = np.datetime64(datetime.fromisoformat(target.start_time)) - np.timedelta64(hours_before, "h")
        idx = int(np.searchsorted(batch.end_times, ep_start))
        idx = max(0, min(idx, max(len(batch.end_times) - 1, 0)))

        state = self.storage.get_or_init_replay_state(self.config.asset_id, default_model=model_name)
        state.model_name = model_name
        state.cursor_window_index = idx
        state.consecutive_high = 0
        state.consecutive_low = 0
        state.active_alert_id = None
        state.cursor_partition = target.start_time[:7]
        self.storage.save_replay_state(state)
        return state

    def run_steps(
        self,
        steps: int = 25,
        model_name: str = "autoencoder",
        auto_draft_work_order: bool = True,
    ) -> dict[str, Any]:
        """Advance replay by `steps` windows from persisted cursor and persist alerts/work orders."""
        if model_name not in self.bundle.detectors:
            raise ValueError(f"Model {model_name} not available in bundle")
        detector = self.bundle.detectors[model_name]
        threshold = float(detector.threshold)
        specs = self.config.sensors.all_specs
        sensor_names = self.config.sensors.all_names

        state = self.storage.get_or_init_replay_state(self.config.asset_id, default_model=model_name)
        state.model_name = model_name
        tracker = self._restore_tracker(state)

        batch, zone_labels, matched_eps = self._load_windows(self.config.splits.test_start, self.config.splits.test_end)
        n_total = len(batch.end_times)
        start_idx = min(state.cursor_window_index, n_total)
        end_idx = min(start_idx + steps, n_total)

        if start_idx >= end_idx:
            return {
                "state": state.model_dump(),
                "scored_windows": [],
                "alerts_triggered_or_updated": [],
                "work_orders_drafted": [],
                "end_of_stream": True,
            }

        sub_raw = batch.windows[start_idx:end_idx]
        sub_norm = self.bundle.scaler.transform(sub_raw)
        scores, contribs = detector.score_windows(sub_norm)

        scored_records: list[WindowScoreRecord] = []
        alerts_touched: list[AlertRecord] = []
        work_orders_created: list[dict[str, Any]] = []

        for offset in range(end_idx - start_idx):
            w_idx = start_idx + offset
            w_score = float(scores[offset])
            w_contrib = contribs[offset]
            st_iso = batch.start_times[w_idx].astype("datetime64[s]").item().isoformat()
            en_dt = batch.end_times[w_idx].astype("datetime64[s]").item()
            en_iso = en_dt.isoformat()
            has_gap = bool(batch.has_gap[w_idx])
            zone = zone_labels[w_idx]
            ep_id = matched_eps[w_idx]

            order = np.argsort(w_contrib)[::-1][:4]
            top_c = [
                SensorContribution(
                    sensor=sensor_names[j],
                    contribution=round(float(w_contrib[j]), 4),
                    mean_value=round(float(batch.raw_means[w_idx, j]), 3),
                    unit=specs[sensor_names[j]].unit,
                )
                for j in order
            ]
            explanation = _build_explanation(top_c, w_score, threshold, zone, ep_id, has_gap)
            sensor_means = {sensor_names[j]: round(float(batch.raw_means[w_idx, j]), 3) for j in range(len(sensor_names))}

            self.storage.record_window_score(
                asset_id=self.config.asset_id,
                model_name=model_name,
                window_index=w_idx,
                start_time=st_iso,
                end_time=en_iso,
                score=w_score,
                threshold=threshold,
                is_above_threshold=w_score >= threshold,
                has_gap=has_gap,
                zone_label=zone,
                matched_episode_id=ep_id,
                top_contributors=[c.model_dump() for c in top_c],
                explanation=explanation,
                sensor_means=sensor_means,
            )
            scored_records.append(
                WindowScoreRecord(
                    window_index=w_idx,
                    start_time=st_iso,
                    end_time=en_iso,
                    model_name=model_name,
                    score=round(w_score, 4),
                    threshold=round(threshold, 4),
                    is_above_threshold=w_score >= threshold,
                    has_gap=has_gap,
                    zone_label=zone,
                    matched_episode_id=ep_id,
                    top_contributors=top_c,
                    explanation=explanation,
                )
            )

            ev, interval = tracker.step(
                ts=en_dt,
                score=w_score,
                threshold=threshold,
                zone_label=zone,
                episode_id=ep_id,
            )
            if ev in ("opened", "dedup_active", "reopened_cooldown") and interval is not None:
                dedup_key = f"{self.config.asset_id}:{model_name}:{interval.opened_at.isoformat()}"
                alert_rec, created = self.storage.upsert_alert(
                    dedup_key=dedup_key,
                    asset_id=self.config.asset_id,
                    model_name=model_name,
                    timestamp=en_iso,
                    score=w_score,
                    threshold=threshold,
                    zone_label=zone,
                    matched_episode_id=ep_id,
                    top_sensors=[c.sensor for c in top_c[:3]],
                    explanation=explanation,
                )
                state.active_alert_id = alert_rec.alert_id
                if created:
                    state.total_alerts_opened += 1
                else:
                    state.total_alerts_deduplicated += 1
                alerts_touched.append(alert_rec)

                if auto_draft_work_order and created:
                    wo, wo_created = self.storage.create_work_order_idempotent(
                        asset_id=self.config.asset_id,
                        idempotency_key=f"wo:{dedup_key}",
                        alert_id=alert_rec.alert_id,
                        title=f"Inspect APU Compressor Anomaly ({', '.join(alert_rec.top_sensors[:2])})",
                        priority="critical" if ep_id else "high",
                        subsystem="APU Air Compressor",
                        recommended_action=f"Check pneumatic pressure & valves ({', '.join(alert_rec.top_sensors)}). {explanation}",
                        created_by=f"replay-{model_name}",
                    )
                    if wo_created:
                        work_orders_created.append(wo.model_dump())
            elif ev == "closed" and state.active_alert_id:
                self.storage.close_alert(state.active_alert_id, en_iso)
                state.active_alert_id = None

            state.cursor_partition = en_iso[:7]
            state.last_timestamp = en_iso

        state.cursor_window_index = end_idx
        state.consecutive_high = tracker.consecutive_high
        state.consecutive_low = tracker.consecutive_low
        state.total_windows_replayed += end_idx - start_idx
        self.storage.save_replay_state(state)

        return {
            "state": state.model_dump(),
            "scored_windows": [s.model_dump() for s in scored_records[-20:]],
            "alerts_triggered_or_updated": [a.model_dump() for a in alerts_touched],
            "work_orders_drafted": work_orders_created,
            "end_of_stream": end_idx >= n_total,
        }
