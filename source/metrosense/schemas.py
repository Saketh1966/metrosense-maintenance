"""Pydantic API and domain schemas for MetroSense."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SensorContribution(BaseModel):
    sensor: str
    contribution: float
    mean_value: float
    unit: str


class WindowScoreRecord(BaseModel):
    window_index: int
    start_time: str
    end_time: str
    model_name: str
    score: float
    threshold: float
    is_above_threshold: bool
    has_gap: bool
    zone_label: Literal["normal_ops", "near_failure_precursor", "confirmed_failure"]
    matched_episode_id: str | None = None
    top_contributors: list[SensorContribution] = Field(default_factory=list)
    explanation: str = ""


class AlertRecord(BaseModel):
    alert_id: str
    dedup_key: str
    asset_id: str
    model_name: str
    opened_at: str
    last_seen_at: str
    closed_at: str | None = None
    peak_score: float
    threshold: float
    hit_count: int
    zone_label: str
    matched_episode_id: str | None = None
    top_sensors: list[str]
    explanation: str
    status: Literal["open", "acknowledged", "confirmed_fault", "false_positive", "resolved"] = "open"
    reviewer_note: str | None = None
    reviewed_by: str | None = None
    reviewed_at: str | None = None


class AlertReviewRequest(BaseModel):
    status: Literal["acknowledged", "confirmed_fault", "false_positive", "resolved"]
    reviewer: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)


class WorkOrderCreateRequest(BaseModel):
    alert_id: str | None = None
    idempotency_key: str = Field(min_length=4, max_length=128)
    title: str = Field(min_length=3, max_length=160)
    priority: Literal["low", "medium", "high", "critical"] = "high"
    subsystem: str = Field(default="APU Air Compressor", max_length=80)
    recommended_action: str = Field(min_length=3, max_length=600)
    created_by: str = Field(default="operator-review", max_length=80)


class WorkOrderRecord(BaseModel):
    work_order_id: str
    idempotency_key: str
    alert_id: str | None
    asset_id: str
    title: str
    priority: str
    subsystem: str
    recommended_action: str
    status: Literal["draft", "approved", "scheduled", "completed", "cancelled"] = "draft"
    created_by: str
    created_at: str
    updated_at: str
    advisory_notice: str = "SIMULATED DRAFT ONLY - NO AUTONOMOUS RAILWAY CONTROL"


class WorkOrderStatusUpdate(BaseModel):
    status: Literal["draft", "approved", "scheduled", "completed", "cancelled"]
    note: str = Field(default="", max_length=500)


class ReplayRunRequest(BaseModel):
    steps: int = Field(default=25, ge=1, le=2000)
    model_name: str = Field(default="autoencoder")
    start_month: str | None = None
    auto_draft_work_order: bool = True


class ReplayStateResponse(BaseModel):
    asset_id: str
    model_name: str
    cursor_partition: str | None
    cursor_window_index: int
    last_timestamp: str | None
    consecutive_high: int
    consecutive_low: int
    active_alert_id: str | None
    total_windows_replayed: int
    total_alerts_opened: int
    total_alerts_deduplicated: int
    updated_at: str
