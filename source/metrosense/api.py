"""FastAPI application and SPA static server for MetroSense."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from source.metrosense.config import MetroSenseConfig, get_project_root, load_config
from source.metrosense.models import MetroModelBundle
from source.metrosense.replay import ReplayEngine
from source.metrosense.schemas import (
    AlertReviewRequest,
    ReplayRunRequest,
    WorkOrderCreateRequest,
    WorkOrderStatusUpdate,
)
from source.metrosense.storage import MetroStorage


def create_app(
    db_path: str | Path | None = None,
    partitions_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    config: MetroSenseConfig | None = None,
) -> FastAPI:
    root = get_project_root()
    cfg = config or load_config()
    resolved_db = Path(db_path or os.getenv("METROSENSE_DB_PATH") or (root / "data" / "metrosense.db"))
    resolved_parts = Path(partitions_dir or os.getenv("METROSENSE_PARTITIONS_DIR") or (root / "data" / "partitions"))
    resolved_ckpt = Path(checkpoint_dir or os.getenv("METROSENSE_CHECKPOINT_DIR") or (root / "artifacts" / "checkpoints"))
    resolved_reports = Path(reports_dir or (root / "reports"))

    storage = MetroStorage(resolved_db)

    @lru_cache(maxsize=1)
    def get_bundle() -> MetroModelBundle:
        if not (resolved_ckpt / "bundle_meta.json").exists():
            raise HTTPException(status_code=503, detail="Trained model bundle not found. Run scripts/train.py first.")
        return MetroModelBundle.load(resolved_ckpt)

    def get_engine() -> ReplayEngine:
        return ReplayEngine(
            config=cfg,
            storage=storage,
            bundle=get_bundle(),
            partitions_dir=resolved_parts,
        )

    app = FastAPI(
        title="MetroSense — Railway Equipment Health & Maintenance",
        description="Advisory compressor replay, anomaly scoring, alert dedup, operator review, and work-order drafting.",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.config = cfg
    app.state.storage = storage
    app.state.reports_dir = resolved_reports
    app.state.partitions_dir = resolved_parts
    app.state.checkpoint_dir = resolved_ckpt

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "asset_id": cfg.asset_id,
            "model_bundle_ready": (resolved_ckpt / "bundle_meta.json").exists(),
            "partitions_count": len(list(resolved_parts.glob("month=*/data.parquet"))),
            "advisory_only": True,
        }

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        state = storage.get_or_init_replay_state(cfg.asset_id)
        ingestion = storage.get_latest_ingestion()
        if ingestion is None and (resolved_parts / "manifest.json").exists():
            ingestion = json.loads((resolved_parts / "manifest.json").read_text(encoding="utf-8"))
        partitions = storage.list_partitions()
        if not partitions and ingestion:
            partitions = ingestion.get("partitions", [])
        alerts = storage.list_alerts(cfg.asset_id)
        work_orders = storage.list_work_orders(cfg.asset_id)
        thresholds = {}
        if (resolved_ckpt / "bundle_meta.json").exists():
            thresholds = get_bundle().metadata.get("calibration_stats", {})
        return {
            "asset_id": cfg.asset_id,
            "asset_name": cfg.asset_name,
            "advisory_disclaimer": "Advisory replay and diagnostic simulator only. No autonomous train or compressor control.",
            "replay_state": state.model_dump(),
            "ingestion_summary": ingestion,
            "partitions": partitions,
            "failure_episodes": [e.model_dump() for e in cfg.failure_episodes],
            "calibration_stats": thresholds,
            "counts": {
                "alerts_total": len(alerts),
                "alerts_open": sum(1 for a in alerts if a.status == "open"),
                "work_orders_total": len(work_orders),
            },
        }

    @app.get("/api/timeseries")
    def timeseries(limit: int = 240) -> dict[str, Any]:
        scores = storage.list_window_scores(cfg.asset_id, limit=min(max(limit, 10), 1000))
        return {
            "asset_id": cfg.asset_id,
            "count": len(scores),
            "windows": scores,
            "failure_episodes": [e.model_dump() for e in cfg.failure_episodes],
        }

    @app.get("/api/alerts")
    def list_alerts() -> list[dict[str, Any]]:
        return [a.model_dump() for a in storage.list_alerts(cfg.asset_id)]

    @app.post("/api/alerts/{alert_id}/review")
    def review_alert(alert_id: str, payload: AlertReviewRequest) -> dict[str, Any]:
        updated = storage.review_alert(alert_id, payload.status, payload.reviewer, payload.note)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
        return updated.model_dump()

    @app.get("/api/work-orders")
    def list_work_orders() -> list[dict[str, Any]]:
        return [w.model_dump() for w in storage.list_work_orders(cfg.asset_id)]

    @app.post("/api/work-orders")
    def create_work_order(payload: WorkOrderCreateRequest) -> dict[str, Any]:
        wo, created = storage.create_work_order_idempotent(
            asset_id=cfg.asset_id,
            idempotency_key=payload.idempotency_key,
            alert_id=payload.alert_id,
            title=payload.title,
            priority=payload.priority,
            subsystem=payload.subsystem,
            recommended_action=payload.recommended_action,
            created_by=payload.created_by,
        )
        return {"work_order": wo.model_dump(), "created": created, "idempotent_replay": not created}

    @app.post("/api/work-orders/{work_order_id}/status")
    def update_work_order(work_order_id: str, payload: WorkOrderStatusUpdate) -> dict[str, Any]:
        updated = storage.update_work_order_status(work_order_id, payload.status, payload.note)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Work order {work_order_id} not found")
        return updated.model_dump()

    @app.get("/api/history")
    def history() -> list[dict[str, Any]]:
        return storage.list_maintenance_history(cfg.asset_id)

    @app.get("/api/benchmark")
    def benchmark() -> dict[str, Any]:
        bpath = resolved_reports / "benchmark.json"
        if not bpath.exists():
            return {"available": False, "models": {}}
        return {"available": True, **json.loads(bpath.read_text(encoding="utf-8"))}

    @app.post("/api/replay/run")
    def replay_run(payload: ReplayRunRequest) -> dict[str, Any]:
        engine = get_engine()
        return engine.run_steps(
            steps=payload.steps,
            model_name=payload.model_name,
            auto_draft_work_order=payload.auto_draft_work_order,
        )

    @app.post("/api/replay/seek/{episode_id}")
    def replay_seek(episode_id: str, hours_before: int = 8, model_name: str = "autoencoder") -> dict[str, Any]:
        engine = get_engine()
        try:
            state = engine.seek_near_episode(episode_id, hours_before=hours_before, model_name=model_name)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return state.model_dump()

    @app.post("/api/replay/reset")
    def replay_reset(model_name: str = "autoencoder") -> dict[str, Any]:
        state = storage.reset_replay(cfg.asset_id, model_name=model_name)
        return state.model_dump()

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/assets/plotly.min.js")
    def plotly_js() -> FileResponse:
        import plotly

        js_path = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
        if not js_path.exists():
            raise HTTPException(status_code=404, detail="plotly.min.js not found in environment")
        return FileResponse(str(js_path), media_type="application/javascript")

    frontend_dir = root / "frontend"
    if frontend_dir.exists():
        static_dir = frontend_dir / "static"
        if static_dir.exists():
            app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()
