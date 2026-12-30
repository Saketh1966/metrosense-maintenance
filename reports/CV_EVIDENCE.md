# CV Evidence Report — MetroSense

- **Project Title**: MetroSense — Railway Equipment Health & Maintenance
- **Status**: `COMPLETE`
- **Repository URL**: `https://github.com/Saketh1966/metrosense-maintenance` (Private)
- **Implementation Commit Hash**: `9242a6b74807719a14c676517bb37a2e848e5455`
- **Date**: `2026-12-30`

## 1. Title & One-Line Overview (For CV)
- **Title**: MetroSense — Railway Equipment Health & Predictive Maintenance Platform
- **Overview**: End-to-end compressor telemetry ingestion, chronological anomaly detection, stateful replay worker, alert deduplication, and operator review console on 1.52M real metro APU observations.

## 2. Candidate One-Line CV Bullets (<= 115 chars each)
1. `Built MetroSense on 1.52M UCI MetroPT-3 rows; 1D-CNN autoencoder hit 4/4 recall with 0.46ms p95 scoring latency.` *(110 chars)*
2. `Cut 4,994 raw threshold crossings to 53 alerts (0.29/day) via hysteresis, cooldown dedup, and SQLite recovery.` *(111 chars)*
3. `Shipped FastAPI replay worker, Plotly telemetry UI, and idempotent work-order drafts; 5/5 pytest & UI E2E pass.` *(112 chars)*

## 3. Dataset Provenance, License & Sample Counts
- **Dataset**: UCI MetroPT-3 (`https://archive.ics.uci.edu/dataset/791/metropt+3+dataset`, DOI `10.24432/C5VW3R`)
- **License**: `CC BY 4.0` (Creative Commons Attribution 4.0 International)
- **File & Hash**: `MetroPT3(AirCompressor).csv` (`218,300,507` bytes, SHA-256 `db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24`)
- **Actual Sample Counts**: `1,516,948` clean observations across `15` sensors (`7` analog, `8` digital), `0.1 Hz` (`p50=10.0s`, `p95=10.0s`, `327` gaps > `120s`), spanning `2020-02-01` to `2020-09-01`, partitioned into `8` monthly Parquet files (`reports/data_card.md`).
- **Observed vs Synthetic Distinction**: All model training, threshold calibration, chronological evaluation (`89,256` windows), and `smoke_e2e.py` UI replay used **real observed UCI MetroPT-3 partitions**. Pytest unit/integration tests (`tests/test_metrosense.py`) use deterministic synthetic CSV fixtures to test edge cases (missing channels, duplicate timestamps, timestamp gaps, restart recovery, and idempotency).

## 4. Human Contribution vs AI-Assisted Development
- **Development Mode**: AI-assisted implementation, refactoring, and automated verification conducted via Antigravity under user direction (`Saketh1966` build queue specification and acceptance criteria). All scripts (`scripts/ingest.py`, `scripts/train.py`, `scripts/benchmark.py`, `scripts/smoke_e2e.py`) and test suites (`tests/test_metrosense.py`) are reproducible locally by running `.venv\Scripts\python.exe`.

## 5. Chronological Split & Leakage Controls
- **Train (`2020-02-01` to `2020-03-01`)**: `17,900` windows (`window_size=60`, `stride=12`). `RobustChannelScaler` (`source/metrosense/features.py#L100-L157`) fits median and MAD/IQR/std strictly on this normal Month 1 slice, enforcing a `>=0.5` floor on binary digital channels.
- **Normal Calibration (`2020-03-01` to `2020-04-01`)**: `19,200` windows strictly prior to any failure episode; `0.995` quantile threshold frozen before test evaluation (`source/metrosense/models.py#L316-L330`).
- **Untouched Chronological Evaluation (`2020-04-01` to `2020-09-01`)**: `89,256` identical sliding windows (`1,136` containing >120s inter-sample gaps), covering all 4 documented `Air leak` episodes (`F1`–`F4`), distinguishing `confirmed_failure` intervals from `48h` `near_failure_precursor` windows (`source/metrosense/features.py#L169-L196`).

## 6. Model Architecture, Training & Hardware
- **Hardware**: Windows 11, 16 logical CPUs, 16.42 GB RAM, CPU PyTorch `2.16.0` (Python `3.12.1`), `seed=42`.
- **Models Compared** (`source/metrosense/models.py`):
  1. `RobustRollingZScoreDetector` (`clip_z=20.0`, RMS aggregation; calibrated threshold `2.711359`)
  2. `IsolationForestDetector` (`n_estimators=150`, `max_samples=4096`, `contamination=0.005`, 75 summary features; threshold `0.659124`)
  3. `TemporalAutoencoderDetector` (`ConvTemporalAutoencoder`: `Conv1d(15->24, k=5)` -> `AvgPool1d(2)` -> `Conv1d(24->8, k=5)` -> `Upsample(2)` -> `Conv1d(8->24, k=5)` -> `Conv1d(24->15, k=3)`, `epochs=12`, `batch_size=128`, `lr=0.001`; `11.708s` training runtime, final train MSE `0.003076`, threshold `1.085557`).

## 7. Measured Benchmark Metrics (`reports/benchmark.json`, `89,256` Test Windows)
| Model | Confirmed Failure Recall | With Precursor Recall | False Alarms/Day (Out 48h Buffer) | False Alarms/Day (Out Failure) | Time Under Alarm | Alerts Opened (Raw Crossings) | p50 / p95 Latency | Replay Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zscore` | 4/4 (100%) | 4/4 (100%) | 0.137 | 0.144 | 4.69% (138.5h) | 26 (4,143) | 0.028 / 0.046 ms | 197,280 win/s |
| `isolation_forest` | 1/4 (25%) | 1/4 (25%) | 0.196 | 0.196 | 0.38% (11.3h) | 33 (368) | 7.248 / 9.637 ms | 30,164 win/s |
| `autoencoder` | 4/4 (100%) | 4/4 (100%) | 0.288 | 0.321 | 5.72% (168.8h) | 53 (4,994) | 0.323 / 0.458 ms | 104,525 win/s |

- **Per-Episode Lead Times (`autoencoder` vs `zscore`, `+` = before start)**:
  - `F1` (`2020-04-18`): `autoencoder +47.54h` (`near_failure_precursor`) vs `zscore -0.60h` (`confirmed_failure`) vs `isolation_forest MISS`
  - `F2` (`2020-05-29`): `autoencoder +0.12h` vs `zscore +0.02h` vs `isolation_forest MISS`
  - `F3` (`2020-06-05`): `autoencoder +47.77h` vs `zscore +47.67h` vs `isolation_forest -4.33h`
  - `F4` (`2020-07-15`): `autoencoder +36.10h` vs `zscore -0.17h` vs `isolation_forest MISS`

## 8. Tests & Verification Evidence (`reports/test_results.txt`)
- `.\.venv\Scripts\ruff.exe check source tests scripts` -> exit `0` (all checks passed)
- `.\.venv\Scripts\pytest.exe -v` -> exit `0`, **5/5 passed** in `12.40s` (`tests/test_metrosense.py`)
- `.\.venv\Scripts\python.exe scripts\smoke_e2e.py` -> exit `0` (`16s`), verified live Uvicorn API + real `F3` replay (`180` windows, `1` alert opened, `121` deduplicated, `1` confirmed review, `1` idempotent work order) + headless Chrome Playwright UI (`0` console/page errors, `12` Plotly SVG elements, `reports/ui_dashboard.png`)

## 9. Key Decisions, Failures & Mitigations
- **Initial Calibration Failure Caught & Fixed**: Initial `scale_floor=0.05` caused binary channels (`Oil_level`, `Caudal_impulses`) constant in Feb (`1.0`) but toggling to `0.0` in Mar to yield `z=20` (`MSE=400`), inflating `autoencoder` threshold to `61.29` and causing `0` test detections. Resolved by assigning binary channels a `>=0.5` floor in `RobustChannelScaler` (`source/metrosense/features.py#L118-L124`) and calibrating at `0.995` quantile.
- **GitHub Workflow Scope**: OAuth token lacks `workflow` scope, so CI template is stored at `ci/github-actions-ci.yml` rather than `.github/workflows/ci.yml`.
- **Dashboard Visual Bug Caught & Fixed**: Initial UI shaded the entire 2-day `F3` episode outside the replayed window range; clipped shapes to `[minX, maxX]` and added `manifest.json` fallback for fresh SQLite DBs (`frontend/static/app.js#L121-L143`, `source/metrosense/api.py#L86-L95`).

## 10. Traceable References
- Ingestion & validation: `source/metrosense/ingest.py` (`validate_and_partition_csv`, `write_data_card`)
- Train-only scaler & gap-aware windowing: `source/metrosense/features.py` (`RobustChannelScaler`, `build_sliding_windows`, `label_windows_against_episodes`)
- Models & calibration: `source/metrosense/models.py` (`RobustRollingZScoreDetector`, `IsolationForestDetector`, `TemporalAutoencoderDetector`, `train_and_calibrate_models`)
- Hysteresis, dedup & evaluation: `source/metrosense/evaluate.py` (`HysteresisTracker`, `evaluate_model_on_batch`, `run_benchmark_evaluation`)
- Replay & persistence: `source/metrosense/replay.py`, `source/metrosense/storage.py`
- API & UI: `source/metrosense/api.py`, `frontend/index.html`, `frontend/static/app.js`
- Evidence files: `reports/data_card.md`, `reports/benchmark.json`, `reports/benchmark.md`, `reports/test_results.txt`, `reports/ui_dashboard.png`

## 11. Limitations & Remaining Tasks
- **Single-Asset Scope**: Trained/evaluated on one train APU compressor (`Feb-Aug 2020`); multi-unit transfer is unverified.
- **Fault Mode Coverage**: All 4 documented episodes are `Air leak`; other mechanical/electrical failure modes are unobserved.
- **Advisory Only**: No real railway control or CMMS integration; work orders are simulated local SQLite drafts.
- **Remaining Optional Task**: Copy `ci/github-actions-ci.yml` to `.github/workflows/ci.yml` via a token with `workflow` scope to activate GitHub Actions CI.
