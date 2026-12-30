# MetroSense — Railway Equipment Health & Predictive Maintenance

> [!IMPORTANT]
> **Advisory Diagnostic & Replay Simulator Only:** MetroSense replays archived sensor telemetry from a metro train Air Production Unit (APU) for operator review and simulated work-order drafting. It performs **no live railway control, braking actuation, or autonomous maintenance dispatch**.

## Overview
MetroSense ingests the public **UCI MetroPT-3** compressor dataset (`1,516,948` observations across `15` analog and digital signals, `0.1 Hz` / median `10.0s` sampling, CC BY 4.0), validates timestamp integrity, physical bounds, and sampling jitter, partitions data into monthly Parquet files, trains three anomaly detectors strictly on normal Month 1 (`2020-02`), calibrates frozen thresholds on separate normal Month 2 (`2020-03`), and benchmarks identical sliding windows across the untouched chronological `2020-04` to `2020-09` period covering all four company-documented air-leak failure episodes (`F1`–`F4`).

A FastAPI backend + SQLite persistence layer powers a live replay engine with hysteresis/cooldown alert deduplication, per-sensor anomaly explanations, operator review state, idempotent work-order drafts, maintenance audit history, and an interactive Plotly dashboard.

## Architecture & Dataflow
```mermaid
flowchart LR
    CSV["MetroPT3 CSV<br/>(1.517M rows, 15 signals)"] --> ING["Ingest & Validate<br/>(timestamps, bounds, jitter)"]
    ING --> PQ["Monthly Parquet Partitions<br/>(2020-02 .. 2020-09)"]
    PQ --> TR["Train Only: 2020-02<br/>(17,900 windows, RobustScaler)"]
    TR --> CAL["Calibrate: 2020-03<br/>(19,200 windows, 0.995 quantile)"]
    CAL --> REP["Replay & Benchmark Engine<br/>(89,256 test windows)"]
    REP --> HYS["Hysteresis + Cooldown Dedup<br/>(k=3, m=5, 180 min)"]
    HYS --> DB["SQLite WAL State<br/>(alerts, reviews, idempotent WOs)"]
    DB --> API["FastAPI + Interactive UI<br/>(Plotly charts & operator queue)"]
```

## Quickstart & Setup
```bash
python -m venv .venv
.venv\Scripts\activate  # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

1. **Place the dataset** in `data/raw/MetroPT3(AirCompressor).csv` from [UCI MetroPT-3](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) (`DOI: 10.24432/C5VW3R`).
2. **Ingest, validate & partition**:
   ```bash
   python scripts/ingest.py
   ```
3. **Train models (Feb 2020) & calibrate thresholds (Mar 2020)**:
   ```bash
   python scripts/train.py
   ```
4. **Run chronological benchmark (Apr–Aug 2020)**:
   ```bash
   python scripts/benchmark.py
   ```
5. **Start API & interactive dashboard**:
   ```bash
   uvicorn source.metrosense.api:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000/` in your browser, click **Seek Near F1 (Apr 18)** or **Replay +100 Windows**, inspect per-sensor explanations, confirm or dismiss alerts, and draft idempotent simulated work orders.

### Docker (Optional)
```bash
docker build -t metrosense-maintenance .
docker run -p 8000:8000 -v "%cd%\data:/app/data" -v "%cd%\artifacts:/app/artifacts" metrosense-maintenance
```

## Modeling, Splits & Leakage Controls
- **Train Split (`2020-02-01` to `2020-03-01`)**: `17,900` windows (`window_size=60` samples / ~10 min, `stride=12` / ~2 min). `RobustChannelScaler` fits median and MAD/IQR/std (with >=0.5 floor for binary digital channels so switch toggles do not swamp analog drift) **strictly on training windows**.
- **Normal Calibration Split (`2020-03-01` to `2020-04-01`)**: `19,200` windows strictly prior to any documented failure; `0.995` quantile threshold is frozen before touching test data.
- **Untouched Chronological Evaluation (`2020-04-01` to `2020-09-01`)**: `89,256` identical windows spanning all 4 documented `Air leak` episodes (`F1`–`F4`), plus `48h` near-failure precursor vs confirmed-failure distinction.
- **Detectors Compared**:
  1. **Robust Rolling Z-Score** (`zscore`): clipped RMS of train-normalized channel deviations.
  2. **Isolation Forest** (`isolation_forest`): `150` trees on per-window summary stats (mean, std, min, max, delta across 15 sensors).
  3. **Compact 1D-CNN Temporal Autoencoder** (`autoencoder`): PyTorch `Conv1d` encoder-decoder (`hidden=24, latent=8`, `12` epochs, `seed=42`) trained on normal windows with per-channel MSE attribution.

## Benchmark Results (Untouched Apr–Aug 2020 Evaluation)
| Model | Confirmed Failure Recall | With Precursor Recall | False Alarms / Day (Out Buffer) | Time Under Alarm | Alerts Opened (Raw Crossings) | Latency p50 / p95 | Replay Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zscore` | 4/4 (100%) | 4/4 (100%) | 0.137 / day | 4.69% (138.5h) | 26 (4,143) | 0.028 / 0.046 ms | 197,280 win/s |
| `isolation_forest` | 1/4 (25%) | 1/4 (25%) | 0.196 / day | 0.38% (11.3h) | 33 (368) | 7.248 / 9.637 ms | 30,164 win/s |
| `autoencoder` | 4/4 (100%) | 4/4 (100%) | 0.288 / day | 5.72% (168.8h) | 53 (4,994) | 0.323 / 0.458 ms | 104,525 win/s |

- **Tradeoff Observed**: `zscore` achieves the lowest false-alarm rate (`0.137/day`) and fastest scoring (`0.046 ms` p95), whereas `autoencoder` provides substantially earlier near-failure precursor warnings on `F1` (`+47.54h` vs `-0.60h`) and `F4` (`+36.10h` vs `-0.17h`). `isolation_forest` missed `F1`, `F2`, and `F4` at the frozen `0.995` calibration quantile.

## Dashboard Preview
![MetroSense Dashboard](reports/ui_dashboard.png)

## Tests & Reports
- Unit, data-quality, leakage, restart, idempotency, and API integration tests: `pytest -v` (`tests/test_metrosense.py`)
- Live UI & end-to-end smoke check: `python scripts/smoke_e2e.py`
- Generated artifacts:
  - [Data Card](reports/data_card.md)
  - [Benchmark Report](reports/benchmark.md) & [benchmark.json](reports/benchmark.json)
  - [Test Results](reports/test_results.txt)
  - [CV Evidence](reports/CV_EVIDENCE.md) & [cv_evidence.json](reports/cv_evidence.json)

## Limitations
- **Single Asset**: Telemetry reflects one metro train compressor APU (`Feb–Aug 2020`); cross-fleet generalization is unverified.
- **Unlabeled Point Data**: Ground truth consists of 4 maintenance failure intervals (all `Air leak`); non-leak failure modes are untested.
- **No Operational Actuation**: Alerting and work-order drafting are simulated only; no real dispatch or train control integration.
