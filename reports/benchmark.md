# MetroSense Chronological Benchmark Report

- **Evaluation Window**: `2020-04-01T00:00:00` to `2020-09-01T00:00:00` (89,256 identical sliding windows; 1136 contain inter-sample gaps > 120.0s)
- **Train / Calibration Separation**: Scaler & models fit ONLY on Feb 2020 (`17,900` windows); thresholds frozen at `0.995` quantile on Mar 2020 (`19,200` windows).
- **Hysteresis & Dedup**: Trigger `3` consecutive anomalous windows, clear `5` normal windows, cooldown `180` min. Precursor buffer `48h` before failure onset.

## Model Comparison (Identical Windows)
| Model | Confirmed Failure Recall | With Precursor Recall | False Alarms / Day (Out Buffer) | False Alarms / Day (Out Failure) | Time Under Alarm | Alerts Opened (Raw Windows) | Latency p50 / p95 | Replay Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zscore` | 4/4 (1.00) | 4/4 | 0.137 | 0.144 | 4.69% (138.5h) | 26 (from 4143) | 0.028 / 0.046 ms | 197280 win/s |
| `isolation_forest` | 1/4 (0.25) | 1/4 | 0.196 | 0.196 | 0.38% (11.3h) | 33 (from 368) | 7.248 / 9.637 ms | 30164 win/s |
| `autoencoder` | 4/4 (1.00) | 4/4 | 0.288 | 0.321 | 5.72% (168.8h) | 53 (from 4994) | 0.323 / 0.458 ms | 104525 win/s |

## Per-Episode Recall & Lead Time
| Model | Episode | Phase | First Alert | Lead Time (+ = before start) | Peak Score |
| --- | --- | --- | --- | ---: | ---: |
| `zscore` | `F1` | `confirmed_failure` | `2020-04-18T00:36:12` | -0.60h | 3.5503 |
| `zscore` | `F2` | `near_failure_precursor` | `2020-05-29T23:28:58` | +0.02h | 3.1476 |
| `zscore` | `F3` | `near_failure_precursor` | `2020-06-03T10:19:43` | +47.67h | 3.7924 |
| `zscore` | `F4` | `confirmed_failure` | `2020-07-15T14:39:55` | -0.17h | 3.0678 |
| `isolation_forest` | `F1` | `missed` | `None` | MISS | 0.0000 |
| `isolation_forest` | `F2` | `missed` | `None` | MISS | 0.0000 |
| `isolation_forest` | `F3` | `confirmed_failure` | `2020-06-05T14:19:38` | -4.33h | 0.6882 |
| `isolation_forest` | `F4` | `missed` | `None` | MISS | 0.0000 |
| `autoencoder` | `F1` | `near_failure_precursor` | `2020-04-16T00:27:25` | +47.54h | 5.7060 |
| `autoencoder` | `F2` | `near_failure_precursor` | `2020-05-29T23:23:02` | +0.12h | 5.8413 |
| `autoencoder` | `F3` | `near_failure_precursor` | `2020-06-03T10:13:46` | +47.77h | 11.1465 |
| `autoencoder` | `F4` | `near_failure_precursor` | `2020-07-14T02:24:11` | +36.10h | 2.2539 |

> [!NOTE]
> Positive lead time indicates an alert opened inside the `48h` near-failure precursor window prior to documented start time; negative lead time indicates detection after failure onset inside the failure interval.
