# MetroSense Data Card — UCI MetroPT-3

## Source & License
- **Dataset**: UCI MetroPT-3
- **Repository URL**: https://archive.ics.uci.edu/dataset/791/metropt+3+dataset
- **Direct Download**: https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip
- **DOI**: `10.24432/C5VW3R`
- **License**: `CC BY 4.0` (Creative Commons Attribution 4.0 International)
- **Ingestion Timestamp (UTC)**: `2026-12-30T09:48:01+00:00`
- **Source File**: `MetroPT3(AirCompressor).csv` (218,300,507 bytes)
- **CSV SHA-256**: `db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24`
- **Archive ZIP SHA-256**: `aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a`

## Measured Dimensions & Integrity Audit
- **Raw Rows**: 1,516,948
- **Clean Validated Rows**: 1,516,948
- **Sensor Channels**: 15 (7 analog + 8 digital)
- **Time Coverage**: `2020-02-01T00:00:00` to `2020-09-01T03:59:50`
- **Unparseable Timestamps**: 0
- **Duplicate Timestamps Removed**: 0
- **Rows Dropped for Missing Channels**: 0
- **Out-of-Physical-Bounds Readings**: 0
- **Observed Sampling Interval**: p50 = `10.0s` (0.1 Hz), p95 = `10.0s`, p99 = `12.0s`, min = `8.0s`, max = `172918.0s`
- **Sampling Gaps**: `>60s` = 331, `>120.0s` = 327, `>600s` = 230

> [!NOTE]
> The UCI dataset page abstract mentions 1 Hz onboarding logging while the attribute summary and published CSV index increments (`0, 10, 20, ...`) reflect 10:1 downsampling to **0.1 Hz (median 10.0s interval)**. All MetroSense windowing uses the measured 10.0s cadence.

## Monthly Parquet Partitions
| Month | Rows | Min Timestamp | Max Timestamp | Gaps (>120.0s) |
| --- | ---: | --- | --- | ---: |
| `2020-02` | 214,850 | `2020-02-01T00:00:00` | `2020-02-28T23:57:08` | 35 |
| `2020-03` | 230,448 | `2020-03-01T04:00:09` | `2020-03-31T23:59:59` | 41 |
| `2020-04` | 198,734 | `2020-04-01T00:00:09` | `2020-04-30T23:39:23` | 53 |
| `2020-05` | 212,800 | `2020-05-01T12:33:38` | `2020-05-31T23:49:44` | 51 |
| `2020-06` | 216,514 | `2020-06-01T00:32:02` | `2020-06-30T23:59:58` | 37 |
| `2020-07` | 222,638 | `2020-07-01T00:00:08` | `2020-07-31T23:59:52` | 64 |
| `2020-08` | 220,434 | `2020-08-01T00:00:02` | `2020-08-31T20:15:10` | 41 |
| `2020-09` | 530 | `2020-09-01T00:37:33` | `2020-09-01T03:59:50` | 1 |

## Chronological Split Manifest (Zero Leakage)
- **Train (Normal Month 1)**: `2020-02-01T00:00:00` to `2020-03-01T00:00:00` (scalers & all detectors fit strictly here)
- **Normal Calibration Segment**: `2020-03-01T00:00:00` to `2020-04-01T00:00:00` (threshold frozen before seeing April–August test data)
- **Untouched Chronological Test**: `2020-04-01T00:00:00` to `2020-09-01T00:00:00` (all 4 documented failure episodes)

## Documented Failure Episodes (Unlabeled Point Data)
| Episode | Start Time | End Time | Type | Severity | Reference Note |
| --- | --- | --- | --- | --- | --- |
| `F1` | `2020-04-18T00:00:00` | `2020-04-18T23:59:00` | Air leak | High stress | Documented company failure report #1 |
| `F2` | `2020-05-29T23:30:00` | `2020-05-30T06:00:00` | Air leak | High stress | Documented company failure report #2 (UCI note references maintenance) |
| `F3` | `2020-06-05T10:00:00` | `2020-06-07T14:30:00` | Air leak | High stress | Maintenance logged 2020-06-08 16:00 |
| `F4` | `2020-07-15T14:30:00` | `2020-07-15T19:00:00` | Air leak | High stress | Maintenance logged 2020-07-16 00:00 |

## Sensor Schema & Quality Bounds
| Channel | Unit | Valid Bounds | Nulls | Out of Bounds | Description |
| --- | --- | --- | ---: | ---: | --- |
| `TP2` | bar | [-1.0, 15.0] | 0 | 0 | Compressor pressure |
| `TP3` | bar | [-1.0, 15.0] | 0 | 0 | Pneumatic panel pressure |
| `H1` | bar | [-1.0, 15.0] | 0 | 0 | Cyclonic separator discharge pressure drop |
| `DV_pressure` | bar | [-1.0, 15.0] | 0 | 0 | Air dryer towers discharge pressure drop |
| `Reservoirs` | bar | [-1.0, 15.0] | 0 | 0 | Downstream reservoir pressure |
| `Oil_temperature` | degC | [-20.0, 150.0] | 0 | 0 | Compressor oil temperature |
| `Motor_current` | A | [-1.0, 40.0] | 0 | 0 | Three-phase motor current (one phase) |
| `COMP` | binary | [0.0, 1.0] | 0 | 0 | Air intake valve signal |
| `DV_eletric` | binary | [0.0, 1.0] | 0 | 0 | Compressor outlet valve electrical signal |
| `Towers` | binary | [0.0, 1.0] | 0 | 0 | Active air-drying tower selector |
| `MPG` | binary | [0.0, 1.0] | 0 | 0 | Load startup signal below 8.2 bar |
| `LPS` | binary | [0.0, 1.0] | 0 | 0 | Low pressure switch below 7 bar |
| `Pressure_switch` | binary | [0.0, 1.0] | 0 | 0 | Air-drying towers discharge switch |
| `Oil_level` | binary | [0.0, 1.0] | 0 | 0 | Low oil level indicator |
| `Caudal_impulses` | binary | [0.0, 1.0] | 0 | 0 | Airflow pulse counter signal |

## Scope & Limitations
- **Single-Asset Limitation**: All 1,516,948 rows originate from one metro train Air Production Unit (APU) compressor observed Feb–Aug 2020. Models learned on this unit do not automatically generalize across fleet units or rail networks without recalibration.
- **Unlabeled Point Data**: Ground truth consists of 4 company-reported maintenance failure windows (`Air leak`, `High stress`), not point-by-point verified sensor fault labels.
- **Non-Operational Disclaimer**: Advisory diagnostic and replay simulator only; no train control or automated maintenance dispatch.
