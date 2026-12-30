"""Anomaly detectors (Robust Z-Score, Isolation Forest, Temporal Autoencoder) and bundle persistence."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest

from source.metrosense.config import MetroSenseConfig
from source.metrosense.features import RobustChannelScaler, extract_window_summary_features


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ConvTemporalAutoencoder(nn.Module):
    """Compact 1D-CNN temporal sequence autoencoder for multivariate sensor windows."""

    def __init__(self, n_channels: int, hidden_dim: int = 24, latent_dim: int = 8) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AvgPool1d(kernel_size=2),
            nn.Conv1d(hidden_dim, latent_dim, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv1d(latent_dim, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, n_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, W, C) -> Conv1d expects (B, C, W)
        xt = x.transpose(1, 2)
        z = self.encoder(xt)
        out = self.decoder(z)
        if out.shape[-1] != xt.shape[-1]:
            out = out[..., : xt.shape[-1]]
        return out.transpose(1, 2)


class RobustRollingZScoreDetector:
    """Baseline detector: clipped RMS of train-normalized sensor z-scores over a window."""

    name = "zscore"

    def __init__(self, clip_z: float = 20.0) -> None:
        self.clip_z = float(clip_z)
        self.threshold: float = 0.0

    def fit(self, windows_norm: np.ndarray, seed: int = 42) -> RobustRollingZScoreDetector:
        return self

    def score_windows(self, windows_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        clipped = np.clip(np.abs(windows_norm), 0.0, self.clip_z)
        per_sensor = np.sqrt(np.mean(clipped * clipped, axis=1))
        scores = np.sqrt(np.mean(per_sensor * per_sensor, axis=1))
        return scores.astype(np.float64), per_sensor.astype(np.float64)


class IsolationForestDetector:
    """Tabular window-feature Isolation Forest trained strictly on normal month windows."""

    name = "isolation_forest"

    def __init__(self, n_estimators: int = 150, contamination: float = 0.005, max_samples: int = 4096) -> None:
        self.n_estimators = int(n_estimators)
        self.contamination = float(contamination)
        self.max_samples = int(max_samples)
        self.model: IsolationForest | None = None
        self.threshold: float = 0.0

    def fit(self, windows_norm: np.ndarray, seed: int = 42) -> IsolationForestDetector:
        feats = extract_window_summary_features(windows_norm)
        max_samp = min(self.max_samples, len(feats))
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=max_samp,
            random_state=seed,
            n_jobs=-1,
        )
        self.model.fit(feats)
        return self

    def score_windows(self, windows_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("IsolationForestDetector is not fitted")
        feats = extract_window_summary_features(windows_norm)
        # decision_function: higher = more normal; negate and shift so higher = more anomalous
        raw_df = self.model.decision_function(feats)
        scores = (0.5 - raw_df).astype(np.float64)
        # Per-sensor explanation via normalized deviation magnitude in the same window
        clipped = np.clip(np.abs(windows_norm), 0.0, 20.0)
        per_sensor = np.sqrt(np.mean(clipped * clipped, axis=1)).astype(np.float64)
        return scores, per_sensor


class TemporalAutoencoderDetector:
    """PyTorch 1D-CNN temporal autoencoder trained on normal windows with MSE attribution."""

    name = "autoencoder"

    def __init__(
        self,
        n_channels: int,
        hidden_dim: int = 24,
        latent_dim: int = 8,
        epochs: int = 12,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        clip_input: float = 15.0,
    ) -> None:
        self.n_channels = int(n_channels)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.clip_input = float(clip_input)
        self.net = ConvTemporalAutoencoder(self.n_channels, self.hidden_dim, self.latent_dim)
        self.threshold: float = 0.0
        self.train_losses: list[float] = []
        self.training_seconds: float = 0.0

    def fit(self, windows_norm: np.ndarray, seed: int = 42) -> TemporalAutoencoderDetector:
        import time

        set_deterministic_seed(seed)
        t0 = time.perf_counter()
        x_np = np.clip(windows_norm, -self.clip_input, self.clip_input).astype(np.float32)
        tensor_x = torch.from_numpy(x_np)
        ds = torch.utils.data.TensorDataset(tensor_x)
        gen = torch.Generator().manual_seed(seed)
        loader = torch.utils.data.DataLoader(ds, batch_size=self.batch_size, shuffle=True, generator=gen)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()
        self.net.train()
        self.train_losses = []
        for _ in range(self.epochs):
            epoch_loss = 0.0
            n_batches = 0
            for (batch,) in loader:
                opt.zero_grad()
                recon = self.net(batch)
                loss = loss_fn(recon, batch)
                loss.backward()
                opt.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            self.train_losses.append(round(epoch_loss / max(n_batches, 1), 6))
        self.net.eval()
        self.training_seconds = round(time.perf_counter() - t0, 3)
        return self

    def score_windows(self, windows_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.net.eval()
        x_np = np.clip(windows_norm, -self.clip_input, self.clip_input).astype(np.float32)
        n = x_np.shape[0]
        if n == 0:
            return np.empty((0,), dtype=np.float64), np.empty((0, self.n_channels), dtype=np.float64)
        scores_parts = []
        per_sensor_parts = []
        chunk_size = 512
        with torch.no_grad():
            for i in range(0, n, chunk_size):
                bx = torch.from_numpy(x_np[i : i + chunk_size])
                recon = self.net(bx)
                sq_err = (bx - recon) ** 2
                ch_mse = sq_err.mean(dim=1).numpy()
                w_mse = ch_mse.mean(axis=1)
                scores_parts.append(w_mse)
                per_sensor_parts.append(ch_mse)
        return np.concatenate(scores_parts).astype(np.float64), np.concatenate(per_sensor_parts).astype(np.float64)


class MetroModelBundle:
    """Container holding train-only scaler, all three calibrated detectors, and metadata."""

    def __init__(
        self,
        scaler: RobustChannelScaler,
        detectors: dict[str, Any],
        sensor_names: list[str],
        metadata: dict[str, Any],
    ) -> None:
        self.scaler = scaler
        self.detectors = detectors
        self.sensor_names = sensor_names
        self.metadata = metadata

    def save(self, checkpoint_dir: str | Path) -> Path:
        out = Path(checkpoint_dir)
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "sensor_names": self.sensor_names,
            "scaler": self.scaler.to_dict(),
            "thresholds": {k: float(v.threshold) for k, v in self.detectors.items()},
            "metadata": self.metadata,
        }
        (out / "bundle_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if "zscore" in self.detectors:
            z = self.detectors["zscore"]
            (out / "zscore.json").write_text(
                json.dumps({"clip_z": z.clip_z, "threshold": z.threshold}, indent=2), encoding="utf-8"
            )
        if "isolation_forest" in self.detectors:
            joblib.dump(self.detectors["isolation_forest"], out / "isolation_forest.joblib")
        if "autoencoder" in self.detectors:
            ae: TemporalAutoencoderDetector = self.detectors["autoencoder"]
            torch.save(
                {
                    "state_dict": ae.net.state_dict(),
                    "n_channels": ae.n_channels,
                    "hidden_dim": ae.hidden_dim,
                    "latent_dim": ae.latent_dim,
                    "epochs": ae.epochs,
                    "batch_size": ae.batch_size,
                    "learning_rate": ae.learning_rate,
                    "clip_input": ae.clip_input,
                    "threshold": ae.threshold,
                    "train_losses": ae.train_losses,
                    "training_seconds": ae.training_seconds,
                },
                out / "autoencoder.pt",
            )
        return out

    @classmethod
    def load(cls, checkpoint_dir: str | Path) -> MetroModelBundle:
        root = Path(checkpoint_dir)
        meta = json.loads((root / "bundle_meta.json").read_text(encoding="utf-8"))
        scaler = RobustChannelScaler.from_dict(meta["scaler"])
        detectors: dict[str, Any] = {}

        if (root / "zscore.json").exists():
            zd = json.loads((root / "zscore.json").read_text(encoding="utf-8"))
            z = RobustRollingZScoreDetector(clip_z=zd["clip_z"])
            z.threshold = float(zd["threshold"])
            detectors["zscore"] = z

        if (root / "isolation_forest.joblib").exists():
            detectors["isolation_forest"] = joblib.load(root / "isolation_forest.joblib")

        if (root / "autoencoder.pt").exists():
            ckpt = torch.load(root / "autoencoder.pt", map_location="cpu", weights_only=False)
            ae = TemporalAutoencoderDetector(
                n_channels=ckpt["n_channels"],
                hidden_dim=ckpt["hidden_dim"],
                latent_dim=ckpt["latent_dim"],
                epochs=ckpt["epochs"],
                batch_size=ckpt["batch_size"],
                learning_rate=ckpt["learning_rate"],
                clip_input=ckpt["clip_input"],
            )
            ae.net.load_state_dict(ckpt["state_dict"])
            ae.net.eval()
            ae.threshold = float(ckpt["threshold"])
            ae.train_losses = list(ckpt.get("train_losses", []))
            ae.training_seconds = float(ckpt.get("training_seconds", 0.0))
            detectors["autoencoder"] = ae

        return cls(
            scaler=scaler,
            detectors=detectors,
            sensor_names=meta["sensor_names"],
            metadata=meta.get("metadata", {}),
        )


def train_and_calibrate_models(
    train_windows_raw: np.ndarray,
    calib_windows_raw: np.ndarray,
    config: MetroSenseConfig,
) -> MetroModelBundle:
    """Fit scaler and all 3 models strictly on train_windows_raw; calibrate thresholds on calib_windows_raw."""
    set_deterministic_seed(config.seed)
    digital_set = {s.name for s in config.sensors.digital}
    digital_indices = [i for i, name in enumerate(config.sensors.all_names) if name in digital_set]
    scaler = RobustChannelScaler(scale_floor=0.25, digital_indices=digital_indices).fit(train_windows_raw)
    train_norm = scaler.transform(train_windows_raw)
    calib_norm = scaler.transform(calib_windows_raw)

    z_cfg = config.models.get("zscore", {})
    if_cfg = config.models.get("isolation_forest", {})
    ae_cfg = config.models.get("autoencoder", {})

    detectors: dict[str, Any] = {
        "zscore": RobustRollingZScoreDetector(clip_z=float(z_cfg.get("clip_z", 20.0))).fit(
            train_norm, seed=config.seed
        ),
        "isolation_forest": IsolationForestDetector(
            n_estimators=int(if_cfg.get("n_estimators", 150)),
            contamination=float(if_cfg.get("contamination", 0.005)),
            max_samples=int(if_cfg.get("max_samples", 4096)),
        ).fit(train_norm, seed=config.seed),
        "autoencoder": TemporalAutoencoderDetector(
            n_channels=train_norm.shape[-1],
            hidden_dim=int(ae_cfg.get("hidden_dim", 24)),
            latent_dim=int(ae_cfg.get("latent_dim", 8)),
            epochs=int(ae_cfg.get("epochs", 12)),
            batch_size=int(ae_cfg.get("batch_size", 128)),
            learning_rate=float(ae_cfg.get("learning_rate", 1e-3)),
        ).fit(train_norm, seed=config.seed),
    }

    q = float(config.decision.calibration_quantile)
    calib_stats: dict[str, Any] = {}
    for name, det in detectors.items():
        c_scores, _ = det.score_windows(calib_norm)
        det.threshold = float(np.quantile(c_scores, q))
        calib_stats[name] = {
            "calib_p50": round(float(np.percentile(c_scores, 50)), 6),
            "calib_p95": round(float(np.percentile(c_scores, 95)), 6),
            "calib_p99": round(float(np.percentile(c_scores, 99)), 6),
            "frozen_threshold": round(det.threshold, 6),
            "calib_exceedance_rate": round(float(np.mean(c_scores >= det.threshold)), 6),
        }

    metadata = {
        "seed": config.seed,
        "train_window_count": int(train_windows_raw.shape[0]),
        "calib_window_count": int(calib_windows_raw.shape[0]),
        "window_size": config.windowing.window_size,
        "stride": config.windowing.stride,
        "calibration_quantile": q,
        "calibration_stats": calib_stats,
        "autoencoder_train_losses": detectors["autoencoder"].train_losses,
        "autoencoder_training_seconds": detectors["autoencoder"].training_seconds,
    }

    return MetroModelBundle(
        scaler=scaler,
        detectors=detectors,
        sensor_names=config.sensors.all_names,
        metadata=metadata,
    )
