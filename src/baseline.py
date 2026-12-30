"""Local network traffic calibration (default 10-minute baseline).

Collects normal local traffic flows on a Windows interface (or replays a clean
`.pcap` file), computes per-feature robust distribution statistics, and fits a
site-specific Isolation Forest baseline so NetSentinel-ML can reduce false
positives caused by legitimate local services (e.g., backups, gaming, LAN sync).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.capture import PacketEngine, list_windows_interfaces
from src.features import FEATURE_COLUMNS, PROJECT_ROOT, load_feature_schema

DEFAULT_BASELINE_PATH = PROJECT_ROOT / "models" / "local_baseline.json"
DEFAULT_LOCAL_ISO_PATH = PROJECT_ROOT / "models" / "local_iso_forest.joblib"


class BaselineCalibrator:
    """Builds and persists a local baseline profile of benign network traffic."""

    def __init__(
        self,
        schema_path: str | Path | None = None,
        contamination: float = 0.02,
        random_state: int = 42,
    ) -> None:
        self.feature_columns = load_feature_schema(schema_path) if schema_path else list(FEATURE_COLUMNS)
        self.contamination = float(contamination)
        self.random_state = int(random_state)
        self._flows: list[dict[str, Any]] = []

    def add_flows(self, flows: list[dict[str, Any]]) -> None:
        """Append flow dictionaries captured during calibration."""
        self._flows.extend(flows)

    def fit(self, df: pd.DataFrame | None = None) -> tuple[dict[str, Any], IsolationForest]:
        """Compute robust per-feature stats and fit a local IsolationForest."""
        if df is None:
            if not self._flows:
                raise ValueError("No calibration flows collected; run capture or provide a DataFrame.")
            df = pd.DataFrame(self._flows)

        aligned = df.copy()
        for col in self.feature_columns:
            if col not in aligned.columns:
                aligned[col] = 0.0
            aligned[col] = (
                pd.to_numeric(aligned[col], errors="coerce")
                .replace([np.inf, -np.inf], 0.0)
                .fillna(0.0)
            )
        X = aligned[self.feature_columns]
        if len(X) < 20:
            raise ValueError(f"Need at least 20 flows to fit a reliable baseline, got {len(X)}.")

        stats: dict[str, dict[str, float]] = {}
        for col in self.feature_columns:
            vals = X[col].to_numpy(dtype=np.float64)
            q25, q50, q75, q95, q99 = np.percentile(vals, [25, 50, 75, 95, 99])
            stats[col] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=0)),
                "median": float(q50),
                "iqr": float(q75 - q25),
                "p95": float(q95),
                "p99": float(q99),
            }

        iso_model = IsolationForest(
            n_estimators=120,
            contamination=self.contamination,
            n_jobs=-1,
            random_state=self.random_state,
        )
        iso_model.fit(X)
        scores = iso_model.decision_function(X)
        p01, p05, p50, p95, p99 = np.percentile(scores, [1, 5, 50, 95, 99])

        profile = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "sample_count": int(len(X)),
            "feature_columns": self.feature_columns,
            "feature_stats": stats,
            "iso_score_bounds": {
                "p01": float(p01),
                "p05": float(p05),
                "p50": float(p50),
                "p95": float(p95),
                "p99": float(p99),
                "min": float(scores.min()),
                "max": float(scores.max()),
            },
        }
        return profile, iso_model

    def save(
        self,
        profile: dict[str, Any],
        iso_model: IsolationForest,
        profile_path: str | Path = DEFAULT_BASELINE_PATH,
        model_path: str | Path = DEFAULT_LOCAL_ISO_PATH,
    ) -> tuple[Path, Path]:
        """Persist calibration statistics JSON and local IsolationForest model."""
        p_path = Path(profile_path)
        m_path = Path(model_path)
        p_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.parent.mkdir(parents=True, exist_ok=True)

        with p_path.open("w", encoding="utf-8") as fh:
            json.dump(profile, fh, indent=2)
        joblib.dump(iso_model, m_path)
        return p_path, m_path


def load_baseline_profile(path: str | Path = DEFAULT_BASELINE_PATH) -> dict[str, Any] | None:
    """Load saved local baseline statistics if available."""
    profile_path = Path(path)
    if not profile_path.exists():
        return None
    with profile_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def run_calibration(
    *,
    interface: str | None = None,
    pcap_path: str | Path | None = None,
    duration_seconds: float = 600.0,
    window_seconds: float = 5.0,
    profile_path: str | Path = DEFAULT_BASELINE_PATH,
    model_path: str | Path = DEFAULT_LOCAL_ISO_PATH,
) -> tuple[Path, Path, dict[str, Any]]:
    """Run live 10-minute (default) or PCAP-based local traffic calibration."""
    calibrator = BaselineCalibrator()
    engine = PacketEngine(window_seconds=window_seconds)

    def _on_flows(flows: list[dict[str, Any]]) -> None:
        calibrator.add_flows(flows)

    if pcap_path is not None:
        print(f"[baseline] Calibrating from PCAP: {pcap_path}")
        engine.replay_pcap(pcap_path, _on_flows)
    else:
        if not interface:
            ifaces = list_windows_interfaces()
            if not ifaces:
                raise RuntimeError("No network interfaces found. Pass --pcap or specify --interface.")
            interface = ifaces[0]["name"]
        stop_event = threading.Event()
        timer = threading.Timer(duration_seconds, stop_event.set)
        timer.daemon = True
        print(f"[baseline] Capturing benign baseline on '{interface}' for {duration_seconds:.0f}s ...")
        start = time.monotonic()
        timer.start()
        try:
            engine.live_capture(interface=interface, callback=_on_flows, stop_event=stop_event)
        finally:
            timer.cancel()
        elapsed = time.monotonic() - start
        print(f"[baseline] Captured {len(calibrator._flows)} flows in {elapsed:.1f}s.")

    profile, iso_model = calibrator.fit()
    p_path, m_path = calibrator.save(profile, iso_model, profile_path=profile_path, model_path=model_path)
    print(f"[baseline] Saved profile -> {p_path}")
    print(f"[baseline] Saved local IsolationForest -> {m_path}")
    return p_path, m_path, profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate NetSentinel-ML to local benign traffic.")
    parser.add_argument("--interface", type=str, default=None, help="Network interface name for live capture.")
    parser.add_argument("--pcap", type=str, default=None, help="Optional benign .pcap file instead of live sniff.")
    parser.add_argument("--duration", type=float, default=600.0, help="Live capture duration in seconds (default: 600).")
    parser.add_argument("--window", type=float, default=5.0, help="Flow aggregation window in seconds.")
    args = parser.parse_args()

    run_calibration(
        interface=args.interface,
        pcap_path=args.pcap,
        duration_seconds=args.duration,
        window_seconds=args.window,
    )


if __name__ == "__main__":
    main()
