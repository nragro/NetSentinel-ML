"""Hybrid LightGBM + IsolationForest inference engine with SHAP explanations.

Scores network flow DataFrames into a unified ``risk_score`` (0-100), runs
``shap.TreeExplainer`` on flagged alerts (``risk_score > 65`` by default) to
extract the top 3 human-readable contributing features, and persists alerts
plus rolling flow telemetry to SQLite (``data/netsentinel.db``).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.features import PROJECT_ROOT, load_feature_schema

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "netsentinel.db"
DEFAULT_CLASSES = ["Benign", "PortScan", "DDoS", "BruteForce"]

FEATURE_UNITS: dict[str, str] = {
    "flow_duration": "s",
    "min_iat": "s",
    "max_iat": "s",
    "mean_iat": "s",
    "bytes_per_second": " B/s",
    "mean_packet_size": " B",
    "std_packet_size": " B",
    "total_bytes": " B",
}


class AlertDatabase:
    """Thread-safe SQLite store for flagged alerts and rolling flow telemetry."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH, max_flow_events: int = 5_000) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_flow_events = int(max_flow_events)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    src_ip TEXT,
                    dst_ip TEXT,
                    src_port INTEGER,
                    dst_port INTEGER,
                    protocol TEXT,
                    predicted_label TEXT NOT NULL,
                    supervised_label TEXT NOT NULL,
                    attack_probability REAL NOT NULL,
                    anomaly_score REAL NOT NULL,
                    risk_score REAL NOT NULL,
                    shap_reasons_json TEXT NOT NULL,
                    shap_details_json TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    source_mode TEXT NOT NULL DEFAULT 'replay'
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_risk ON alerts(risk_score);
                CREATE INDEX IF NOT EXISTS idx_alerts_label ON alerts(predicted_label);

                CREATE TABLE IF NOT EXISTS flow_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    src_ip TEXT,
                    dst_ip TEXT,
                    dst_port INTEGER,
                    protocol TEXT,
                    predicted_label TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    attack_probability REAL NOT NULL,
                    anomaly_score REAL NOT NULL,
                    total_packets INTEGER,
                    total_bytes REAL,
                    source_mode TEXT NOT NULL DEFAULT 'replay'
                );

                CREATE TABLE IF NOT EXISTS runtime_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def record_batch(
        self,
        flow_events: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
        *,
        packets_delta: int = 0,
        source_mode: str = "replay",
    ) -> None:
        """Persist rolling flow events, flagged alerts, and aggregate counters."""
        with self._lock, self._connect() as conn:
            if flow_events:
                conn.executemany(
                    """
                    INSERT INTO flow_events (
                        timestamp, src_ip, dst_ip, dst_port, protocol,
                        predicted_label, risk_score, attack_probability,
                        anomaly_score, total_packets, total_bytes, source_mode
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            ev["timestamp"],
                            ev.get("src_ip", ""),
                            ev.get("dst_ip", ""),
                            int(ev.get("dst_port", 0) or 0),
                            str(ev.get("protocol", "")),
                            ev["predicted_label"],
                            float(ev["risk_score"]),
                            float(ev["attack_probability"]),
                            float(ev["anomaly_score"]),
                            int(ev.get("total_packets", 0) or 0),
                            float(ev.get("total_bytes", 0.0) or 0.0),
                            source_mode,
                        )
                        for ev in flow_events
                    ],
                )
                # Keep flow_events bounded so local SQLite stays lightweight.
                conn.execute(
                    """
                    DELETE FROM flow_events
                    WHERE id <= (
                        SELECT id FROM flow_events ORDER BY id DESC LIMIT 1 OFFSET ?
                    )
                    """,
                    (self.max_flow_events,),
                )

            if alerts:
                conn.executemany(
                    """
                    INSERT INTO alerts (
                        timestamp, src_ip, dst_ip, src_port, dst_port, protocol,
                        predicted_label, supervised_label, attack_probability,
                        anomaly_score, risk_score, shap_reasons_json,
                        shap_details_json, features_json, source_mode
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            al["timestamp"],
                            al.get("src_ip", ""),
                            al.get("dst_ip", ""),
                            int(al.get("src_port", 0) or 0),
                            int(al.get("dst_port", 0) or 0),
                            str(al.get("protocol", "")),
                            al["predicted_label"],
                            al["supervised_label"],
                            float(al["attack_probability"]),
                            float(al["anomaly_score"]),
                            float(al["risk_score"]),
                            json.dumps(al["shap_reasons"]),
                            json.dumps(al["shap_details"]),
                            json.dumps(al["features"]),
                            source_mode,
                        )
                        for al in alerts
                    ],
                )

            # Update cumulative counters.
            prev_flows = int(self._get_meta(conn, "total_flows", "0"))
            prev_pkts = int(self._get_meta(conn, "total_packets", "0"))
            computed_pkts = packets_delta or sum(int(ev.get("total_packets", 0) or 0) for ev in flow_events)
            self._set_meta(conn, "total_flows", str(prev_flows + len(flow_events)))
            self._set_meta(conn, "total_packets", str(prev_pkts + computed_pkts))
            self._set_meta(conn, "last_mode", source_mode)
            self._set_meta(conn, "last_updated", datetime.now(UTC).isoformat())

    def get_alerts(
        self,
        *,
        limit: int = 100,
        min_risk: float = 0.0,
        label: str | None = None,
        since_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query persisted alerts newest-first with optional filters."""
        clauses: list[str] = ["risk_score >= ?"]
        params: list[Any] = [float(min_risk)]

        if label and label.lower() != "all":
            clauses.append("predicted_label = ?")
            params.append(label)
        if since_id is not None:
            clauses.append("id > ?")
            params.append(int(since_id))

        where_sql = " AND ".join(clauses)
        params.append(max(1, min(int(limit), 1000)))

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM alerts WHERE {where_sql} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "id": row["id"],
                    "timestamp": row["timestamp"],
                    "src_ip": row["src_ip"],
                    "dst_ip": row["dst_ip"],
                    "src_port": row["src_port"],
                    "dst_port": row["dst_port"],
                    "protocol": row["protocol"],
                    "predicted_label": row["predicted_label"],
                    "supervised_label": row["supervised_label"],
                    "attack_probability": round(float(row["attack_probability"]), 4),
                    "anomaly_score": round(float(row["anomaly_score"]), 2),
                    "risk_score": round(float(row["risk_score"]), 2),
                    "shap_reasons": json.loads(row["shap_reasons_json"]),
                    "shap_details": json.loads(row["shap_details_json"]),
                    "features": json.loads(row["features_json"]),
                    "source_mode": row["source_mode"],
                }
            )
        return results

    def get_recent_events(self, limit: int = 300) -> list[dict[str, Any]]:
        """Return recent flow scoring events in chronological order for timeline charts."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM flow_events ORDER BY id DESC LIMIT ?",
                (max(1, min(int(limit), self.max_flow_events)),),
            ).fetchall()
        events = [dict(row) for row in reversed(rows)]
        return events

    def get_stats(self) -> dict[str, Any]:
        """Return aggregate alert/flow summary metrics stored in SQLite."""
        with self._lock, self._connect() as conn:
            total_alerts = int(conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0])
            avg_risk_row = conn.execute("SELECT AVG(risk_score), MAX(risk_score) FROM flow_events").fetchone()
            avg_risk = float(avg_risk_row[0]) if avg_risk_row[0] is not None else 0.0
            max_risk = float(avg_risk_row[1]) if avg_risk_row[1] is not None else 0.0

            label_rows = conn.execute(
                "SELECT predicted_label, COUNT(*) AS cnt FROM flow_events GROUP BY predicted_label"
            ).fetchall()
            alert_label_rows = conn.execute(
                "SELECT predicted_label, COUNT(*) AS cnt FROM alerts GROUP BY predicted_label"
            ).fetchall()

            total_flows = int(self._get_meta(conn, "total_flows", "0"))
            total_packets = int(self._get_meta(conn, "total_packets", "0"))
            last_mode = self._get_meta(conn, "last_mode", "idle")
            last_updated = self._get_meta(conn, "last_updated", "")

        return {
            "total_alerts": total_alerts,
            "total_flows": total_flows,
            "total_packets": total_packets,
            "avg_risk_score": round(avg_risk, 2),
            "peak_risk_score": round(max_risk, 2),
            "label_distribution": {row["predicted_label"]: int(row["cnt"]) for row in label_rows},
            "alert_distribution": {row["predicted_label"]: int(row["cnt"]) for row in alert_label_rows},
            "last_mode": last_mode,
            "last_updated": last_updated,
        }

    def clear(self) -> None:
        """Delete all alerts, flow events, and reset counters."""
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                DELETE FROM alerts;
                DELETE FROM flow_events;
                DELETE FROM runtime_meta;
                """
            )

    @staticmethod
    def _get_meta(conn: sqlite3.Connection, key: str, default: str) -> str:
        row = conn.execute("SELECT value FROM runtime_meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row is not None else default

    @staticmethod
    def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO runtime_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )


def _format_value(feature: str, value: float) -> str:
    """Format a feature value compactly with units for human-readable SHAP strings."""
    unit = FEATURE_UNITS.get(feature, "")
    if abs(value) >= 1000:
        return f"{value:,.0f}{unit}"
    if feature in {"min_iat", "max_iat", "mean_iat", "flow_duration"}:
        return f"{value:.4f}{unit}"
    if float(value).is_integer():
        return f"{int(value)}{unit}"
    return f"{value:.2f}{unit}"


def _extract_row_shap_vector(
    shap_values: Any,
    row_idx: int,
    class_idx: int,
    n_features: int,
) -> np.ndarray:
    """Handle SHAP output layouts across ``shap`` 0.44-0.54+ for binary/multiclass LightGBM."""
    if isinstance(shap_values, list):
        target_cls = min(class_idx, len(shap_values) - 1)
        vec = np.asarray(shap_values[target_cls][row_idx], dtype=np.float64)
        return vec[:n_features]

    arr = np.asarray(shap_values, dtype=np.float64)
    if arr.ndim == 3:
        target_cls = min(class_idx, arr.shape[2] - 1)
        return arr[row_idx, :n_features, target_cls]
    if arr.ndim == 2:
        return arr[row_idx, :n_features]
    return np.zeros(n_features, dtype=np.float64)


class ThreatDetector:
    """Hybrid supervised + unsupervised network threat detector with SHAP explanations."""

    def __init__(
        self,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        db_path: str | Path = DEFAULT_DB_PATH,
        risk_threshold: float = 65.0,
        supervised_weight: float = 0.70,
        anomaly_weight: float = 0.30,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.db = AlertDatabase(db_path=db_path)
        self.risk_threshold = float(risk_threshold)
        self.supervised_weight = float(supervised_weight)
        self.anomaly_weight = float(anomaly_weight)

        lgbm_path = self.models_dir / "lgbm_classifier.joblib"
        iso_path = self.models_dir / "iso_forest.joblib"
        schema_path = self.models_dir / "feature_columns.json"
        meta_path = self.models_dir / "model_metadata.json"

        if not lgbm_path.exists() or not iso_path.exists():
            raise FileNotFoundError(
                f"Trained models not found in {self.models_dir}. Run `python -m src.train` first."
            )

        self.feature_columns: list[str] = load_feature_schema(schema_path)
        self.lgbm_model = joblib.load(lgbm_path)
        self.iso_model = joblib.load(iso_path)

        self.metadata: dict[str, Any] = {}
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as fh:
                self.metadata = json.load(fh)

        self.classes: list[str] = list(self.metadata.get("classes", DEFAULT_CLASSES))
        self.benign_idx: int = self.classes.index("Benign") if "Benign" in self.classes else 0
        self.benign_medians: dict[str, float] = dict(self.metadata.get("benign_feature_medians", {}))
        self.iso_bounds: dict[str, float] = dict(self.metadata.get("iso_score_bounds", {}))

        # Optional local 10-minute baseline IsolationForest override.
        local_iso_path = self.models_dir / "local_iso_forest.joblib"
        local_base_path = self.models_dir / "local_baseline.json"
        self.local_iso_model = joblib.load(local_iso_path) if local_iso_path.exists() else None
        self.local_iso_bounds: dict[str, float] = {}
        if local_base_path.exists():
            try:
                with local_base_path.open("r", encoding="utf-8") as fh:
                    local_profile = json.load(fh)
                self.local_iso_bounds = dict(local_profile.get("iso_score_bounds", {}))
            except (OSError, json.JSONDecodeError, ValueError):
                self.local_iso_bounds = {}

        self._explainer: shap.TreeExplainer | None = None
        self._lock = threading.Lock()
        self.last_inference_ms: float = 0.0

    def _get_explainer(self) -> shap.TreeExplainer:
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.lgbm_model)
        return self._explainer

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        aligned = pd.DataFrame(index=df.index)
        for col in self.feature_columns:
            if col in df.columns:
                series = pd.to_numeric(df[col], errors="coerce")
            else:
                series = pd.Series(0.0, index=df.index, dtype=np.float64)
            aligned[col] = series.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float64)
        return aligned[self.feature_columns]

    def _scale_anomaly_scores(self, raw_scores: np.ndarray, bounds: dict[str, float] | None = None) -> np.ndarray:
        """Map IsolationForest decision_function scores (lower=more anomalous) to 0-100."""
        active_bounds = bounds or self.iso_bounds
        low = float(active_bounds.get("p01", -0.22))
        high = float(active_bounds.get("p95", 0.14))
        if high <= low + 1e-6:
            low, high = -0.25, 0.15
        norm = (high - raw_scores) / (high - low)
        return np.clip(norm * 100.0, 0.0, 100.0)

    def _explain_rows(
        self,
        X_flagged: pd.DataFrame,
        target_class_indices: list[int],
        top_k: int = 3,
    ) -> tuple[list[list[str]], list[list[dict[str, Any]]]]:
        """Compute top-k human-readable SHAP explanations for flagged flow rows."""
        if X_flagged.empty:
            return [], []

        explainer = self._get_explainer()
        raw_shap = explainer.shap_values(X_flagged)
        n_features = len(self.feature_columns)

        all_reasons: list[list[str]] = []
        all_details: list[list[dict[str, Any]]] = []

        for local_idx, class_idx in enumerate(target_class_indices):
            vec = _extract_row_shap_vector(raw_shap, local_idx, class_idx, n_features)
            row_vals = X_flagged.iloc[local_idx]
            # Rank primarily by positive push toward the attack class, falling back to |shap|.
            order = np.argsort(-(np.maximum(vec, 0.0) + 1e-6 * np.abs(vec)))
            if np.all(vec <= 0):
                order = np.argsort(-np.abs(vec))

            reasons: list[str] = []
            details: list[dict[str, Any]] = []
            for feat_idx in order[:top_k]:
                feat_name = self.feature_columns[int(feat_idx)]
                feat_val = float(row_vals[feat_name])
                shap_val = float(vec[int(feat_idx)])
                median = self.benign_medians.get(feat_name)
                if median is not None:
                    if feat_val > median:
                        direction = "high"
                    elif feat_val < median:
                        direction = "low"
                    else:
                        direction = "baseline"
                else:
                    direction = "high" if shap_val >= 0 else "low"

                val_str = _format_value(feat_name, feat_val)
                reasons.append(f"{direction} {feat_name} ({val_str}, {shap_val:+.2f})")
                details.append(
                    {
                        "feature": feat_name,
                        "value": round(feat_val, 6),
                        "shap_value": round(shap_val, 4),
                        "direction": direction,
                        "description": f"{direction} {feat_name}",
                    }
                )
            all_reasons.append(reasons)
            all_details.append(details)

        return all_reasons, all_details

    def score_flows(
        self,
        df: pd.DataFrame,
        *,
        metadata_df: pd.DataFrame | None = None,
        persist: bool = True,
        source_mode: str = "replay",
        risk_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Score a DataFrame of flows and return structured prediction dicts.

        Flows exceeding ``risk_threshold`` (default ``self.risk_threshold``, 65.0)
        receive top-3 SHAP explanations and are persisted to SQLite when
        ``persist=True``.
        """
        if df.empty:
            return []

        threshold = self.risk_threshold if risk_threshold is None else float(risk_threshold)
        t_start = time.perf_counter()

        with self._lock:
            X = self._prepare_features(df)
            proba = np.asarray(self.lgbm_model.predict_proba(X), dtype=np.float64)

            if proba.ndim == 1:
                proba = np.column_stack([1.0 - proba, proba])

            raw_iso = np.asarray(self.iso_model.decision_function(X), dtype=np.float64)
            anomaly_scores = self._scale_anomaly_scores(raw_iso)

            if self.local_iso_model is not None:
                local_raw = np.asarray(self.local_iso_model.decision_function(X), dtype=np.float64)
                local_anom = self._scale_anomaly_scores(local_raw, self.local_iso_bounds)
                anomaly_scores = 0.5 * anomaly_scores + 0.5 * local_anom

            pred_indices = np.argmax(proba, axis=1)
            benign_probs = proba[:, self.benign_idx]
            attack_probs = np.clip(1.0 - benign_probs, 0.0, 1.0)

            sup_scores = attack_probs * 100.0
            blended_risk = self.supervised_weight * sup_scores + self.anomaly_weight * anomaly_scores
            # Surface severe zero-day anomalies even when LightGBM predicts Benign.
            zero_day_boost = np.where(anomaly_scores >= 85.0, 0.80 * anomaly_scores, 0.0)
            risk_scores = np.clip(np.maximum(blended_risk, zero_day_boost), 0.0, 100.0)

            flagged_positions = [i for i, score in enumerate(risk_scores) if float(score) > threshold]
            target_class_indices: list[int] = []
            for pos in flagged_positions:
                cls_idx = int(pred_indices[pos])
                if cls_idx == self.benign_idx:
                    # Explain relative to the highest-probability attack class.
                    row_probs = proba[pos].copy()
                    row_probs[self.benign_idx] = -1.0
                    cls_idx = int(np.argmax(row_probs))
                target_class_indices.append(cls_idx)

            reasons_list, details_list = self._explain_rows(
                X.iloc[flagged_positions] if flagged_positions else X.iloc[0:0],
                target_class_indices,
            )

        shap_by_pos: dict[int, tuple[list[str], list[dict[str, Any]]]] = {
            pos: (r, d) for pos, r, d in zip(flagged_positions, reasons_list, details_list)
        }

        now_iso = datetime.now(UTC).isoformat()
        results: list[dict[str, Any]] = []
        alerts_to_persist: list[dict[str, Any]] = []

        meta_source = metadata_df if metadata_df is not None else df
        for i in range(len(X)):
            cls_idx = int(pred_indices[i])
            supervised_label = self.classes[cls_idx] if cls_idx < len(self.classes) else f"Class_{cls_idx}"
            risk = float(risk_scores[i])
            anom = float(anomaly_scores[i])
            atk_prob = float(attack_probs[i])

            # Tag pure IsolationForest spikes clearly for analysts.
            if supervised_label == "Benign" and risk > threshold:
                predicted_label = "Anomaly"
            else:
                predicted_label = supervised_label

            row_meta = meta_source.iloc[i] if i < len(meta_source) else None
            ts_val = now_iso
            src_ip = str(row_meta.get("src_ip", "")) if row_meta is not None and "src_ip" in meta_source.columns else ""
            dst_ip = str(row_meta.get("dst_ip", "")) if row_meta is not None and "dst_ip" in meta_source.columns else ""
            src_port = int(row_meta.get("src_port", 0) or 0) if row_meta is not None and "src_port" in meta_source.columns else 0
            dst_port = int(X.iloc[i]["dst_port"])
            protocol = str(row_meta.get("protocol", "TCP")) if row_meta is not None and "protocol" in meta_source.columns else "TCP"
            total_packets = (
                int(row_meta.get("total_packets", 0) or 0)
                if row_meta is not None and "total_packets" in meta_source.columns
                else int(X.iloc[i]["total_fwd_packets"] + X.iloc[i]["total_bwd_packets"])
            )
            total_bytes = float(X.iloc[i]["total_bytes"])

            reasons, details = shap_by_pos.get(i, ([], []))
            feature_dict = {col: round(float(X.iloc[i][col]), 6) for col in self.feature_columns}

            record: dict[str, Any] = {
                "timestamp": ts_val,
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "src_port": src_port,
                "dst_port": dst_port,
                "protocol": protocol,
                "predicted_label": predicted_label,
                "supervised_label": supervised_label,
                "attack_probability": round(atk_prob, 4),
                "anomaly_score": round(anom, 2),
                "risk_score": round(risk, 2),
                "flagged": bool(risk > threshold),
                "shap_reasons": reasons,
                "shap_details": details,
                "total_packets": total_packets,
                "total_bytes": total_bytes,
                "features": feature_dict,
                "source_mode": source_mode,
            }
            results.append(record)
            if record["flagged"]:
                alerts_to_persist.append(record)

        if persist and results:
            self.db.record_batch(
                flow_events=results,
                alerts=alerts_to_persist,
                source_mode=source_mode,
            )

        self.last_inference_ms = (time.perf_counter() - t_start) * 1000.0
        return results

    def score_flow_records(
        self,
        flows: list[dict[str, Any]],
        *,
        persist: bool = True,
        source_mode: str = "replay",
        risk_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Convenience wrapper to score raw flow dictionaries emitted by ``FlowAggregator``."""
        if not flows:
            return []
        meta_df = pd.DataFrame(flows)
        feat_df = meta_df.copy()
        for col in self.feature_columns:
            if col not in feat_df.columns:
                feat_df[col] = 0.0
        return self.score_flows(
            feat_df[self.feature_columns],
            metadata_df=meta_df,
            persist=persist,
            source_mode=source_mode,
            risk_threshold=risk_threshold,
        )
