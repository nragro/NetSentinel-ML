"""Model training, evaluation, and SHAP summary export for NetSentinel-ML.

Trains:
1. A CPU-optimized LightGBM multi-class classifier (``Benign``, ``PortScan``,
   ``DDoS``, ``BruteForce``).
2. A scikit-learn ``IsolationForest`` trained exclusively on ``Benign`` traffic
   for zero-day anomaly detection.

If no CSV dataset is present in ``data/raw/``, a realistic synthetic network
flow dataset is generated automatically so the script always runs out of the box.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.features import FEATURE_COLUMNS, PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

CLASSES: list[str] = ["Benign", "PortScan", "DDoS", "BruteForce"]

# Column aliases from CIC-IDS2017 (lowercased, stripped) -> NetSentinel schema.
CIC_COLUMN_MAP: dict[str, str] = {
    "flow duration": "flow_duration",
    "total fwd packets": "total_fwd_packets",
    "total backward packets": "total_bwd_packets",
    "total bwd packets": "total_bwd_packets",
    "total length of fwd packets": "_fwd_bytes",
    "total length of bwd packets": "_bwd_bytes",
    "packet length mean": "mean_packet_size",
    "packet length std": "std_packet_size",
    "flow iat min": "min_iat",
    "flow iat max": "max_iat",
    "flow iat mean": "mean_iat",
    "syn flag count": "syn_flag_count",
    "ack flag count": "ack_flag_count",
    "rst flag count": "rst_flag_count",
    "destination port": "dst_port",
    "dst port": "dst_port",
    "flow bytes/s": "bytes_per_second",
    "bytes/s": "bytes_per_second",
}


def _normalize_label(raw_label: Any) -> str | None:
    """Map raw CIC-IDS2017 / UNSW-NB15 / custom labels into NetSentinel's 4 classes."""
    text = str(raw_label).strip().lower()
    if not text or text == "nan":
        return None
    if text in {"benign", "normal", "0"}:
        return "Benign"
    if "portscan" in text or "port scan" in text or "recon" in text:
        return "PortScan"
    if "ddos" in text or "dos" in text or "flood" in text:
        return "DDoS"
    if "brute" in text or "patator" in text or "ssh" in text or "ftp" in text:
        return "BruteForce"
    return None


def _clean_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce exact column ordering and replace inf/NaN with safe numeric values."""
    out = pd.DataFrame(index=df.index)
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce")
        else:
            series = pd.Series(0.0, index=df.index, dtype=np.float64)
        out[col] = series.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float64)
    return out[FEATURE_COLUMNS]


def load_csv_dataset(raw_dir: Path = RAW_DATA_DIR, max_rows: int = 200_000) -> tuple[pd.DataFrame, pd.Series, str] | None:
    """Attempt to load CIC-IDS2017 or schema-compatible CSVs from ``data/raw/``."""
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        return None

    frames: list[pd.DataFrame] = []
    labels: list[pd.Series] = []
    loaded_names: list[str] = []

    for csv_path in csv_files:
        try:
            raw_df = pd.read_csv(csv_path, low_memory=False)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as exc:
            print(f"[train] Skipping unreadable CSV {csv_path.name}: {exc}")
            continue

        raw_df.columns = [str(c).strip() for c in raw_df.columns]
        lower_cols = {c.lower(): c for c in raw_df.columns}

        label_col = lower_cols.get("label") or lower_cols.get("attack_cat") or lower_cols.get("target")
        if label_col is None:
            print(f"[train] Skipping {csv_path.name}: no 'Label' column found.")
            continue

        mapped = pd.DataFrame(index=raw_df.index)
        is_cic_microseconds = "flow duration" in lower_cols and "total fwd packets" in lower_cols

        # Copy native NetSentinel schema columns directly when present.
        for col in FEATURE_COLUMNS:
            if col in raw_df.columns:
                mapped[col] = pd.to_numeric(raw_df[col], errors="coerce")

        # Map CIC-IDS2017 columns if missing.
        for alias, target in CIC_COLUMN_MAP.items():
            if alias in lower_cols and target not in mapped.columns:
                mapped[target] = pd.to_numeric(raw_df[lower_cols[alias]], errors="coerce")

        if "total_bytes" not in mapped.columns:
            fwd_b = mapped.pop("_fwd_bytes") if "_fwd_bytes" in mapped.columns else 0.0
            bwd_b = mapped.pop("_bwd_bytes") if "_bwd_bytes" in mapped.columns else 0.0
            mapped["total_bytes"] = pd.to_numeric(fwd_b, errors="coerce").fillna(0.0) + pd.to_numeric(
                bwd_b, errors="coerce"
            ).fillna(0.0)
        else:
            mapped = mapped.drop(columns=["_fwd_bytes", "_bwd_bytes"], errors="ignore")

        # CIC-IDS2017 reports durations and IATs in microseconds; convert to seconds.
        if is_cic_microseconds:
            for time_col in ("flow_duration", "min_iat", "max_iat", "mean_iat"):
                if time_col in mapped.columns:
                    mapped[time_col] = mapped[time_col] / 1_000_000.0

        y_mapped = raw_df[label_col].map(_normalize_label)
        valid_mask = y_mapped.notna()
        if not valid_mask.any():
            continue

        X_clean = _clean_feature_frame(mapped.loc[valid_mask])
        frames.append(X_clean)
        labels.append(y_mapped.loc[valid_mask].astype(str))
        loaded_names.append(csv_path.name)

    if not frames:
        return None

    X = pd.concat(frames, ignore_index=True)
    y = pd.concat(labels, ignore_index=True)

    if len(X) > max_rows:
        X, _, y, _ = train_test_split(X, y, train_size=max_rows, stratify=y, random_state=42)
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)

    source_desc = f"CSV ({', '.join(loaded_names)})"
    return X, y, source_desc


def generate_synthetic_dataset(n_samples: int = 12_000, seed: int = 42) -> tuple[pd.DataFrame, pd.Series, str]:
    """Generate a realistic synthetic network flow dataset across 4 traffic classes."""
    rng = np.random.default_rng(seed)

    counts = {
        "Benign": int(n_samples * 0.60),
        "PortScan": int(n_samples * 0.15),
        "DDoS": int(n_samples * 0.15),
    }
    counts["BruteForce"] = n_samples - sum(counts.values())

    chunks: list[pd.DataFrame] = []
    labels: list[str] = []

    def _build_bytes_per_sec(total_bytes: np.ndarray, duration: np.ndarray) -> np.ndarray:
        return np.minimum(total_bytes / np.maximum(duration, 1e-4), 1e9)

    # 1. Benign traffic (mix of web/HTTPS, DNS, API, SSH admin)
    n = counts["Benign"]
    b_duration = rng.uniform(0.15, 5.0, size=n)
    b_fwd = rng.integers(2, 42, size=n)
    b_bwd = np.maximum(1, (b_fwd * rng.uniform(0.6, 1.8, size=n)).astype(int))
    b_mean_size = rng.normal(loc=540.0, scale=260.0, size=n).clip(60.0, 1460.0)
    b_std_size = (b_mean_size * rng.uniform(0.15, 0.55, size=n)).clip(0.0, 620.0)
    b_total_bytes = ((b_fwd + b_bwd) * b_mean_size).astype(np.float64)
    b_mean_iat = (b_duration / np.maximum(b_fwd + b_bwd - 1, 1)).clip(0.015, 2.5)
    b_min_iat = (b_mean_iat * rng.uniform(0.1, 0.55, size=n)).clip(0.001, 1.0)
    b_max_iat = (b_mean_iat * rng.uniform(1.4, 3.8, size=n)).clip(b_min_iat, 4.9)
    b_syn = rng.choice([0, 1, 2], size=n, p=[0.40, 0.52, 0.08])
    b_ack = np.maximum(0, b_fwd + b_bwd - rng.integers(0, 3, size=n))
    b_rst = rng.choice([0, 1], size=n, p=[0.93, 0.07])
    b_port = rng.choice([443, 80, 53, 8080, 8443, 123, 5228], size=n, p=[0.42, 0.22, 0.18, 0.06, 0.05, 0.04, 0.03])
    chunks.append(
        pd.DataFrame(
            {
                "flow_duration": b_duration,
                "total_fwd_packets": b_fwd,
                "total_bwd_packets": b_bwd,
                "total_bytes": b_total_bytes,
                "mean_packet_size": b_mean_size,
                "std_packet_size": b_std_size,
                "min_iat": b_min_iat,
                "max_iat": b_max_iat,
                "mean_iat": b_mean_iat,
                "syn_flag_count": b_syn,
                "ack_flag_count": b_ack,
                "rst_flag_count": b_rst,
                "dst_port": b_port,
                "bytes_per_second": _build_bytes_per_sec(b_total_bytes, b_duration),
            }
        )
    )
    labels.extend(["Benign"] * n)

    # 2. PortScan traffic (small SYN probes, high RST, minimal payload, rapid IAT)
    n = counts["PortScan"]
    p_fwd = rng.integers(2, 28, size=n)
    p_bwd = rng.integers(0, 7, size=n)
    p_mean_size = rng.normal(loc=58.0, scale=10.0, size=n).clip(40.0, 96.0)
    p_std_size = rng.uniform(0.0, 14.0, size=n)
    p_total_bytes = ((p_fwd + p_bwd) * p_mean_size).astype(np.float64)
    p_mean_iat = rng.uniform(0.0008, 0.045, size=n)
    p_duration = np.maximum(0.002, (p_fwd + p_bwd - 1) * p_mean_iat * rng.uniform(0.85, 1.25, size=n))
    p_min_iat = (p_mean_iat * rng.uniform(0.05, 0.45, size=n)).clip(0.0001, 0.03)
    p_max_iat = (p_mean_iat * rng.uniform(1.1, 2.8, size=n)).clip(p_min_iat, 0.4)
    p_syn = np.maximum(1, (p_fwd * rng.uniform(0.7, 1.0, size=n)).astype(int))
    p_ack = rng.integers(0, 4, size=n)
    p_rst = rng.integers(0, np.maximum(2, p_bwd + 3), size=n)
    p_port = rng.choice(
        [21, 22, 23, 25, 80, 135, 139, 443, 445, 1433, 3306, 3389, 5432, 8080],
        size=n,
    )
    chunks.append(
        pd.DataFrame(
            {
                "flow_duration": p_duration,
                "total_fwd_packets": p_fwd,
                "total_bwd_packets": p_bwd,
                "total_bytes": p_total_bytes,
                "mean_packet_size": p_mean_size,
                "std_packet_size": p_std_size,
                "min_iat": p_min_iat,
                "max_iat": p_max_iat,
                "mean_iat": p_mean_iat,
                "syn_flag_count": p_syn,
                "ack_flag_count": p_ack,
                "rst_flag_count": p_rst,
                "dst_port": p_port,
                "bytes_per_second": _build_bytes_per_sec(p_total_bytes, p_duration),
            }
        )
    )
    labels.extend(["PortScan"] * n)

    # 3. DDoS traffic (massive packet bursts, ultra-low IAT, extreme bytes/sec)
    n = counts["DDoS"]
    d_fwd = rng.integers(60, 1200, size=n)
    d_bwd = rng.integers(0, 12, size=n)
    d_mean_size = rng.normal(loc=290.0, scale=170.0, size=n).clip(54.0, 1200.0)
    d_std_size = rng.uniform(0.0, 65.0, size=n)
    d_total_bytes = ((d_fwd + d_bwd) * d_mean_size).astype(np.float64)
    d_mean_iat = rng.uniform(0.0001, 0.008, size=n)
    d_duration = np.maximum(0.01, (d_fwd + d_bwd - 1) * d_mean_iat * rng.uniform(0.9, 1.3, size=n)).clip(0.01, 5.0)
    d_min_iat = (d_mean_iat * rng.uniform(0.05, 0.4, size=n)).clip(0.00005, 0.004)
    d_max_iat = (d_mean_iat * rng.uniform(1.2, 3.2, size=n)).clip(d_min_iat, 0.08)
    d_syn = np.where(rng.random(n) < 0.72, (d_fwd * rng.uniform(0.8, 1.0, size=n)).astype(int), rng.integers(0, 5, size=n))
    d_ack = np.where(d_syn > 10, rng.integers(0, 8, size=n), (d_fwd * rng.uniform(0.6, 1.0, size=n)).astype(int))
    d_rst = rng.integers(0, 4, size=n)
    d_port = rng.choice([80, 443, 53, 8080, 22], size=n, p=[0.42, 0.30, 0.16, 0.08, 0.04])
    chunks.append(
        pd.DataFrame(
            {
                "flow_duration": d_duration,
                "total_fwd_packets": d_fwd,
                "total_bwd_packets": d_bwd,
                "total_bytes": d_total_bytes,
                "mean_packet_size": d_mean_size,
                "std_packet_size": d_std_size,
                "min_iat": d_min_iat,
                "max_iat": d_max_iat,
                "mean_iat": d_mean_iat,
                "syn_flag_count": d_syn,
                "ack_flag_count": d_ack,
                "rst_flag_count": d_rst,
                "dst_port": d_port,
                "bytes_per_second": _build_bytes_per_sec(d_total_bytes, d_duration),
            }
        )
    )
    labels.extend(["DDoS"] * n)

    # 4. BruteForce traffic (repeated auth flows, balanced fwd/bwd, rhythmic IAT, RST)
    n = counts["BruteForce"]
    f_fwd = rng.integers(10, 52, size=n)
    f_bwd = np.maximum(6, (f_fwd * rng.uniform(0.65, 1.15, size=n)).astype(int))
    f_mean_size = rng.normal(loc=145.0, scale=35.0, size=n).clip(72.0, 280.0)
    f_std_size = rng.uniform(18.0, 75.0, size=n)
    f_total_bytes = ((f_fwd + f_bwd) * f_mean_size).astype(np.float64)
    f_mean_iat = rng.uniform(0.015, 0.09, size=n)
    f_duration = np.maximum(0.25, (f_fwd + f_bwd - 1) * f_mean_iat * rng.uniform(0.9, 1.2, size=n)).clip(0.25, 5.0)
    f_min_iat = (f_mean_iat * rng.uniform(0.15, 0.55, size=n)).clip(0.002, 0.05)
    f_max_iat = (f_mean_iat * rng.uniform(1.2, 2.5, size=n)).clip(f_min_iat, 0.5)
    f_syn = rng.integers(1, 5, size=n)
    f_ack = np.maximum(8, f_fwd + f_bwd - rng.integers(1, 4, size=n))
    f_rst = rng.integers(1, 6, size=n)
    f_port = rng.choice([22, 3389, 21, 445, 23, 8080], size=n, p=[0.42, 0.22, 0.14, 0.09, 0.07, 0.06])
    chunks.append(
        pd.DataFrame(
            {
                "flow_duration": f_duration,
                "total_fwd_packets": f_fwd,
                "total_bwd_packets": f_bwd,
                "total_bytes": f_total_bytes,
                "mean_packet_size": f_mean_size,
                "std_packet_size": f_std_size,
                "min_iat": f_min_iat,
                "max_iat": f_max_iat,
                "mean_iat": f_mean_iat,
                "syn_flag_count": f_syn,
                "ack_flag_count": f_ack,
                "rst_flag_count": f_rst,
                "dst_port": f_port,
                "bytes_per_second": _build_bytes_per_sec(f_total_bytes, f_duration),
            }
        )
    )
    labels.extend(["BruteForce"] * n)

    X = pd.concat(chunks, ignore_index=True)
    y = pd.Series(labels, name="label")

    # Add realistic jitter/noise so classifiers learn robust decision boundaries.
    overlap_idx = rng.choice(len(X), size=max(1, int(0.015 * len(X))), replace=False)
    for col in ("mean_packet_size", "mean_iat", "bytes_per_second", "flow_duration"):
        X.loc[overlap_idx, col] = X.loc[overlap_idx, col] * rng.uniform(0.5, 1.8, size=len(overlap_idx))

    # Shuffle deterministically.
    perm = rng.permutation(len(X))
    X = _clean_feature_frame(X.iloc[perm].reset_index(drop=True))
    y = y.iloc[perm].reset_index(drop=True)
    return X, y, f"Synthetic fallback ({n_samples} flows)"


def _compute_shap_summary(
    model: LGBMClassifier,
    X_sample: pd.DataFrame,
    classes: list[str],
) -> dict[str, Any]:
    """Compute mean absolute SHAP feature importance across classes."""
    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_sample)
    n_features = X_sample.shape[1]

    per_class: dict[str, dict[str, float]] = {}
    global_imp = np.zeros(n_features, dtype=np.float64)

    if isinstance(raw_shap, list):
        for idx, cls_name in enumerate(classes):
            mat = np.asarray(raw_shap[idx], dtype=np.float64)
            mean_abs = np.abs(mat).mean(axis=0)
            per_class[cls_name] = {
                feat: round(float(val), 5) for feat, val in zip(FEATURE_COLUMNS, mean_abs)
            }
            global_imp += mean_abs / max(len(classes), 1)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
        if arr.ndim == 3:
            for idx, cls_name in enumerate(classes):
                mean_abs = np.abs(arr[:, :, idx]).mean(axis=0)
                per_class[cls_name] = {
                    feat: round(float(val), 5) for feat, val in zip(FEATURE_COLUMNS, mean_abs)
                }
                global_imp += mean_abs / max(len(classes), 1)
        else:
            mean_abs = np.abs(arr).mean(axis=0)
            global_imp = mean_abs
            per_class[classes[-1]] = {
                feat: round(float(val), 5) for feat, val in zip(FEATURE_COLUMNS, mean_abs)
            }

    global_sorted = dict(
        sorted(
            ((feat, round(float(val), 5)) for feat, val in zip(FEATURE_COLUMNS, global_imp)),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )
    return {
        "global_mean_abs_shap": global_sorted,
        "per_class_mean_abs_shap": per_class,
        "sample_size": len(X_sample),
    }


def train_models(
    *,
    raw_dir: Path = RAW_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    synthetic_only: bool = False,
    n_synthetic: int = 12_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Train LightGBM + Benign-only IsolationForest, evaluate, and persist artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)

    loaded = None if synthetic_only else load_csv_dataset(raw_dir)
    if loaded is None:
        X, y, source_desc = generate_synthetic_dataset(n_samples=n_synthetic, seed=seed)
    else:
        X, y, source_desc = loaded

    present_classes = [cls for cls in CLASSES if cls in set(y)]
    if len(present_classes) < 2 or "Benign" not in present_classes:
        print("[train] CSV lacked sufficient classes including 'Benign'; falling back to synthetic dataset.")
        X, y, source_desc = generate_synthetic_dataset(n_samples=n_synthetic, seed=seed)
        present_classes = list(CLASSES)

    print(f"[train] Dataset source: {source_desc}")
    print(f"[train] Class distribution:\n{y.value_counts().to_string()}\n")

    class_to_idx = {cls: i for i, cls in enumerate(present_classes)}
    y_idx = y.map(class_to_idx).to_numpy(dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_idx,
        test_size=0.20,
        stratify=y_idx,
        random_state=seed,
    )

    # 1. Supervised LightGBM classifier (CPU-optimized, all cores).
    objective = "multiclass" if len(present_classes) > 2 else "binary"
    lgbm_params: dict[str, Any] = {
        "objective": objective,
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample_for_bin": 50_000,
        "n_jobs": -1,
        "random_state": seed,
        "verbose": -1,
    }
    if objective == "multiclass":
        lgbm_params["num_class"] = len(present_classes)

    lgbm_model = LGBMClassifier(**lgbm_params)
    t0 = time.perf_counter()
    lgbm_model.fit(X_train, y_train)
    lgbm_train_s = time.perf_counter() - t0

    # 2. Unsupervised IsolationForest trained strictly on Benign traffic.
    benign_idx = class_to_idx["Benign"]
    X_train_benign = X_train.loc[y_train == benign_idx]
    X_test_benign = X_test.loc[y_test == benign_idx]

    iso_model = IsolationForest(
        n_estimators=150,
        contamination=0.03,
        max_samples="auto",
        n_jobs=-1,
        random_state=seed,
    )
    t1 = time.perf_counter()
    iso_model.fit(X_train_benign)
    iso_train_s = time.perf_counter() - t1

    # Evaluate supervised model.
    y_pred = lgbm_model.predict(X_test)
    y_proba = lgbm_model.predict_proba(X_test)
    precision_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    try:
        if len(present_classes) > 2:
            roc_auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted"))
        else:
            roc_auc = float(roc_auc_score(y_test, y_proba[:, 1]))
    except (ValueError, IndexError):
        roc_auc = 0.0

    # Calibrate IsolationForest decision scores on held-out Benign vs attack flows.
    benign_scores = iso_model.decision_function(X_test_benign)
    all_test_scores = iso_model.decision_function(X_test)
    iso_bounds = {
        "p01": float(np.percentile(all_test_scores, 1)),
        "p05": float(np.percentile(benign_scores, 5)),
        "p50": float(np.percentile(benign_scores, 50)),
        "p95": float(np.percentile(benign_scores, 95)),
        "min": float(all_test_scores.min()),
        "max": float(benign_scores.max()),
    }

    # Measure CPU inference latency per 1,000 rows (LightGBM + IsolationForest).
    bench_size = min(1000, len(X_test))
    bench_df = X_test.iloc[:bench_size]
    # Warm-up run
    _ = lgbm_model.predict_proba(bench_df)
    _ = iso_model.decision_function(bench_df)

    repeats = 10
    bench_start = time.perf_counter()
    for _ in range(repeats):
        _ = lgbm_model.predict_proba(bench_df)
        _ = iso_model.decision_function(bench_df)
    avg_batch_ms = ((time.perf_counter() - bench_start) / repeats) * 1000.0
    latency_per_1k_ms = avg_batch_ms * (1000.0 / max(bench_size, 1))
    throughput_fps = 1000.0 / max(latency_per_1k_ms / 1000.0, 1e-6)

    # Save benign medians for human-readable SHAP direction descriptions.
    benign_medians = {
        col: round(float(X_train_benign[col].median()), 6) for col in FEATURE_COLUMNS
    }

    # Export SHAP global summary on a small representative slice for speed.
    shap_sample_n = min(400, len(X_test))
    shap_sample = X_test.iloc[:shap_sample_n]
    shap_summary = _compute_shap_summary(lgbm_model, shap_sample, present_classes)

    # Persist artifacts.
    lgbm_path = models_dir / "lgbm_classifier.joblib"
    iso_path = models_dir / "iso_forest.joblib"
    schema_path = models_dir / "feature_columns.json"
    meta_path = models_dir / "model_metadata.json"
    shap_path = models_dir / "shap_summary.json"

    joblib.dump(lgbm_model, lgbm_path)
    joblib.dump(iso_model, iso_path)
    with schema_path.open("w", encoding="utf-8") as fh:
        json.dump(FEATURE_COLUMNS, fh, indent=2)
    with shap_path.open("w", encoding="utf-8") as fh:
        json.dump(shap_summary, fh, indent=2)

    metadata: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "data_source": source_desc,
        "classes": present_classes,
        "feature_columns": FEATURE_COLUMNS,
        "iso_score_bounds": iso_bounds,
        "benign_feature_medians": benign_medians,
        "metrics": {
            "precision_weighted": round(precision_w, 4),
            "recall_weighted": round(recall_w, 4),
            "f1_weighted": round(f1_w, 4),
            "f1_macro": round(f1_macro, 4),
            "roc_auc_weighted": round(roc_auc, 4),
            "lgbm_train_seconds": round(lgbm_train_s, 3),
            "iso_train_seconds": round(iso_train_s, 3),
            "latency_per_1000_rows_ms": round(latency_per_1k_ms, 2),
            "estimated_flows_per_sec": round(throughput_fps, 1),
        },
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "benign_train_samples": len(X_train_benign),
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print("=== Evaluation Report (Hold-out Test Set) ===")
    print(classification_report(y_test, y_pred, target_names=present_classes, digits=4, zero_division=0))
    print(f"Precision (weighted):  {precision_w:.4f}")
    print(f"Recall    (weighted):  {recall_w:.4f}")
    print(f"F1-score  (weighted):  {f1_w:.4f}")
    print(f"F1-score  (macro):     {f1_macro:.4f}")
    print(f"ROC-AUC   (weighted):  {roc_auc:.4f}")
    print(f"Inference latency:     {latency_per_1k_ms:.2f} ms / 1,000 rows (~{throughput_fps:,.0f} flows/sec)")
    print(f"\nSaved artifacts to {models_dir}:")
    print(f"  - {lgbm_path.name}")
    print(f"  - {iso_path.name}")
    print(f"  - {schema_path.name}")
    print(f"  - {meta_path.name}")
    print(f"  - {shap_path.name}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NetSentinel-ML detection models.")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic fallback dataset.")
    parser.add_argument("--samples", type=int, default=12_000, help="Number of synthetic flows if used.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    train_models(synthetic_only=args.synthetic, n_synthetic=args.samples, seed=args.seed)


if __name__ == "__main__":
    main()
