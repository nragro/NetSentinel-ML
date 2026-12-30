"""Unit tests for training, hybrid ThreatDetector scoring, SHAP, and SQLite storage."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.capture import PacketEngine, generate_sample_pcap
from src.features import FEATURE_COLUMNS
from src.inference import AlertDatabase, ThreatDetector
from src.train import train_models


@pytest.fixture(scope="module")
def trained_models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    models_dir = tmp_path_factory.mktemp("models")
    train_models(models_dir=models_dir, synthetic_only=True, n_synthetic=1_600, seed=7)
    return models_dir


def _sample_benign_and_attack_df() -> pd.DataFrame:
    rows = [
        # Typical benign HTTPS flow
        {
            "flow_duration": 2.1,
            "total_fwd_packets": 12,
            "total_bwd_packets": 14,
            "total_bytes": 16_800,
            "mean_packet_size": 646.0,
            "std_packet_size": 210.0,
            "min_iat": 0.02,
            "max_iat": 0.25,
            "mean_iat": 0.084,
            "syn_flag_count": 1,
            "ack_flag_count": 25,
            "rst_flag_count": 0,
            "dst_port": 443,
            "bytes_per_second": 8_000.0,
        },
        # Clear PortScan burst
        {
            "flow_duration": 0.09,
            "total_fwd_packets": 18,
            "total_bwd_packets": 2,
            "total_bytes": 1_120,
            "mean_packet_size": 56.0,
            "std_packet_size": 4.0,
            "min_iat": 0.001,
            "max_iat": 0.012,
            "mean_iat": 0.0047,
            "syn_flag_count": 17,
            "ack_flag_count": 1,
            "rst_flag_count": 4,
            "dst_port": 3389,
            "bytes_per_second": 12_444.0,
        },
        # Clear DDoS flood
        {
            "flow_duration": 0.35,
            "total_fwd_packets": 600,
            "total_bwd_packets": 1,
            "total_bytes": 162_000,
            "mean_packet_size": 270.0,
            "std_packet_size": 12.0,
            "min_iat": 0.0002,
            "max_iat": 0.002,
            "mean_iat": 0.0006,
            "syn_flag_count": 590,
            "ack_flag_count": 1,
            "rst_flag_count": 0,
            "dst_port": 80,
            "bytes_per_second": 462_857.0,
        },
    ]
    return pd.DataFrame(rows)[FEATURE_COLUMNS]


def test_training_creates_required_artifacts(trained_models_dir: Path) -> None:
    assert (trained_models_dir / "lgbm_classifier.joblib").exists()
    assert (trained_models_dir / "iso_forest.joblib").exists()
    assert (trained_models_dir / "feature_columns.json").exists()
    assert (trained_models_dir / "model_metadata.json").exists()
    assert (trained_models_dir / "shap_summary.json").exists()


def test_threat_detector_scores_and_generates_shap_and_persists(
    trained_models_dir: Path,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test_alerts.db"
    detector = ThreatDetector(models_dir=trained_models_dir, db_path=db_path, risk_threshold=65.0)

    df = _sample_benign_and_attack_df()
    meta_df = pd.DataFrame(
        [
            {"src_ip": "192.168.1.10", "dst_ip": "93.184.216.34", "src_port": 51200, "protocol": "TCP", "total_packets": 26},
            {"src_ip": "192.168.1.210", "dst_ip": "192.168.1.10", "src_port": 44500, "protocol": "TCP", "total_packets": 20},
            {"src_ip": "203.0.113.55", "dst_ip": "192.168.1.10", "src_port": 31000, "protocol": "TCP", "total_packets": 601},
        ]
    )

    results = detector.score_flows(df, metadata_df=meta_df, persist=True, source_mode="replay")
    assert len(results) == 3

    benign, portscan, ddos = results
    assert benign["predicted_label"] == "Benign"
    assert benign["risk_score"] < 50.0
    assert benign["flagged"] is False
    assert benign["shap_reasons"] == []

    assert portscan["predicted_label"] == "PortScan"
    assert portscan["risk_score"] > 65.0
    assert portscan["flagged"] is True
    assert len(portscan["shap_reasons"]) == 3
    assert len(portscan["shap_details"]) == 3

    assert ddos["predicted_label"] == "DDoS"
    assert ddos["risk_score"] > 65.0
    assert ddos["flagged"] is True
    assert len(ddos["shap_reasons"]) == 3

    # Verify persistence in SQLite
    db = AlertDatabase(db_path=db_path)
    alerts = db.get_alerts(limit=10)
    assert len(alerts) == 2
    stats = db.get_stats()
    assert stats["total_alerts"] == 2
    assert stats["total_flows"] == 3


def test_api_endpoints_smoke() -> None:
    client = TestClient(app)
    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert resp_health.json()["status"] == "ok"

    resp_ifaces = client.get("/interfaces")
    assert resp_ifaces.status_code == 200
    assert "interfaces" in resp_ifaces.json()

    resp_stats = client.get("/stats")
    assert resp_stats.status_code == 200
    assert "packets_per_sec" in resp_stats.json()


def test_sample_pcap_replay_detects_attacks(trained_models_dir: Path, tmp_path: Path) -> None:
    pcap_path = generate_sample_pcap(tmp_path / "sample.pcap")
    db_path = tmp_path / "replay.db"
    detector = ThreatDetector(models_dir=trained_models_dir, db_path=db_path, risk_threshold=65.0)
    engine = PacketEngine(window_seconds=5.0)

    all_results: list[dict] = []
    metrics = engine.replay_pcap(
        pcap_path,
        lambda flows: all_results.extend(detector.score_flow_records(flows, persist=True, source_mode="replay")),
    )
    assert metrics["packets_processed"] > 1000
    assert len(all_results) > 50

    detected_labels = {r["predicted_label"] for r in all_results if r["flagged"]}
    assert "PortScan" in detected_labels
    assert "DDoS" in detected_labels
    assert "BruteForce" in detected_labels
    assert any(r["predicted_label"] == "Benign" and not r["flagged"] for r in all_results)

