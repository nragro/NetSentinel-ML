"""Unit tests for FlowAggregator and feature extraction (src/features.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.features import FEATURE_COLUMNS, FlowAggregator, PacketRecord


def _make_tcp_pkt(
    ts: float,
    src_ip: str = "192.168.1.10",
    dst_ip: str = "10.0.0.5",
    src_port: int = 51000,
    dst_port: int = 443,
    length: int = 100,
    syn: bool = False,
    ack: bool = False,
    rst: bool = False,
) -> PacketRecord:
    return PacketRecord(
        timestamp=ts,
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=src_port,
        dst_port=dst_port,
        protocol=6,
        length=length,
        syn=syn,
        ack=ack,
        rst=rst,
    )


def test_bidirectional_flow_aggregation_and_features() -> None:
    agg = FlowAggregator(window_seconds=5.0)
    packets = [
        _make_tcp_pkt(10.0, length=60, syn=True),
        _make_tcp_pkt(
            10.2,
            src_ip="10.0.0.5",
            dst_ip="192.168.1.10",
            src_port=443,
            dst_port=51000,
            length=60,
            syn=True,
            ack=True,
        ),
        _make_tcp_pkt(10.5, length=140, ack=True),
        _make_tcp_pkt(11.0, length=220, ack=True, rst=True),
    ]

    emitted = agg.add_packets(packets, flush_end=True)
    assert len(emitted) == 1
    flow = emitted[0]

    assert math.isclose(flow["flow_duration"], 1.0, rel_tol=1e-6)
    assert flow["total_fwd_packets"] == 3
    assert flow["total_bwd_packets"] == 1
    assert flow["total_bytes"] == 480
    assert math.isclose(flow["mean_packet_size"], 120.0, rel_tol=1e-6)
    assert flow["std_packet_size"] > 0.0
    assert math.isclose(flow["min_iat"], 0.2, rel_tol=1e-6)
    assert math.isclose(flow["max_iat"], 0.5, rel_tol=1e-6)
    assert math.isclose(flow["mean_iat"], (0.2 + 0.3 + 0.5) / 3.0, rel_tol=1e-6)
    assert flow["syn_flag_count"] == 2
    assert flow["ack_flag_count"] == 3
    assert flow["rst_flag_count"] == 1
    assert flow["dst_port"] == 443
    assert math.isclose(flow["bytes_per_second"], 480.0, rel_tol=1e-6)


def test_sliding_window_splits_flows() -> None:
    agg = FlowAggregator(window_seconds=2.0)
    emitted_first = agg.add_packet(_make_tcp_pkt(1.0, length=100, syn=True))
    assert emitted_first == []
    assert agg.active_flow_count == 1

    # Packet lands past the 2-second window -> closes first flow and starts a new one.
    emitted_second = agg.add_packet(_make_tcp_pkt(3.5, length=200, ack=True))
    assert len(emitted_second) == 1
    assert emitted_second[0]["total_bytes"] == 100
    assert agg.active_flow_count == 1

    flushed = agg.flush()
    assert len(flushed) == 1
    assert flushed[0]["total_bytes"] == 200


def test_to_dataframe_matches_schema_lock(tmp_path: Path) -> None:
    custom_schema = tmp_path / "feature_columns.json"
    schema_cols = list(FEATURE_COLUMNS)
    custom_schema.write_text(json.dumps(schema_cols), encoding="utf-8")

    agg = FlowAggregator(window_seconds=5.0, schema_path=custom_schema)
    agg.add_packet({"timestamp": 1.0, "src_ip": "1.1.1.1", "dst_ip": "2.2.2.2", "src_port": 1234, "dst_port": 53, "protocol": 17, "length": 75})
    agg.flush()

    df = agg.to_dataframe()
    assert list(df.columns) == schema_cols
    assert len(df) == 1
    assert float(df.loc[0, "total_bytes"]) == 75.0
    assert float(df.loc[0, "bytes_per_second"]) == 0.0
    assert float(df.loc[0, "min_iat"]) == 0.0


def test_max_active_flows_evicts_oldest() -> None:
    agg = FlowAggregator(window_seconds=60.0, max_active_flows=2)
    agg.add_packet(_make_tcp_pkt(1.0, src_port=1000))
    agg.add_packet(_make_tcp_pkt(1.1, src_port=1001))
    emitted = agg.add_packet(_make_tcp_pkt(1.2, src_port=1002))

    assert len(emitted) == 1
    assert emitted[0]["src_port"] == 1000
    assert agg.active_flow_count == 2


def test_invalid_window_raises() -> None:
    with pytest.raises(ValueError):
        FlowAggregator(window_seconds=0.0)
    with pytest.raises(ValueError):
        FlowAggregator(max_active_flows=0)
