"""Flow aggregation and numerical feature extraction for NetSentinel-ML.

Groups IP/TCP/UDP network packets into bidirectional 5-tuple flows over a
configurable sliding time window and extracts the exact schema locked in
``models/feature_columns.json``.
"""

from __future__ import annotations

import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "models" / "feature_columns.json"

FEATURE_COLUMNS: list[str] = [
    "flow_duration",
    "total_fwd_packets",
    "total_bwd_packets",
    "total_bytes",
    "mean_packet_size",
    "std_packet_size",
    "min_iat",
    "max_iat",
    "mean_iat",
    "syn_flag_count",
    "ack_flag_count",
    "rst_flag_count",
    "dst_port",
    "bytes_per_second",
]

METADATA_COLUMNS: list[str] = [
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "protocol",
    "start_time",
    "end_time",
    "total_packets",
]

# TCP flag bitmasks (RFC 793)
TCP_FIN = 0x01
TCP_SYN = 0x02
TCP_RST = 0x04
TCP_PSH = 0x08
TCP_ACK = 0x10

PROTO_NAMES: dict[int, str] = {
    1: "ICMP",
    6: "TCP",
    17: "UDP",
}

FiveTuple = tuple[str, str, int, int, int]
CanonicalFlowKey = tuple[tuple[str, int], tuple[str, int], int]


def load_feature_schema(schema_path: str | Path | None = None) -> list[str]:
    """Load the ordered feature schema from ``models/feature_columns.json``.

    Falls back to the built-in ``FEATURE_COLUMNS`` constant if the schema file
    has not been generated yet.
    """
    path = Path(schema_path) if schema_path is not None else DEFAULT_SCHEMA_PATH
    if not path.exists():
        return list(FEATURE_COLUMNS)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict) and "feature_columns" in data:
        return [str(col) for col in data["feature_columns"]]
    if isinstance(data, list):
        return [str(col) for col in data]
    raise ValueError(f"Invalid feature schema format in {path}")


@dataclass(slots=True)
class PacketRecord:
    """Lightweight representation of a parsed IP packet for flow aggregation."""

    timestamp: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    length: int
    syn: bool = False
    ack: bool = False
    rst: bool = False

    def five_tuple(self) -> FiveTuple:
        """Return the directional 5-tuple identifier."""
        return (self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.protocol)


@dataclass
class FlowState:
    """Accumulated statistics for a single bidirectional 5-tuple flow."""

    fwd_key: FiveTuple
    start_time: float
    last_time: float
    total_fwd_packets: int = 0
    total_bwd_packets: int = 0
    total_bytes: int = 0
    syn_flag_count: int = 0
    ack_flag_count: int = 0
    rst_flag_count: int = 0
    packet_sizes: list[int] = field(default_factory=list)
    iats: list[float] = field(default_factory=list)

    def add_packet(self, pkt: PacketRecord) -> None:
        """Update running flow metrics with a new packet."""
        if self.total_fwd_packets + self.total_bwd_packets > 0:
            # Guard against slightly out-of-order packets in capture replay.
            iat = max(0.0, pkt.timestamp - self.last_time)
            self.iats.append(iat)
            if pkt.timestamp < self.start_time:
                self.start_time = pkt.timestamp
            if pkt.timestamp > self.last_time:
                self.last_time = pkt.timestamp
        else:
            self.start_time = pkt.timestamp
            self.last_time = pkt.timestamp

        if pkt.five_tuple() == self.fwd_key:
            self.total_fwd_packets += 1
        else:
            self.total_bwd_packets += 1

        size = max(0, int(pkt.length))
        self.total_bytes += size
        self.packet_sizes.append(size)

        if pkt.syn:
            self.syn_flag_count += 1
        if pkt.ack:
            self.ack_flag_count += 1
        if pkt.rst:
            self.rst_flag_count += 1

    def to_feature_dict(self, include_metadata: bool = True) -> dict[str, Any]:
        """Materialize final numerical features (and optional 5-tuple metadata)."""
        flow_duration = max(0.0, self.last_time - self.start_time)
        total_packets = self.total_fwd_packets + self.total_bwd_packets

        if self.packet_sizes:
            sizes_arr = np.asarray(self.packet_sizes, dtype=np.float64)
            mean_pkt_size = float(sizes_arr.mean())
            std_pkt_size = float(sizes_arr.std(ddof=0)) if sizes_arr.size > 1 else 0.0
        else:
            mean_pkt_size = 0.0
            std_pkt_size = 0.0

        if self.iats:
            iats_arr = np.asarray(self.iats, dtype=np.float64)
            min_iat = float(iats_arr.min())
            max_iat = float(iats_arr.max())
            mean_iat = float(iats_arr.mean())
        else:
            min_iat = 0.0
            max_iat = 0.0
            mean_iat = 0.0

        if total_packets > 1:
            # Cap extreme bursts with near-zero timestamps so rates stay finite.
            bytes_per_sec = min(float(self.total_bytes) / max(flow_duration, 1e-6), 1e9)
        else:
            bytes_per_sec = 0.0

        src_ip, dst_ip, src_port, dst_port, protocol = self.fwd_key
        features: dict[str, Any] = {
            "flow_duration": flow_duration,
            "total_fwd_packets": int(self.total_fwd_packets),
            "total_bwd_packets": int(self.total_bwd_packets),
            "total_bytes": int(self.total_bytes),
            "mean_packet_size": mean_pkt_size,
            "std_packet_size": std_pkt_size,
            "min_iat": min_iat,
            "max_iat": max_iat,
            "mean_iat": mean_iat,
            "syn_flag_count": int(self.syn_flag_count),
            "ack_flag_count": int(self.ack_flag_count),
            "rst_flag_count": int(self.rst_flag_count),
            "dst_port": int(dst_port),
            "bytes_per_second": bytes_per_sec,
        }

        if include_metadata:
            features.update(
                {
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "src_port": int(src_port),
                    "protocol": PROTO_NAMES.get(protocol, str(protocol)),
                    "start_time": float(self.start_time),
                    "end_time": float(self.last_time),
                    "total_packets": int(total_packets),
                }
            )
        return features


def _canonical_key(src_ip: str, dst_ip: str, src_port: int, dst_port: int, protocol: int) -> CanonicalFlowKey:
    """Order endpoints deterministically so forward and reverse packets share a flow."""
    ep_a = (src_ip, src_port)
    ep_b = (dst_ip, dst_port)
    if ep_a <= ep_b:
        return (ep_a, ep_b, protocol)
    return (ep_b, ep_a, protocol)


def _extract_tcp_flags(flags_obj: Any) -> tuple[bool, bool, bool]:
    """Extract (SYN, ACK, RST) booleans from Scapy FlagValue, int, or flag string."""
    if flags_obj is None:
        return False, False, False
    if isinstance(flags_obj, str):
        return ("S" in flags_obj, "A" in flags_obj, "R" in flags_obj)
    try:
        bitmask = int(flags_obj)
        return (
            bool(bitmask & TCP_SYN),
            bool(bitmask & TCP_ACK),
            bool(bitmask & TCP_RST),
        )
    except (TypeError, ValueError):
        flag_str = str(flags_obj)
        return ("S" in flag_str, "A" in flag_str, "R" in flag_str)


def parse_packet(packet: Any) -> PacketRecord | None:
    """Parse a Scapy packet, mapping, or ``PacketRecord`` into a ``PacketRecord``.

    Returns ``None`` for non-IP packets or unsupported link-layer frames.
    """
    if isinstance(packet, PacketRecord):
        return packet

    if isinstance(packet, Mapping):
        src_ip = str(packet.get("src_ip", ""))
        dst_ip = str(packet.get("dst_ip", ""))
        if not src_ip or not dst_ip:
            return None
        flags_raw = packet.get("flags")
        if flags_raw is not None:
            syn, ack, rst = _extract_tcp_flags(flags_raw)
        else:
            syn = bool(packet.get("syn", False))
            ack = bool(packet.get("ack", False))
            rst = bool(packet.get("rst", False))
        return PacketRecord(
            timestamp=float(packet.get("timestamp", time.time())),
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=int(packet.get("src_port", 0)),
            dst_port=int(packet.get("dst_port", 0)),
            protocol=int(packet.get("protocol", 6)),
            length=int(packet.get("length", 0)),
            syn=syn,
            ack=ack,
            rst=rst,
        )

    # Scapy packet parsing (lazy attribute check avoids importing Scapy in unit tests).
    if not hasattr(packet, "haslayer"):
        return None

    try:
        if packet.haslayer("IP"):
            ip_layer = packet["IP"]
            src_ip = str(ip_layer.src)
            dst_ip = str(ip_layer.dst)
            protocol = int(ip_layer.proto)
        elif packet.haslayer("IPv6"):
            ip_layer = packet["IPv6"]
            src_ip = str(ip_layer.src)
            dst_ip = str(ip_layer.dst)
            protocol = int(ip_layer.nh)
        else:
            return None

        src_port = 0
        dst_port = 0
        syn = False
        ack = False
        rst = False

        if packet.haslayer("TCP"):
            tcp_layer = packet["TCP"]
            src_port = int(tcp_layer.sport)
            dst_port = int(tcp_layer.dport)
            protocol = 6
            syn, ack, rst = _extract_tcp_flags(tcp_layer.flags)
        elif packet.haslayer("UDP"):
            udp_layer = packet["UDP"]
            src_port = int(udp_layer.sport)
            dst_port = int(udp_layer.dport)
            protocol = 17

        ts = float(getattr(packet, "time", time.time()))
        length = int(len(packet))
        return PacketRecord(
            timestamp=ts,
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=src_port,
            dst_port=dst_port,
            protocol=protocol,
            length=length,
            syn=syn,
            ack=ack,
            rst=rst,
        )
    except Exception:
        return None


class FlowAggregator:
    """Aggregates packets by bidirectional 5-tuple over a sliding time window.

    Memory usage stays strictly bounded via window-based expiration and a hard
    ``max_active_flows`` LRU eviction ceiling, making it safe for sustained
    capture on 16GB RAM Windows desktops.

    Parameters
    ----------
    window_seconds:
        Maximum active duration (seconds) before a flow is emitted and closed.
    schema_path:
        Optional path to ``models/feature_columns.json`` used by ``to_dataframe()``.
    max_active_flows:
        Upper bound on concurrently tracked flows before evicting the oldest flow.
    """

    def __init__(
        self,
        window_seconds: float = 5.0,
        schema_path: str | Path | None = None,
        max_active_flows: int = 50_000,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if max_active_flows < 1:
            raise ValueError("max_active_flows must be at least 1")

        self.window_seconds = float(window_seconds)
        self.max_active_flows = int(max_active_flows)
        self.schema_path = Path(schema_path) if schema_path is not None else DEFAULT_SCHEMA_PATH
        self._active_flows: OrderedDict[CanonicalFlowKey, FlowState] = OrderedDict()
        self._completed_flows: list[dict[str, Any]] = []
        self.total_packets_ingested: int = 0
        self.total_flows_emitted: int = 0

    @property
    def active_flow_count(self) -> int:
        """Number of currently open flows awaiting window completion."""
        return len(self._active_flows)

    @property
    def completed_flow_count(self) -> int:
        """Number of completed flows buffered internally for ``to_dataframe()``."""
        return len(self._completed_flows)

    def add_packet(self, packet: Any) -> list[dict[str, Any]]:
        """Ingest one packet and return any flows completed by the sliding window.

        Parameters
        ----------
        packet:
            A Scapy packet, dict with packet fields, or ``PacketRecord``.

        Returns
        -------
        list[dict[str, Any]]
            Zero or more completed flow dictionaries emitted when their window
            expired or when ``max_active_flows`` triggered eviction.
        """
        record = parse_packet(packet)
        if record is None:
            return []

        self.total_packets_ingested += 1
        emitted = self.expire_flows(record.timestamp)

        key = _canonical_key(
            record.src_ip,
            record.dst_ip,
            record.src_port,
            record.dst_port,
            record.protocol,
        )

        flow = self._active_flows.get(key)
        if flow is not None:
            # Close flow if the packet lands past the flow's window boundary.
            if (record.timestamp - flow.start_time) >= self.window_seconds:
                emitted.append(self._finalize_key(key))
                flow = None

        if flow is None:
            while len(self._active_flows) >= self.max_active_flows:
                oldest_key = next(iter(self._active_flows))
                emitted.append(self._finalize_key(oldest_key))
            flow = FlowState(
                fwd_key=record.five_tuple(),
                start_time=record.timestamp,
                last_time=record.timestamp,
            )
            self._active_flows[key] = flow

        flow.add_packet(record)
        self._active_flows.move_to_end(key)

        if emitted:
            self._completed_flows.extend(emitted)
        return emitted

    def expire_flows(self, current_time: float | None = None) -> list[dict[str, Any]]:
        """Emit and remove flows whose window has elapsed relative to ``current_time``."""
        if not self._active_flows:
            return []
        now = time.time() if current_time is None else float(current_time)
        expired_keys = [
            key
            for key, state in self._active_flows.items()
            if (now - state.start_time) >= self.window_seconds
        ]
        emitted = [self._finalize_key(key) for key in expired_keys]
        if emitted:
            self._completed_flows.extend(emitted)
        return emitted

    def flush(self) -> list[dict[str, Any]]:
        """Force-close all active flows and return their feature dictionaries."""
        keys = list(self._active_flows.keys())
        emitted = [self._finalize_key(key) for key in keys]
        if emitted:
            self._completed_flows.extend(emitted)
        return emitted

    def add_packets(self, packets: Iterable[Any], flush_end: bool = True) -> list[dict[str, Any]]:
        """Ingest a batch of packets and optionally flush remaining active flows."""
        emitted: list[dict[str, Any]] = []
        for pkt in packets:
            emitted.extend(self.add_packet(pkt))
        if flush_end:
            emitted.extend(self.flush())
        return emitted

    def pop_completed(self) -> list[dict[str, Any]]:
        """Return and clear the internal buffer of completed flows."""
        flows = self._completed_flows
        self._completed_flows = []
        return flows

    def to_dataframe(
        self,
        flows: list[dict[str, Any]] | None = None,
        *,
        include_metadata: bool = False,
        include_active: bool = False,
        schema_path: str | Path | None = None,
    ) -> pd.DataFrame:
        """Convert flows into a pandas DataFrame matching ``models/feature_columns.json``.

        Parameters
        ----------
        flows:
            Explicit list of flow dictionaries. If omitted, uses internally
            completed flows (and optionally active flows when ``include_active=True``).
        include_metadata:
            If ``True``, appends 5-tuple metadata columns after the locked feature columns.
        include_active:
            If ``True`` and ``flows`` is ``None``, includes snapshots of currently open flows.
        schema_path:
            Override path to ``models/feature_columns.json``.
        """
        feature_cols = load_feature_schema(schema_path or self.schema_path)
        rows: list[dict[str, Any]]
        if flows is not None:
            rows = list(flows)
        else:
            rows = list(self._completed_flows)
            if include_active:
                rows.extend(state.to_feature_dict(include_metadata=True) for state in self._active_flows.values())

        ordered_cols = list(feature_cols)
        if include_metadata:
            for meta_col in METADATA_COLUMNS:
                if meta_col not in ordered_cols:
                    ordered_cols.append(meta_col)

        if not rows:
            return pd.DataFrame(columns=ordered_cols)

        df = pd.DataFrame(rows)
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0.0
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([math.inf, -math.inf], 0.0).fillna(0.0)

        if include_metadata:
            for meta_col in METADATA_COLUMNS:
                if meta_col not in df.columns:
                    df[meta_col] = None

        return df[ordered_cols].reset_index(drop=True)

    def reset(self) -> None:
        """Clear all active flows, buffered completed flows, and counters."""
        self._active_flows.clear()
        self._completed_flows.clear()
        self.total_packets_ingested = 0
        self.total_flows_emitted = 0

    def _finalize_key(self, key: CanonicalFlowKey) -> dict[str, Any]:
        state = self._active_flows.pop(key)
        self.total_flows_emitted += 1
        return state.to_feature_dict(include_metadata=True)
