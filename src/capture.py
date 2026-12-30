"""Live Windows Npcap packet sniffer and streaming `.pcap` replay engine.

Provides two modes in :class:`PacketEngine`:
1. ``live_capture(interface, callback)``: sniffs IP/TCP/UDP packets using Scapy
   with ``store=False`` so packets never accumulate in RAM.
2. ``replay_pcap(pcap_path, callback)``: streams packets from a `.pcap`/`.pcapng`
   file using ``PcapReader`` so offline testing works without admin rights or Npcap.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import logging
import platform
import random
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.features import PROJECT_ROOT, FlowAggregator

DEFAULT_SAMPLE_PCAP = PROJECT_ROOT / "data" / "sample_pcaps" / "sample_traffic.pcap"
logger = logging.getLogger(__name__)

FlowCallback = Callable[[list[dict[str, Any]]], Any]


def is_admin() -> bool:
    """Return True if running with elevated privileges (Administrator on Windows)."""
    if platform.system() == "Windows":
        try:
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except (OSError, AttributeError):
            return False
    try:
        import os

        return os.geteuid() == 0
    except AttributeError:
        return False


def is_npcap_available() -> bool:
    """Check whether Npcap/WinPcap packet driver DLLs are installed on Windows."""
    if platform.system() != "Windows":
        return True
    system_root = Path(r"C:\Windows\System32")
    return (
        (system_root / "Npcap" / "wpcap.dll").exists()
        or (system_root / "Npcap" / "Packet.dll").exists()
        or (system_root / "wpcap.dll").exists()
    )


def list_windows_interfaces() -> list[dict[str, Any]]:
    """List available Windows network adapters using Scapy's ``get_windows_if_list()``.

    Falls back to ``scapy.all.get_if_list()`` on non-Windows platforms or when
    the Windows adapter query is unavailable.
    """
    interfaces: list[dict[str, Any]] = []
    if platform.system() == "Windows":
        try:
            from scapy.arch.windows import get_windows_if_list

            raw_list = get_windows_if_list()
            for item in raw_list:
                name = str(item.get("name", ""))
                description = str(item.get("description", name))
                guid = str(item.get("guid", ""))
                ips = [str(ip) for ip in item.get("ips", []) if ip]
                interfaces.append(
                    {
                        "name": name,
                        "description": description,
                        "guid": guid,
                        "mac": str(item.get("mac", "")),
                        "ips": ips,
                        "is_loopback": "loopback" in name.lower() or "loopback" in description.lower(),
                    }
                )
            if interfaces:
                return interfaces
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.debug("Windows interface enumeration unavailable: %s", exc)

    try:
        from scapy.all import get_if_list

        for iface_name in get_if_list():
            name = str(iface_name)
            interfaces.append(
                {
                    "name": name,
                    "description": name,
                    "guid": "",
                    "mac": "",
                    "ips": [],
                    "is_loopback": name.lower() in {"lo", "lo0"} or "loopback" in name.lower(),
                }
            )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.debug("Fallback interface enumeration unavailable: %s", exc)
    return interfaces


def generate_sample_pcap(output_path: str | Path = DEFAULT_SAMPLE_PCAP, seed: int = 42) -> Path:
    """Generate a realistic small `.pcap` containing benign and attack flows.

    Includes:
    - Benign DNS lookups (UDP/53) and HTTPS/HTTP sessions (TCP/443, TCP/80)
    - PortScan SYN sweep from 192.168.1.210 across ports 20..89
    - DDoS SYN/ACK burst from 203.0.113.55 targeting 192.168.1.10:80
    - BruteForce SSH attempts from 198.51.100.77 targeting 192.168.1.10:22
    """
    from scapy.layers.inet import IP, TCP, UDP
    from scapy.layers.l2 import Ether
    from scapy.packet import Raw
    from scapy.utils import wrpcap

    rng = random.Random(seed)
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    base_ts = 1_735_550_000.0
    packets: list[Any] = []

    def _push(pkt: Any, ts: float) -> None:
        # Wrap bare IP packets in Ethernet so PcapReader decodes linktype DLT_EN10MB
        # cleanly on Windows even when Npcap/libpcap is not installed.
        frame = pkt if pkt.haslayer(Ether) else (Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb") / pkt)
        frame.time = ts
        packets.append(frame)

    # 1. Benign DNS queries & responses (UDP/53)
    ts = base_ts
    for i in range(18):
        sport = 49152 + i
        q_pkt = IP(src="192.168.1.10", dst="8.8.8.8") / UDP(sport=sport, dport=53) / Raw(load=b"A" * 34)
        _push(q_pkt, ts)
        r_pkt = IP(src="8.8.8.8", dst="192.168.1.10") / UDP(sport=53, dport=sport) / Raw(load=b"B" * rng.randint(60, 140))
        _push(r_pkt, ts + rng.uniform(0.015, 0.06))
        ts += rng.uniform(0.35, 0.8)

    # 2. Benign HTTPS browsing sessions (TCP/443)
    ts = base_ts + 0.5
    for session in range(16):
        client_port = 51000 + session
        server_ip = f"93.184.216.{30 + (session % 5)}"
        s_ts = ts + session * 1.4
        # 3-way handshake
        _push(IP(src="192.168.1.10", dst=server_ip) / TCP(sport=client_port, dport=443, flags="S"), s_ts)
        _push(IP(src=server_ip, dst="192.168.1.10") / TCP(sport=443, dport=client_port, flags="SA"), s_ts + 0.03)
        _push(IP(src="192.168.1.10", dst=server_ip) / TCP(sport=client_port, dport=443, flags="A"), s_ts + 0.05)
        # Bidirectional payload exchange
        cur = s_ts + 0.12
        for _ in range(rng.randint(4, 9)):
            _push(
                IP(src="192.168.1.10", dst=server_ip)
                / TCP(sport=client_port, dport=443, flags="PA")
                / Raw(load=b"X" * rng.randint(120, 480)),
                cur,
            )
            cur += rng.uniform(0.08, 0.35)
            _push(
                IP(src=server_ip, dst="192.168.1.10")
                / TCP(sport=443, dport=client_port, flags="PA")
                / Raw(load=b"Y" * rng.randint(450, 1280)),
                cur,
            )
            cur += rng.uniform(0.08, 0.4)

    # 3. PortScan SYN burst (TCP RST replies, rapid sequential ports)
    scan_ts = base_ts + 6.0
    for dport in range(20, 85):
        sport = 44000 + (dport % 20)
        p_t = scan_ts + (dport - 20) * 0.015
        _push(IP(src="192.168.1.210", dst="192.168.1.10") / TCP(sport=sport, dport=dport, flags="S"), p_t)
        if dport % 2 == 0:
            _push(IP(src="192.168.1.10", dst="192.168.1.210") / TCP(sport=dport, dport=sport, flags="RA"), p_t + 0.002)

    # Repeated SYN probes on a few closed ports so per-flow SYN/RST counts spike clearly
    for probe_port in (21, 23, 445, 3389, 8080, 3306):
        base_p = base_ts + 9.0 + (probe_port % 5) * 0.5
        for k in range(14):
            _push(
                IP(src="192.168.1.210", dst="192.168.1.10")
                / TCP(sport=45500, dport=probe_port, flags="S"),
                base_p + k * 0.008,
            )
            if k % 3 == 0:
                _push(
                    IP(src="192.168.1.10", dst="192.168.1.210")
                    / TCP(sport=probe_port, dport=45500, flags="RA"),
                    base_p + k * 0.008 + 0.001,
                )

    # 4. DDoS flood bursts (high packet rate, tiny IAT, high bytes/sec)
    for burst_idx in range(4):
        ddos_ts = base_ts + 12.0 + burst_idx * 1.8
        sport = 30000 + burst_idx
        for k in range(180):
            _push(
                IP(src=f"203.0.113.{50 + burst_idx}", dst="192.168.1.10")
                / TCP(sport=sport, dport=80, flags="S")
                / Raw(load=b"Z" * 180),
                ddos_ts + k * 0.0012,
            )

    # 5. BruteForce SSH bursts (port 22, rhythmic handshakes + auth payloads + RST)
    for attempt_group in range(5):
        bf_ts = base_ts + 18.0 + attempt_group * 1.6
        sport = 52100 + attempt_group
        cur = bf_ts
        _push(IP(src="198.51.100.77", dst="192.168.1.10") / TCP(sport=sport, dport=22, flags="S"), cur)
        _push(IP(src="192.168.1.10", dst="198.51.100.77") / TCP(sport=22, dport=sport, flags="SA"), cur + 0.008)
        _push(IP(src="198.51.100.77", dst="192.168.1.10") / TCP(sport=sport, dport=22, flags="A"), cur + 0.015)
        cur += 0.03
        for _ in range(12):
            _push(
                IP(src="198.51.100.77", dst="192.168.1.10")
                / TCP(sport=sport, dport=22, flags="PA")
                / Raw(load=b"P" * rng.randint(90, 150)),
                cur,
            )
            cur += rng.uniform(0.03, 0.05)
            _push(
                IP(src="192.168.1.10", dst="198.51.100.77")
                / TCP(sport=22, dport=sport, flags="PA")
                / Raw(load=b"R" * rng.randint(70, 120)),
                cur,
            )
            cur += rng.uniform(0.03, 0.05)
        _push(IP(src="192.168.1.10", dst="198.51.100.77") / TCP(sport=22, dport=sport, flags="RA"), cur + 0.02)

    # Sort chronologically so replay behaves like real wire capture.
    packets.sort(key=lambda pkt: float(pkt.time))
    wrpcap(str(target_path), packets)
    return target_path


class PacketEngine:
    """Dual-mode packet ingestion engine feeding packets into :class:`FlowAggregator`."""

    def __init__(self, window_seconds: float = 5.0, max_active_flows: int = 50_000) -> None:
        self.aggregator = FlowAggregator(
            window_seconds=window_seconds,
            max_active_flows=max_active_flows,
        )
        self._lock = threading.Lock()
        self.packets_processed: int = 0
        self.flows_emitted: int = 0
        self.packets_per_sec: float = 0.0
        self.flows_per_sec: float = 0.0
        self._start_wall: float = 0.0
        self._last_flush_wall: float = 0.0

    def reset_metrics(self) -> None:
        """Reset flow aggregator state and throughput counters."""
        with self._lock:
            self.aggregator.reset()
            self.packets_processed = 0
            self.flows_emitted = 0
            self.packets_per_sec = 0.0
            self.flows_per_sec = 0.0
            self._start_wall = time.monotonic()
            self._last_flush_wall = self._start_wall

    def get_metrics(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of packet/flow throughput metrics."""
        with self._lock:
            return {
                "packets_processed": self.packets_processed,
                "flows_emitted": self.flows_emitted,
                "packets_per_sec": round(self.packets_per_sec, 2),
                "flows_per_sec": round(self.flows_per_sec, 2),
                "active_flows": self.aggregator.active_flow_count,
            }

    def live_capture(
        self,
        interface: str,
        callback: FlowCallback,
        *,
        stop_event: threading.Event | None = None,
        bpf_filter: str = "ip or ip6",
        flush_interval: float = 1.0,
    ) -> dict[str, Any]:
        """Sniff live IP/TCP/UDP traffic via Npcap without buffering packets in RAM.

        Parameters
        ----------
        interface:
            Network adapter name (see :func:`list_windows_interfaces`).
        callback:
            Invoked with batches of completed flow dictionaries whenever flows
            expire from the sliding window.
        stop_event:
            Optional ``threading.Event`` to stop sniffing gracefully.
        bpf_filter:
            BPF capture filter (defaults to ``"ip or ip6"``).
        flush_interval:
            Wall-clock seconds between periodic checks for expired flows.
        """
        if not is_npcap_available():
            raise RuntimeError(
                "Npcap driver not detected. Install Npcap (https://npcap.com) with "
                "'Install Npcap in WinPcap API-compatible Mode' checked, or use PCAP Replay Mode."
            )

        try:
            from scapy.all import sniff
        except Exception as exc:
            raise RuntimeError(f"Failed to import Scapy sniffing engine: {exc}") from exc

        self.reset_metrics()

        def _handle_packet(packet: Any) -> None:
            now_wall = time.monotonic()
            with self._lock:
                emitted = self.aggregator.add_packet(packet)
                if (now_wall - self._last_flush_wall) >= flush_interval:
                    emitted.extend(self.aggregator.expire_flows(float(getattr(packet, "time", time.time()))))
                    self._last_flush_wall = now_wall
                self.packets_processed += 1
                if emitted:
                    self.flows_emitted += len(emitted)
                elapsed = max(now_wall - self._start_wall, 1e-3)
                self.packets_per_sec = self.packets_processed / elapsed
                self.flows_per_sec = self.flows_emitted / elapsed

            if emitted:
                callback(emitted)

        def _should_stop(_pkt: Any) -> bool:
            return bool(stop_event is not None and stop_event.is_set())

        try:
            sniff(
                iface=interface or None,
                filter=bpf_filter,
                prn=_handle_packet,
                store=False,
                stop_filter=_should_stop,
            )
        except PermissionError as exc:
            raise RuntimeError(
                "Permission denied while opening packet capture interface. "
                "Run PowerShell / Windows Terminal as Administrator on Windows 10."
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"Capture failed on interface '{interface}': {exc}. "
                "Confirm Npcap is installed in WinPcap API-compatible mode and run as Administrator."
            ) from exc
        finally:
            remaining = self.aggregator.flush()
            if remaining:
                with self._lock:
                    self.flows_emitted += len(remaining)
                    elapsed = max(time.monotonic() - self._start_wall, 1e-3)
                    self.flows_per_sec = self.flows_emitted / elapsed
                callback(remaining)

        return self.get_metrics()

    def replay_pcap(
        self,
        pcap_path: str | Path,
        callback: FlowCallback,
        *,
        speed: float = 0.0,
        stop_event: threading.Event | None = None,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Stream packets from a `.pcap` or `.pcapng` file into :class:`FlowAggregator`.

        Parameters
        ----------
        pcap_path:
            Path to the capture file to replay.
        callback:
            Invoked with batches of completed flow dictionaries.
        speed:
            Playback speed multiplier. ``0.0`` replays as fast as possible (default);
            ``1.0`` approximates real-time packet spacing.
        stop_event:
            Optional ``threading.Event`` to cancel replay mid-file.
        batch_size:
            Minimum number of completed flows buffered before invoking ``callback``.
        """
        path = Path(pcap_path)
        if not path.exists():
            raise FileNotFoundError(f"PCAP file not found: {path}")

        try:
            # Register link-layer and IP/TCP/UDP dissectors explicitly so PcapReader
            # decodes packets cleanly even in a fresh process with no prior scapy.all import.
            for mod_name in ("scapy.layers.inet", "scapy.layers.inet6", "scapy.layers.l2"):
                importlib.import_module(mod_name)
            from scapy.utils import PcapReader
        except Exception as exc:
            raise RuntimeError(f"Failed to import Scapy PcapReader: {exc}") from exc

        self.reset_metrics()
        pending: list[dict[str, Any]] = []
        prev_pkt_ts: float | None = None

        with PcapReader(str(path)) as reader:
            for packet in reader:
                if stop_event is not None and stop_event.is_set():
                    break

                pkt_ts = float(getattr(packet, "time", time.time()))
                if speed > 0 and prev_pkt_ts is not None:
                    delta = (pkt_ts - prev_pkt_ts) / speed
                    if delta > 0:
                        time.sleep(min(delta, 0.25))
                prev_pkt_ts = pkt_ts

                with self._lock:
                    emitted = self.aggregator.add_packet(packet)
                    self.packets_processed += 1
                    if emitted:
                        self.flows_emitted += len(emitted)
                    elapsed = max(time.monotonic() - self._start_wall, 1e-3)
                    self.packets_per_sec = self.packets_processed / elapsed
                    self.flows_per_sec = self.flows_emitted / elapsed

                if emitted:
                    pending.extend(emitted)
                    if len(pending) >= batch_size:
                        callback(pending)
                        pending = []

        # Flush remaining open flows at EOF.
        with self._lock:
            remaining = self.aggregator.flush()
            if remaining:
                self.flows_emitted += len(remaining)
            elapsed = max(time.monotonic() - self._start_wall, 1e-3)
            self.packets_per_sec = self.packets_processed / elapsed
            self.flows_per_sec = self.flows_emitted / elapsed

        if remaining:
            pending.extend(remaining)
        if pending:
            callback(pending)

        return self.get_metrics()


def main() -> None:
    parser = argparse.ArgumentParser(description="NetSentinel-ML packet capture & PCAP utility.")
    parser.add_argument("--list-interfaces", action="store_true", help="Print detected network adapters.")
    parser.add_argument(
        "--generate-sample",
        type=str,
        default=None,
        help="Generate a sample PCAP file at the given path.",
    )
    args = parser.parse_args()

    if args.generate_sample:
        out = generate_sample_pcap(args.generate_sample)
        print(f"[capture] Generated sample PCAP -> {out}")
        return

    if args.list_interfaces:
        for idx, iface in enumerate(list_windows_interfaces()):
            ips = ", ".join(iface["ips"]) if iface["ips"] else "no IP"
            print(f"[{idx}] {iface['name']} | {iface['description']} | {ips}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
