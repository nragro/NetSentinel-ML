"""FastAPI backend for NetSentinel-ML with REST and WebSocket endpoints.

Endpoints:
- ``GET  /health``          : Service status, model availability, active capture mode
- ``GET  /interfaces``      : Windows/host network adapters (via Scapy/Npcap)
- ``GET  /pcaps``           : Available sample `.pcap`/`.pcapng` files
- ``GET  /alerts``          : Persisted high-risk alerts with SHAP explanations
- ``DELETE /alerts``        : Clear alerts and rolling telemetry history
- ``GET  /stats``           : Live throughput, SQLite summary, timeline, RAM footprint
- ``POST /replay``          : Replay a `.pcap` file into the hybrid scoring pipeline
- ``POST /capture/start``   : Start live sniffing on a Windows network interface
- ``POST /capture/stop``    : Stop active capture or replay
- ``WS   /ws/alerts``       : Live telemetry & new-alert push stream
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import platform
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.capture import (
    DEFAULT_SAMPLE_PCAP,
    PacketEngine,
    is_admin,
    is_npcap_available,
    list_windows_interfaces,
)
from src.features import PROJECT_ROOT
from src.inference import (
    DEFAULT_DB_PATH,
    DEFAULT_MODELS_DIR,
    AlertDatabase,
    ThreatDetector,
)

SAMPLE_PCAP_DIR = PROJECT_ROOT / "data" / "sample_pcaps"
logger = logging.getLogger(__name__)


def get_process_memory_mb() -> float:
    """Return current process RSS / working-set memory in MB without extra deps."""
    if platform.system() == "Windows":
        try:
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024.0 * 1024.0), 1)
        except (OSError, AttributeError, ValueError):
            return 0.0
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports kilobytes.
        divisor = (1024.0 * 1024.0) if platform.system() == "Darwin" else 1024.0
        return round(rss / divisor, 1)
    except (ImportError, OSError, AttributeError):
        return 0.0


class ReplayRequest(BaseModel):
    """Payload for ``POST /replay``."""

    pcap_path: str | None = Field(
        default=None,
        description="Path to a .pcap/.pcapng file (defaults to data/sample_pcaps/sample_traffic.pcap).",
    )
    speed: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Playback speed multiplier (0 = max speed).",
    )
    clear_previous: bool = Field(
        default=False,
        description="Clear existing alerts and timeline before replay.",
    )
    sync: bool = Field(
        default=False,
        description="If true, block until replay finishes and return the full summary.",
    )


class LiveCaptureRequest(BaseModel):
    """Payload for ``POST /capture/start``."""

    interface: str = Field(..., description="Network interface name from /interfaces.")
    bpf_filter: str = Field(default="ip or ip6", description="BPF capture filter.")
    clear_previous: bool = Field(default=False, description="Clear existing history before capture.")


class SentinelController:
    """Thread-safe lifecycle manager for PacketEngine + ThreatDetector + SQLite."""

    def __init__(
        self,
        models_dir: Path = DEFAULT_MODELS_DIR,
        db_path: Path = DEFAULT_DB_PATH,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.db_path = Path(db_path)
        self.db = AlertDatabase(db_path=self.db_path)
        self.engine = PacketEngine(window_seconds=5.0)
        self._detector: ThreatDetector | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self.mode: str = "idle"  # idle | replay | live
        self.active_target: str = ""
        self.last_error: str = ""
        self.last_replay_summary: dict[str, Any] | None = None

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def models_ready(self) -> bool:
        return (
            (self.models_dir / "lgbm_classifier.joblib").exists()
            and (self.models_dir / "iso_forest.joblib").exists()
            and (self.models_dir / "feature_columns.json").exists()
        )

    def get_detector(self) -> ThreatDetector:
        with self._lock:
            if self._detector is None:
                self._detector = ThreatDetector(models_dir=self.models_dir, db_path=self.db_path)
            return self._detector

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)
        with self._lock:
            self._worker = None
            if self.mode != "idle":
                self.mode = "idle"
                self.active_target = ""

    def _run_replay_worker(self, pcap_path: Path, speed: float) -> dict[str, Any]:
        detector = self.get_detector()
        flows_scored = 0
        alerts_created = 0

        def _on_flows(flows: list[dict[str, Any]]) -> None:
            nonlocal flows_scored, alerts_created
            results = detector.score_flow_records(flows, persist=True, source_mode="replay")
            flows_scored += len(results)
            alerts_created += sum(1 for r in results if r["flagged"])

        try:
            metrics = self.engine.replay_pcap(
                pcap_path,
                _on_flows,
                speed=speed,
                stop_event=self._stop_event,
            )
            summary = {
                "status": "completed",
                "pcap_path": str(pcap_path),
                "packets_processed": metrics["packets_processed"],
                "flows_scored": flows_scored,
                "alerts_created": alerts_created,
                "packets_per_sec": metrics["packets_per_sec"],
                "flows_per_sec": metrics["flows_per_sec"],
            }
            with self._lock:
                self.last_replay_summary = summary
                self.last_error = ""
            return summary
        except Exception as exc:
            with self._lock:
                self.last_error = str(exc)
            raise
        finally:
            with self._lock:
                if self.mode == "replay":
                    self.mode = "idle"
                    self.active_target = ""

    def start_replay(
        self,
        pcap_path: Path,
        *,
        speed: float = 0.0,
        clear_previous: bool = False,
        sync: bool = False,
    ) -> dict[str, Any]:
        self.stop()
        if clear_previous:
            self.db.clear()
        self._stop_event = threading.Event()
        with self._lock:
            self.mode = "replay"
            self.active_target = pcap_path.name
            self.last_error = ""

        if sync:
            return self._run_replay_worker(pcap_path, speed)

        worker = threading.Thread(
            target=self._safe_replay_entry,
            args=(pcap_path, speed),
            daemon=True,
            name="netsentinel-replay",
        )
        with self._lock:
            self._worker = worker
        worker.start()
        return {
            "status": "started",
            "mode": "replay",
            "pcap_path": str(pcap_path),
        }

    def _safe_replay_entry(self, pcap_path: Path, speed: float) -> None:
        try:
            self._run_replay_worker(pcap_path, speed)
        except (OSError, RuntimeError, ValueError) as exc:
            # Error already recorded in self.last_error.
            logger.debug("PCAP replay failed: %s", exc)

    def start_live_capture(
        self,
        interface: str,
        *,
        bpf_filter: str = "ip or ip6",
        clear_previous: bool = False,
    ) -> dict[str, Any]:
        if not is_npcap_available():
            raise RuntimeError(
                "Npcap is not installed. Install Npcap in WinPcap API-compatible Mode "
                "from https://npcap.com or use PCAP Replay Mode."
            )
        detector = self.get_detector()
        self.stop()
        if clear_previous:
            self.db.clear()
        self._stop_event = threading.Event()

        def _on_flows(flows: list[dict[str, Any]]) -> None:
            detector.score_flow_records(flows, persist=True, source_mode="live")

        def _worker() -> None:
            try:
                self.engine.live_capture(
                    interface=interface,
                    callback=_on_flows,
                    stop_event=self._stop_event,
                    bpf_filter=bpf_filter,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                with self._lock:
                    self.last_error = str(exc)
            finally:
                with self._lock:
                    if self.mode == "live":
                        self.mode = "idle"
                        self.active_target = ""

        worker = threading.Thread(target=_worker, daemon=True, name="netsentinel-live")
        with self._lock:
            self.mode = "live"
            self.active_target = interface
            self.last_error = ""
            self._worker = worker
        worker.start()
        return {
            "status": "started",
            "mode": "live",
            "interface": interface,
        }

    def get_stats_snapshot(self, timeline_limit: int = 300) -> dict[str, Any]:
        db_stats = self.db.get_stats()
        live_metrics = self.engine.get_metrics()
        timeline = self.db.get_recent_events(limit=timeline_limit)
        model_meta: dict[str, Any] = {}
        if self._detector is not None:
            model_meta = self._detector.metadata.get("metrics", {})
        else:
            meta_file = self.models_dir / "model_metadata.json"
            if meta_file.exists():
                try:
                    with meta_file.open("r", encoding="utf-8") as fh:
                        model_meta = json.load(fh).get("metrics", {})
                except (OSError, json.JSONDecodeError):
                    model_meta = {}

        return {
            **db_stats,
            "mode": self.mode,
            "is_running": self.is_running,
            "active_target": self.active_target,
            "packets_per_sec": live_metrics["packets_per_sec"],
            "flows_per_sec": live_metrics["flows_per_sec"],
            "active_flows": live_metrics["active_flows"],
            "memory_mb": get_process_memory_mb(),
            "models_ready": self.models_ready(),
            "npcap_available": is_npcap_available(),
            "is_admin": is_admin(),
            "last_error": self.last_error,
            "last_replay_summary": self.last_replay_summary,
            "model_metrics": model_meta,
            "timeline": timeline,
        }


controller = SentinelController()

app = FastAPI(
    title="NetSentinel-ML API",
    version="1.0.0",
    description="Real-time network anomaly and intrusion detection backend powered by LightGBM, Isolation Forest, and SHAP.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Return API health and readiness flags."""
    return {
        "status": "ok",
        "mode": controller.mode,
        "is_running": controller.is_running,
        "models_ready": controller.models_ready(),
        "npcap_available": is_npcap_available(),
        "is_admin": is_admin(),
        "memory_mb": get_process_memory_mb(),
    }


@app.get("/interfaces")
def get_interfaces() -> dict[str, Any]:
    """List network interfaces detected on Windows (or host OS)."""
    ifaces = list_windows_interfaces()
    return {
        "interfaces": ifaces,
        "npcap_available": is_npcap_available(),
        "is_admin": is_admin(),
    }


@app.get("/pcaps")
def list_pcaps() -> dict[str, Any]:
    """List sample `.pcap`/`.pcapng` files available under ``data/sample_pcaps/``."""
    SAMPLE_PCAP_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p for p in SAMPLE_PCAP_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".pcap", ".pcapng"}
    )
    return {
        "pcaps": [
            {
                "name": p.name,
                "path": str(p),
                "size_kb": round(p.stat().st_size / 1024.0, 1),
            }
            for p in files
        ]
    }


@app.get("/alerts")
def get_alerts(
    limit: int = Query(default=100, ge=1, le=1000),
    min_risk: float = Query(default=0.0, ge=0.0, le=100.0),
    label: str | None = Query(default=None),
    since_id: int | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    """Fetch flagged threat alerts from SQLite."""
    alerts = controller.db.get_alerts(
        limit=limit,
        min_risk=min_risk,
        label=label,
        since_id=since_id,
    )
    return {"count": len(alerts), "alerts": alerts}


@app.delete("/alerts")
def clear_alerts() -> dict[str, str]:
    """Clear persisted alerts and flow event timeline."""
    controller.db.clear()
    controller.engine.reset_metrics()
    return {"status": "cleared"}


@app.get("/stats")
def get_stats(timeline_limit: int = Query(default=300, ge=10, le=2000)) -> dict[str, Any]:
    """Return live capture throughput, aggregate counts, and timeline data."""
    return controller.get_stats_snapshot(timeline_limit=timeline_limit)


@app.post("/replay")
def trigger_replay(req: ReplayRequest) -> dict[str, Any]:
    """Start (or synchronously execute) PCAP replay through the scoring pipeline."""
    if not controller.models_ready():
        raise HTTPException(
            status_code=503,
            detail="Trained models missing in models/. Run `python -m src.train` first.",
        )

    target = Path(req.pcap_path) if req.pcap_path else DEFAULT_SAMPLE_PCAP
    if not target.is_absolute():
        candidate = (PROJECT_ROOT / target).resolve()
        if candidate.exists():
            target = candidate
        else:
            target = (SAMPLE_PCAP_DIR / target.name).resolve()

    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"PCAP file not found: {target}")
    if target.suffix.lower() not in {".pcap", ".pcapng"}:
        raise HTTPException(status_code=400, detail="Only .pcap and .pcapng files are supported.")

    try:
        return controller.start_replay(
            target,
            speed=req.speed,
            clear_previous=req.clear_previous,
            sync=req.sync,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/capture/start")
def start_capture(req: LiveCaptureRequest) -> dict[str, Any]:
    """Start live Npcap sniffing on a selected network interface."""
    if not controller.models_ready():
        raise HTTPException(
            status_code=503,
            detail="Trained models missing in models/. Run `python -m src.train` first.",
        )
    try:
        return controller.start_live_capture(
            req.interface,
            bpf_filter=req.bpf_filter,
            clear_previous=req.clear_previous,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/capture/stop")
def stop_capture() -> dict[str, str]:
    """Stop any active live capture or PCAP replay."""
    controller.stop()
    return {"status": "stopped", "mode": controller.mode}


@app.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket) -> None:
    """Push live telemetry snapshots and newly persisted alerts over WebSocket."""
    await websocket.accept()
    last_alert_id = 0
    existing = controller.db.get_alerts(limit=1)
    if existing:
        last_alert_id = int(existing[0]["id"])

    try:
        while True:
            new_alerts = controller.db.get_alerts(limit=25, since_id=last_alert_id)
            if new_alerts:
                last_alert_id = max(last_alert_id, *(int(a["id"]) for a in new_alerts))
            stats = controller.get_stats_snapshot(timeline_limit=120)
            await websocket.send_json(
                {
                    "stats": {
                        "mode": stats["mode"],
                        "is_running": stats["is_running"],
                        "packets_per_sec": stats["packets_per_sec"],
                        "flows_per_sec": stats["flows_per_sec"],
                        "total_alerts": stats["total_alerts"],
                        "total_flows": stats["total_flows"],
                        "peak_risk_score": stats["peak_risk_score"],
                        "memory_mb": stats["memory_mb"],
                    },
                    "new_alerts": new_alerts,
                }
            )
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return
    except (OSError, RuntimeError):
        return
