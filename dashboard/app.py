"""NetSentinel-ML real-time dark-mode monitoring dashboard (Streamlit + Plotly).

Supports two seamless execution paths:
1. **API-Connected Mode**: talks to ``uvicorn src.api:app`` on ``http://127.0.0.1:8000``.
2. **Standalone 1-Command Mode**: runs directly against local ``models/`` and
   ``data/netsentinel.db`` so ``streamlit run dashboard/app.py`` works out of the
   box without needing Npcap, Administrator rights, or a second terminal.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.capture import (
    DEFAULT_SAMPLE_PCAP,
    PacketEngine,
    generate_sample_pcap,
    is_admin,
    is_npcap_available,
    list_windows_interfaces,
)
from src.inference import (
    DEFAULT_DB_PATH,
    DEFAULT_MODELS_DIR,
    AlertDatabase,
    ThreatDetector,
)

DEFAULT_API_URL = os.getenv("NETSENTINEL_API_URL", "http://127.0.0.1:8000")
SAMPLE_PCAP_DIR = PROJECT_ROOT / "data" / "sample_pcaps"

# Streamlit 1.50+ deprecated use_container_width in favor of width="stretch".
_ST_VER = tuple(int(part) for part in st.__version__.split(".")[:2] if part.isdigit())
_FULL_WIDTH: dict[str, Any] = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}

LABEL_COLORS: dict[str, str] = {
    "Benign": "#10B981",
    "PortScan": "#F59E0B",
    "DDoS": "#F43F5E",
    "BruteForce": "#A855F7",
    "Anomaly": "#22D3EE",
}

st.set_page_config(
    page_title="NetSentinel-ML | Threat Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_dark_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at 12% 10%, #10192e 0%, #090e1a 50%, #060911 100%);
            color: #e5e7eb;
        }
        [data-testid="stSidebar"] {
            background-color: #0b1120;
            border-right: 1px solid #1e293b;
        }
        .ns-header {
            background: linear-gradient(90deg, rgba(17,24,39,0.95), rgba(15,23,42,0.85));
            border: 1px solid #1e293b;
            border-left: 4px solid #22d3ee;
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 18px;
        }
        .ns-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
            letter-spacing: 0.01em;
        }
        .ns-subtitle {
            font-size: 0.9rem;
            color: #94a3b8;
            margin: 4px 0 0 0;
        }
        .ns-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            margin-right: 6px;
        }
        .ns-badge-cyan { background: rgba(34,211,238,0.14); color: #22d3ee; border: 1px solid rgba(34,211,238,0.35); }
        .ns-badge-green { background: rgba(16,185,129,0.14); color: #34d399; border: 1px solid rgba(16,185,129,0.35); }
        .ns-badge-amber { background: rgba(245,158,11,0.14); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }
        .ns-badge-red { background: rgba(244,63,94,0.14); color: #fb7185; border: 1px solid rgba(244,63,94,0.35); }
        div[data-testid="stMetric"] {
            background: rgba(17, 24, 39, 0.85);
            border: 1px solid #1e293b;
            border-radius: 10px;
            padding: 14px 16px;
        }
        div[data-testid="stMetric"] label {
            color: #94a3b8 !important;
            font-size: 0.8rem !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-weight: 700 !important;
        }
        .ns-reason-pill {
            display: inline-block;
            background: rgba(244,63,94,0.12);
            border: 1px solid rgba(244,63,94,0.35);
            color: #fda4af;
            border-radius: 6px;
            padding: 4px 10px;
            margin: 3px 6px 3px 0;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.8rem;
        }
        .stExpander {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid #1e293b !important;
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _api_get(api_url: str, endpoint: str, params: dict[str, Any] | None = None, timeout: float = 0.8) -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}{endpoint}", params=params, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except (httpx.HTTPError, ValueError):
        return None
    return None


def _api_post(api_url: str, endpoint: str, payload: dict[str, Any] | None = None, timeout: float = 3.0) -> tuple[bool, dict[str, Any]]:
    try:
        resp = httpx.post(f"{api_url.rstrip('/')}{endpoint}", json=payload or {}, timeout=timeout)
        data = resp.json() if resp.content else {}
        return (resp.status_code < 400), data
    except (httpx.HTTPError, ValueError) as exc:
        return False, {"detail": str(exc)}


def _api_delete(api_url: str, endpoint: str, timeout: float = 2.0) -> bool:
    try:
        resp = httpx.delete(f"{api_url.rstrip('/')}{endpoint}", timeout=timeout)
        return resp.status_code < 400
    except (httpx.HTTPError, ValueError):
        return False


def _models_exist() -> bool:
    return (
        (DEFAULT_MODELS_DIR / "lgbm_classifier.joblib").exists()
        and (DEFAULT_MODELS_DIR / "iso_forest.joblib").exists()
        and (DEFAULT_MODELS_DIR / "feature_columns.json").exists()
    )


def _load_model_metrics() -> dict[str, Any]:
    meta_path = DEFAULT_MODELS_DIR / "model_metadata.json"
    if not meta_path.exists():
        return {}
    try:
        with meta_path.open("r", encoding="utf-8") as fh:
            return json.load(fh).get("metrics", {})
    except (OSError, json.JSONDecodeError):
        return {}


def _list_local_pcaps() -> list[Path]:
    SAMPLE_PCAP_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        p for p in SAMPLE_PCAP_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".pcap", ".pcapng"}
    )


@st.cache_resource
def _get_local_db() -> AlertDatabase:
    return AlertDatabase(db_path=DEFAULT_DB_PATH)


@st.cache_resource
def _get_local_detector() -> ThreatDetector:
    return ThreatDetector(models_dir=DEFAULT_MODELS_DIR, db_path=DEFAULT_DB_PATH)


def _run_standalone_replay(pcap_path: Path, speed: float = 0.0, clear_previous: bool = False) -> dict[str, Any]:
    db = _get_local_db()
    if clear_previous:
        db.clear()
    detector = _get_local_detector()
    engine = PacketEngine(window_seconds=5.0)
    alerts_created = 0
    flows_scored = 0

    def _on_flows(flows: list[dict[str, Any]]) -> None:
        nonlocal alerts_created, flows_scored
        scored = detector.score_flow_records(flows, persist=True, source_mode="replay")
        flows_scored += len(scored)
        alerts_created += sum(1 for item in scored if item["flagged"])

    metrics = engine.replay_pcap(pcap_path, _on_flows, speed=speed)
    st.session_state["last_replay_pps"] = metrics["packets_per_sec"]
    st.session_state["last_replay_fps"] = metrics["flows_per_sec"]
    return {
        "packets_processed": metrics["packets_processed"],
        "flows_scored": flows_scored,
        "alerts_created": alerts_created,
        "packets_per_sec": metrics["packets_per_sec"],
        "flows_per_sec": metrics["flows_per_sec"],
    }


def _build_timeline_chart(timeline: list[dict[str, Any]], threshold: float) -> go.Figure:
    fig = go.Figure()
    if timeline:
        df = pd.DataFrame(timeline)
        df["seq"] = range(1, len(df) + 1)

        # Subtle connecting line for overall risk trajectory
        fig.add_trace(
            go.Scatter(
                x=df["seq"],
                y=df["risk_score"],
                mode="lines",
                name="Risk Trend",
                line={"color": "rgba(148,163,184,0.35)", "width": 1.6},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        # Color-coded markers by predicted class
        for label in ["Benign", "PortScan", "DDoS", "BruteForce", "Anomaly"]:
            sub = df[df["predicted_label"] == label]
            if sub.empty:
                continue
            hover_text = [
                (
                    f"<b>{row.predicted_label}</b><br>"
                    f"Risk: {row.risk_score:.1f}/100<br>"
                    f"{row.src_ip} → {row.dst_ip}:{row.dst_port} ({row.protocol})<br>"
                    f"Attack Prob: {row.attack_probability:.2f} | Anomaly: {row.anomaly_score:.1f}"
                )
                for row in sub.itertuples()
            ]
            fig.add_trace(
                go.Scatter(
                    x=sub["seq"],
                    y=sub["risk_score"],
                    mode="markers",
                    name=label,
                    marker={
                        "color": LABEL_COLORS.get(label, "#94a3b8"),
                        "size": 9 if label != "Benign" else 6,
                        "line": {"width": 0.6, "color": "#090e1a"},
                    },
                    text=hover_text,
                    hovertemplate="%{text}<extra></extra>",
                )
            )
    else:
        fig.add_annotation(
            text="No flow events recorded yet. Run Sample PCAP Replay from the sidebar.",
            showarrow=False,
            font={"color": "#94a3b8", "size": 14},
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
        )

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#F43F5E",
        line_width=1.5,
        annotation_text=f"Alert Threshold ({threshold:.0f})",
        annotation_font_color="#FDA4AF",
        annotation_position="top left",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17,24,39,0.75)",
        plot_bgcolor="rgba(9,14,26,0.65)",
        margin={"l": 16, "r": 16, "t": 34, "b": 16},
        height=330,
        yaxis={"title": "Risk Score (0–100)", "range": [-4, 105], "gridcolor": "#1e293b"},
        xaxis={"title": "Flow Sequence", "gridcolor": "#1e293b"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig


def _build_distribution_chart(dist: dict[str, int], title: str) -> go.Figure:
    if not dist:
        fig = go.Figure()
        fig.add_annotation(
            text="Awaiting telemetry",
            showarrow=False,
            font={"color": "#94a3b8", "size": 13},
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(17,24,39,0.75)",
            plot_bgcolor="rgba(9,14,26,0.65)",
            height=330,
            margin={"l": 12, "r": 12, "t": 40, "b": 12},
            title={"text": title, "font": {"size": 14, "color": "#e5e7eb"}},
        )
        return fig

    labels = list(dist.keys())
    values = [dist[k] for k in labels]
    colors = [LABEL_COLORS.get(lbl, "#64748b") for lbl in labels]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker={"colors": colors, "line": {"color": "#090e1a", "width": 2}},
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17,24,39,0.75)",
        height=330,
        margin={"l": 12, "r": 12, "t": 40, "b": 12},
        title={"text": title, "font": {"size": 14, "color": "#e5e7eb"}},
        showlegend=False,
    )
    return fig


def _build_shap_bar_chart(shap_details: list[dict[str, Any]]) -> go.Figure:
    features = [item["feature"] for item in reversed(shap_details)]
    vals = [float(item["shap_value"]) for item in reversed(shap_details)]
    colors = ["#F43F5E" if v >= 0 else "#22D3EE" for v in vals]

    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=features,
                orientation="h",
                marker={"color": colors},
                text=[f"{v:+.2f}" for v in vals],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(9,14,26,0.5)",
        height=190,
        margin={"l": 8, "r": 42, "t": 10, "b": 24},
        xaxis={"title": "SHAP contribution toward alert class", "gridcolor": "#1e293b"},
        yaxis={"gridcolor": "#1e293b"},
    )
    return fig


def main() -> None:
    _inject_dark_theme()

    # Sidebar controls
    with st.sidebar:
        st.markdown("### 🛡️ NetSentinel-ML Control")
        api_url = st.text_input("FastAPI URL", value=DEFAULT_API_URL)
        api_health = _api_get(api_url, "/health")
        api_connected = api_health is not None

        if api_connected:
            st.markdown('<span class="ns-badge ns-badge-green">● FastAPI Connected</span>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<span class="ns-badge ns-badge-cyan">● Standalone Replay Mode</span>',
                unsafe_allow_html=True,
            )

        mode = st.radio(
            "Ingestion Mode",
            options=["Sample PCAP Replay Mode", "Live Windows Interface Capture"],
            index=0,
        )
        risk_threshold = st.slider("Alert Risk Threshold", min_value=30, max_value=95, value=65, step=5)
        auto_refresh = st.toggle("Auto-refresh telemetry", value=bool(api_connected and api_health.get("is_running")))

        st.divider()

        if mode == "Sample PCAP Replay Mode":
            local_pcaps = _list_local_pcaps()
            pcap_options = [str(p) for p in local_pcaps]
            if not pcap_options and st.button("Generate Sample PCAP", **_FULL_WIDTH):
                try:
                    out = generate_sample_pcap(DEFAULT_SAMPLE_PCAP)
                    st.success(f"Created {out.name}")
                    st.rerun()
                except (OSError, ImportError, RuntimeError, ValueError) as exc:
                    st.error(f"Could not generate sample PCAP: {exc}")

            selected_pcap = (
                st.selectbox(
                    "Capture File",
                    options=pcap_options,
                    format_func=lambda p: Path(p).name,
                )
                if pcap_options
                else None
            )
            clear_before = st.checkbox("Clear previous history before replay", value=True)
            speed_label = st.selectbox("Replay Speed", ["Instant (Max CPU)", "4x Fast", "1x Real-time"])
            speed_map = {"Instant (Max CPU)": 0.0, "4x Fast": 4.0, "1x Real-time": 1.0}

            if st.button("▶ Run Sample PCAP Replay", type="primary", **_FULL_WIDTH, disabled=selected_pcap is None):
                if api_connected:
                    ok, res = _api_post(
                        api_url,
                        "/replay",
                        {
                            "pcap_path": selected_pcap,
                            "speed": speed_map[speed_label],
                            "clear_previous": clear_before,
                            "sync": speed_map[speed_label] == 0.0,
                        },
                        timeout=30.0,
                    )
                    if ok:
                        st.success(
                            f"Replay finished: {res.get('flows_scored', 0)} flows, "
                            f"{res.get('alerts_created', 0)} alerts."
                            if res.get("status") == "completed"
                            else "Replay started in background."
                        )
                        st.rerun()
                    else:
                        st.error(res.get("detail", "Replay failed."))
                else:
                    if not _models_exist():
                        st.error("Models missing in `models/`. Run `python -m src.train` first.")
                    else:
                        with st.spinner("Replaying PCAP through LightGBM + IsolationForest + SHAP..."):
                            summary = _run_standalone_replay(
                                Path(selected_pcap),
                                speed=speed_map[speed_label],
                                clear_previous=clear_before,
                            )
                        st.success(
                            f"Scored {summary['flows_scored']} flows ({summary['packets_processed']} packets) "
                            f"→ {summary['alerts_created']} threats flagged."
                        )
                        st.rerun()
        else:
            npcap_ok = bool(api_health.get("npcap_available")) if api_connected else is_npcap_available()
            admin_ok = bool(api_health.get("is_admin")) if api_connected else is_admin()
            st.markdown(
                (
                    '<span class="ns-badge ns-badge-green">Npcap Ready</span>'
                    if npcap_ok
                    else '<span class="ns-badge ns-badge-amber">Npcap Missing</span>'
                )
                + (
                    '<span class="ns-badge ns-badge-green">Admin</span>'
                    if admin_ok
                    else '<span class="ns-badge ns-badge-amber">Standard User</span>'
                ),
                unsafe_allow_html=True,
            )

            iface_payload = _api_get(api_url, "/interfaces") if api_connected else None
            ifaces = iface_payload.get("interfaces", []) if iface_payload else list_windows_interfaces()
            iface_names = [i["name"] for i in ifaces]
            iface_labels = {
                i["name"]: f"{i['name']} ({', '.join(i['ips'][:1]) or i.get('description', '')[:28]})"
                for i in ifaces
            }

            selected_iface = (
                st.selectbox(
                    "Windows Adapter",
                    options=iface_names,
                    format_func=lambda n: iface_labels.get(n, n),
                )
                if iface_names
                else None
            )
            col_start, col_stop = st.columns(2)
            with col_start:
                if st.button("▶ Start", type="primary", **_FULL_WIDTH, disabled=not api_connected or not selected_iface):
                    ok, res = _api_post(api_url, "/capture/start", {"interface": selected_iface})
                    if ok:
                        st.success(f"Capturing on {selected_iface}")
                        st.rerun()
                    else:
                        st.error(res.get("detail", "Could not start live capture."))
            with col_stop:
                if st.button("■ Stop", **_FULL_WIDTH, disabled=not api_connected):
                    _api_post(api_url, "/capture/stop")
                    st.rerun()

            if not api_connected:
                st.info("Live Windows capture requires running `uvicorn src.api:app` in an Administrator PowerShell with Npcap installed.")

        st.divider()
        if st.button("🗑 Clear Alert History", **_FULL_WIDTH):
            if api_connected:
                _api_delete(api_url, "/alerts")
            else:
                _get_local_db().clear()
                st.session_state.pop("last_replay_pps", None)
                st.session_state.pop("last_replay_fps", None)
            st.rerun()

    # Load telemetry + alerts from API or local SQLite.
    if api_connected:
        stats = _api_get(api_url, "/stats", params={"timeline_limit": 400}) or {}
        alerts_resp = _api_get(api_url, "/alerts", params={"limit": 150, "min_risk": risk_threshold}) or {}
        alerts = alerts_resp.get("alerts", [])
        model_metrics = stats.get("model_metrics", {})
    else:
        db = _get_local_db()
        db_stats = db.get_stats()
        stats = {
            **db_stats,
            "mode": "standalone",
            "is_running": False,
            "packets_per_sec": st.session_state.get("last_replay_pps", 0.0),
            "flows_per_sec": st.session_state.get("last_replay_fps", 0.0),
            "timeline": db.get_recent_events(limit=400),
            "memory_mb": 0.0,
            "models_ready": _models_exist(),
        }
        alerts = db.get_alerts(limit=150, min_risk=risk_threshold)
        model_metrics = _load_model_metrics()

    # Header banner
    state_label = "LIVE" if stats.get("mode") == "live" and stats.get("is_running") else (
        "REPLAYING" if stats.get("mode") == "replay" and stats.get("is_running") else "READY"
    )
    badge_cls = "ns-badge-red" if state_label == "LIVE" else ("ns-badge-amber" if state_label == "REPLAYING" else "ns-badge-cyan")
    st.markdown(
        f"""
        <div class="ns-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <p class="ns-title">🛡️ NetSentinel-ML Threat Monitor</p>
                    <p class="ns-subtitle">Hybrid LightGBM + Isolation Forest Intrusion Detection with Per-Alert SHAP Explanations</p>
                </div>
                <div>
                    <span class="ns-badge {badge_cls}">{state_label}</span>
                    <span class="ns-badge ns-badge-green">Threshold &gt; {risk_threshold}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not stats.get("models_ready", True):
        st.warning("Models not found in `models/`. Run `python -m src.train` to generate LightGBM, Isolation Forest, and schema artifacts.")

    # KPI Row
    critical_count = sum(1 for a in alerts if float(a.get("risk_score", 0)) >= 85.0)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Packets / sec", f"{float(stats.get('packets_per_sec', 0)):,.1f}", f"{int(stats.get('total_packets', 0)):,} total")
    k2.metric("Flows / sec", f"{float(stats.get('flows_per_sec', 0)):,.1f}", f"{int(stats.get('total_flows', 0)):,} scored")
    k3.metric("Flagged Threats", f"{len(alerts):,}", f"{critical_count} critical (≥85)")
    k4.metric("Peak Risk Score", f"{float(stats.get('peak_risk_score', 0)):.1f} / 100", f"avg {float(stats.get('avg_risk_score', 0)):.1f}")

    # Visual Row
    c_left, c_right = st.columns([2.25, 1.0])
    with c_left:
        st.plotly_chart(
            _build_timeline_chart(stats.get("timeline", []), threshold=float(risk_threshold)),
            **_FULL_WIDTH,
        )
    with c_right:
        alert_dist = stats.get("alert_distribution") or {}
        flow_dist = stats.get("label_distribution") or {}
        dist_to_plot = alert_dist if alert_dist else flow_dist
        chart_title = "Threat Alert Breakdown" if alert_dist else "Flow Class Mix"
        st.plotly_chart(
            _build_distribution_chart(dist_to_plot, title=chart_title),
            **_FULL_WIDTH,
        )

    # Alert Feed & Expandable SHAP Explanations
    st.markdown("### 🚨 Alert Feed & SHAP Explanations")
    f1, f2 = st.columns([1, 2])
    with f1:
        label_filter = st.selectbox("Filter Threat Class", ["All", "PortScan", "DDoS", "BruteForce", "Anomaly"])
    with f2:
        ip_search = st.text_input("Search IP or Port", placeholder="e.g. 192.168.1.210 or 22")

    filtered_alerts = alerts
    if label_filter != "All":
        filtered_alerts = [a for a in filtered_alerts if a.get("predicted_label") == label_filter]
    if ip_search.strip():
        needle = ip_search.strip().lower()
        filtered_alerts = [
            a
            for a in filtered_alerts
            if needle in str(a.get("src_ip", "")).lower()
            or needle in str(a.get("dst_ip", "")).lower()
            or needle in str(a.get("dst_port", ""))
        ]

    if not filtered_alerts:
        st.info("No alerts match the current threshold/filter. Click **Run Sample PCAP Replay** in the sidebar to inspect live detections.")
    else:
        table_rows = [
            {
                "ID": a["id"],
                "Timestamp": str(a["timestamp"])[:19].replace("T", " "),
                "Class": a["predicted_label"],
                "Risk": a["risk_score"],
                "Attack Prob": f"{a['attack_probability'] * 100:.1f}%",
                "Anomaly": a["anomaly_score"],
                "Source": f"{a['src_ip']}:{a['src_port']}",
                "Target": f"{a['dst_ip']}:{a['dst_port']}",
                "Proto": a["protocol"],
                "Top Reason": a["shap_reasons"][0] if a["shap_reasons"] else "—",
            }
            for a in filtered_alerts
        ]
        st.dataframe(
            pd.DataFrame(table_rows),
            **_FULL_WIDTH,
            hide_index=True,
        )

        st.markdown("#### 🔍 Top Alert SHAP Breakdowns")
        for alert in filtered_alerts[:10]:
            header = (
                f"[{alert['predicted_label']}] Risk {alert['risk_score']:.1f}/100  |  "
                f"{alert['src_ip']}:{alert['src_port']} → {alert['dst_ip']}:{alert['dst_port']} ({alert['protocol']})"
            )
            with st.expander(header, expanded=False):
                left, right = st.columns([1.1, 1.0])
                with left:
                    st.markdown(
                        f"**Supervised Class:** `{alert['supervised_label']}` &nbsp;|&nbsp; "
                        f"**Attack Prob:** `{alert['attack_probability']*100:.1f}%` &nbsp;|&nbsp; "
                        f"**IsolationForest Score:** `{alert['anomaly_score']:.1f}/100`"
                    )
                    pills = "".join(
                        f'<span class="ns-reason-pill">{reason}</span>' for reason in alert.get("shap_reasons", [])
                    )
                    st.markdown(f"**Top Contributing Features:**<br>{pills}", unsafe_allow_html=True)
                    with st.popover("View Raw 14-Feature Flow Vector"):
                        st.json(alert.get("features", {}))
                with right:
                    details = alert.get("shap_details", [])
                    if details:
                        st.plotly_chart(_build_shap_bar_chart(details), **_FULL_WIDTH, key=f"shap_{alert['id']}")

    # Model benchmark footer
    if model_metrics:
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.caption(f"**Model F1 (weighted):** `{model_metrics.get('f1_weighted', '—')}`")
        m2.caption(f"**Precision / Recall:** `{model_metrics.get('precision_weighted', '—')} / {model_metrics.get('recall_weighted', '—')}`")
        m3.caption(f"**CPU Latency:** `{model_metrics.get('latency_per_1000_rows_ms', '—')} ms / 1k rows`")
        ram_txt = f"{stats.get('memory_mb', 0):.1f} MB" if stats.get("memory_mb") else "Standalone"
        m4.caption(f"**Backend RAM:** `{ram_txt}`")

    if auto_refresh:
        time.sleep(2.0)
        st.rerun()


if __name__ == "__main__":
    main()
