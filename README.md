# NetSentinel-ML: Real-Time Network Anomaly & Intrusion Sentinel

Production-grade local network threat detector optimized for **Windows 10 Pro (16GB RAM, CPU-only inference)** combining **LightGBM**, **Isolation Forest**, and **SHAP** explainability with both live Npcap sniffing and zero-setup `.pcap` replay mode.

> *Tip: Record a 10-second GIF of the Streamlit dashboard catching a simulated port scan (`1..50 | ForEach-Object { Test-NetConnection 127.0.0.1 -Port $_ }`) and embed it here (`![Demo](docs/demo.gif)`).*

---

## Architecture

```mermaid
flowchart LR
    A["Live Traffic (Npcap)<br/>or Sample .pcap Replay"] --> B["PacketEngine<br/>(src/capture.py)"]
    B --> C["FlowAggregator<br/>5-Tuple Sliding Window<br/>(src/features.py)"]
    C --> D["14 Locked Features<br/>(feature_columns.json)"]
    D --> E["LightGBM Classifier<br/>(Known Attacks)"]
    D --> F["Isolation Forest<br/>(Zero-Day Anomalies)"]
    E --> G["Hybrid Risk Score<br/>0-100"]
    F --> G
    G -- "risk_score > 65" --> H["SHAP TreeExplainer<br/>Top 3 Human-Readable Reasons"]
    G --> I["SQLite WAL Store<br/>(data/netsentinel.db)"]
    H --> I
    I --> J["FastAPI Backend + WS<br/>(src/api.py)"]
    J --> K["Streamlit + Plotly UI<br/>(dashboard/app.py)"]
```

---

## 1-Command Replay Mode (No Npcap or Admin Rights Required)

Try the dashboard instantly offline using the bundled synthetic sample capture (`data/sample_pcaps/sample_traffic.pcap`):

```powershell
# 1. Create virtual environment & install dependencies
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Train baseline models & generate sample capture (first time only)
python -m src.train
python -m src.capture --generate-sample data/sample_pcaps/sample_traffic.pcap

# 3. Launch the dark-mode dashboard directly (standalone replay mode)
streamlit run dashboard/app.py
```

Click **Run Sample PCAP Replay** in the sidebar to see benign DNS/HTTPS flows separated from simulated **PortScan**, **DDoS**, and **BruteForce** threats with expandable SHAP feature attribution charts.

---

## Full Live Windows 10 Capture Setup

1. Install [Npcap](https://npcap.com) with **"Install Npcap in WinPcap API-compatible Mode"** checked.
2. Open **Windows Terminal / PowerShell as Administrator**.
3. Start the FastAPI backend and Streamlit dashboard in two terminals:

```powershell
# Terminal 1: FastAPI backend (REST + WebSocket)
uvicorn src.api:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit dashboard (auto-connects to FastAPI)
streamlit run dashboard/app.py
```

4. Optional local baseline calibration (10-minute normal LAN profiling to suppress false positives):

```powershell
python -m src.baseline --duration 600
```

5. Safe localhost port-scan test (Terminal 3):

```powershell
1..50 | ForEach-Object { Test-NetConnection -ComputerName 127.0.0.1 -Port $_ -WarningAction SilentlyContinue }
```

---

## Hardware Benchmark (CPU-Only)

| Metric | Target Environment | Measured Value |
| :--- | :--- | :--- |
| OS / Memory | Windows 10 Pro, 16GB RAM | Windows, 15.9 GB RAM (Python 3.15.2) |
| Supervised Model | LightGBM (`n_jobs=-1`) | Weighted F1: `0.9996`, ROC-AUC: `1.0000` (synthetic baseline) |
| Unsupervised Model | Isolation Forest (Benign-only) | Trained on 5,760 benign flows |
| Inference Throughput | CPU-only batch scoring | `54.99 ms / 1,000 rows` (~`18,185 flows/sec`) |
| Process Memory | Python backend + ML + SHAP | `251.6 MB` working set |

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, model readiness, Npcap & Admin flags |
| `GET` | `/interfaces` | Windows network adapters (`get_windows_if_list()`) |
| `GET` | `/pcaps` | Available `.pcap`/`.pcapng` files in `data/sample_pcaps/` |
| `GET` | `/alerts` | Filterable threat alerts with top-3 SHAP explanations |
| `DELETE` | `/alerts` | Clear alert history and flow timeline |
| `GET` | `/stats` | Throughput KPIs, risk timeline, label distribution, RAM MB |
| `POST` | `/replay` | Replay a `.pcap` file (`sync: true` supported) |
| `POST` | `/capture/start` | Start live Npcap capture on selected interface |
| `POST` | `/capture/stop` | Stop active capture or replay |
| `WS` | `/ws/alerts` | Real-time telemetry & alert push stream |

---

## Running Tests & Training on Real Datasets

Drop **CIC-IDS2017** (or schema-compatible) CSV files into `data/raw/` and run `python -m src.train`. Without CSVs in `data/raw/`, training automatically generates a realistic synthetic fallback dataset so everything runs out of the box.

```powershell
pytest tests/ -v
```

See [BUILD_GUIDE.md](BUILD_GUIDE.md) for the complete phase-by-phase build guide and Windows troubleshooting checklist.
