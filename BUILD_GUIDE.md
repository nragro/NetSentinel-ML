# NetSentinel-ML Build Guide (Windows 10 Pro)

> **Target Environment:** Windows 10 Pro | 16GB RAM | CPU-Optimized Inference (LightGBM + Isolation Forest + SHAP)  
> **Goal:** Production-grade local network threat detector with live sniffing, `.pcap` replay mode, explainable alerts, and a real-time dashboard.

---

## 1. Windows 10 Pro Prerequisites

1. **Install Npcap:** Download and install [Npcap](https://npcap.com) (check **"Install Npcap in WinPcap API-compatible Mode"** during setup).
2. **Python Version:** Python 3.11+ is recommended (environment markers in `requirements.txt` install the exact pinned versions on Python 3.11–3.12 and wheel-compatible versions on Python 3.13–3.15).
3. **Run Terminal as Administrator:** Live packet sniffing on Windows requires an elevated PowerShell or Windows Terminal. `.pcap` replay mode does **not** require admin rights or Npcap.

---

## 2. Project Directory Structure

```text
netsentinel-ml/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Automated pytest + linting on push
├── data/
│   ├── raw/                       # Place CIC-IDS2017 / UNSW-NB15 CSVs here
│   ├── sample_pcaps/              # Small sample .pcap files for instant demo/testing
│   └── netsentinel.db             # Local SQLite alert storage (gitignored)
├── models/
│   ├── lgbm_classifier.joblib     # Supervised attack classifier
│   ├── iso_forest.joblib          # Unsupervised zero-day anomaly detector
│   ├── feature_columns.json       # Exact feature schema lock
│   ├── model_metadata.json        # Class mapping, ISO calibration, metrics
│   └── shap_summary.json          # Global & per-class mean |SHAP| summary
├── src/
│   ├── __init__.py
│   ├── capture.py                 # Live Npcap sniffer & .pcap file reader (Scapy)
│   ├── features.py                # Flow aggregator & feature extractor
│   ├── train.py                   # Model training, evaluation & SHAP export
│   ├── inference.py               # Hybrid scoring engine + SHAP reason generator
│   ├── baseline.py                # 10-minute local traffic calibration
│   └── api.py                     # FastAPI backend + WebSocket/REST endpoints
├── dashboard/
│   └── app.py                     # Streamlit real-time monitoring UI
├── tests/
│   ├── test_features.py           # Unit tests for flow feature extraction
│   └── test_inference.py          # Tests for model predictions & SHAP output
├── .gitignore
├── requirements.txt
├── README.md
└── BUILD_GUIDE.md
```

---

## 3. Environment Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 4. Verification & Testing Checklist

1. **Train Baseline / Demo Models:**
   ```powershell
   python -m src.train
   ```
   Confirm `models/lgbm_classifier.joblib`, `models/iso_forest.joblib`, and `models/feature_columns.json` are generated.

2. **Generate Sample Capture (optional if already present):**
   ```powershell
   python -m src.capture --generate-sample data/sample_pcaps/sample_traffic.pcap
   ```

3. **Run Unit Tests:**
   ```powershell
   pytest tests/ -v
   ```

4. **Test Safe Attack Simulation Locally (Self-Loopback):**
   - Terminal 1 (Administrator PowerShell):
     ```powershell
     uvicorn src.api:app --host 127.0.0.1 --port 8000
     ```
   - Terminal 2:
     ```powershell
     streamlit run dashboard/app.py
     ```
   - Terminal 3:
     ```powershell
     1..50 | ForEach-Object { Test-NetConnection -ComputerName 127.0.0.1 -Port $_ -WarningAction SilentlyContinue }
     ```

5. **Check RAM & CPU Footprint:**
   Open Windows Task Manager (`Ctrl+Shift+Esc`) and confirm Python processes remain well under 500–800 MB RAM.

---

## 5. GitHub Push Workflow

```powershell
git init
git add .
git commit -m "feat: initial NetSentinel-ML real-time network intrusion detector"
git branch -M main
git push -u origin main
```
