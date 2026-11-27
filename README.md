# AI-Powered Predictive Threat Intelligence Platform

Real-time network intrusion detection and prevention for banking and IT environments, built as my final-year BEng (Hons) Computer Networking & Cloud Security dissertation at London Metropolitan University.

The platform captures live network traffic, extracts CIC-IDS2017 flow features, classifies each flow with a trained machine-learning model, and responds automatically. It blocks malicious IPs, raises alerts and streams everything to a live web dashboard.

---

## Key Features

| Area | What it does |
|---|---|
| **Packet capture** | Real-time capture with Scapy, extracting 78 CIC-IDS2017 flow features per connection |
| **ML detection** | Gradient Boosting classifier trained on CIC-IDS2017 (13 attack types), compared against Random Forest and Extra Trees |
| **IPS** | Automatic IP blocking through Windows Firewall (PowerShell) or iptables on Linux |
| **WAF** | HTTP request inspection middleware with a dedicated WAF model for SQLi, XSS and similar attacks |
| **Live dashboard** | Flask + Socket.IO dashboard showing connections, threats, blocked IPs and DNS activity in real time |
| **Alerting** | Email, Telegram and Discord alerts with traffic-spike and sustained-attack detection |
| **SIEM export** | CEF, LEEF and JSON events over syslog (UDP, TCP or TLS) |
| **Persistence** | SQLite storage for flows, alerts, blocked IPs and DNS history |
| **Online learning** | Incremental model updates with SGD `partial_fit` |
| **Access control** | Multi-user login with admin/viewer roles, PBKDF2 password hashing and login lockout |

## Model Results

Trained on 50,000 CIC-IDS2017 records (13 attack types, 78 features):

| Model | Accuracy | F1-score | Training time |
|---|---|---|---|
| **Gradient Boosting** (selected) | 99.86% | 0.9986 | 292 s |
| Random Forest | 99.76% | 0.9976 | 22 s |
| Extra Trees | 99.54% | 0.9954 | 8 s |

The selected model reaches precision 0.9982, recall 0.9990 and ROC-AUC 0.9999, and classifies about 79,900 flows per second.

## Architecture

```
Network traffic ──► Scapy capture ──► Feature extraction (78 features)
                                              │
                                              ▼
                                  Gradient Boosting classifier
                                              │
              ┌───────────────┬───────────────┼───────────────┬───────────────┐
              ▼               ▼               ▼               ▼               ▼
         IPS blocking    Live dashboard    Alerts        SQLite history   SIEM export
       (Firewall/iptables) (Socket.IO)  (Email/Telegram/Discord)        (CEF/LEEF/JSON)
```

## Project Structure

```
app.py                Flask web app, dashboard, API and Socket.IO live feed
packet_capture.py     Real-time packet capture and CIC-IDS2017 feature extraction
train_pipeline.py     Standalone training pipeline with full evaluation
generate_dataset.py   Augments under-represented attack classes in the dataset
waf_middleware.py     Web Application Firewall request inspection
waf_model.py          Dedicated WAF model trainer
alerts.py             Multi-channel alerting and spike detection
database.py           SQLite persistence
siem.py               SIEM integration (CEF / LEEF / JSON over syslog)
online_learning.py    Incremental model updates
linux_compat.py       Cross-platform monitoring and IP blocking
users.py              Multi-user authentication and roles
device_info.py        Local device and network information
templates/            Dashboard HTML templates
models/               Trained model, scaler, feature list and metrics
```

## Getting Started

**Requirements:** Python 3.10+, and [Npcap](https://npcap.com/) on Windows for packet capture.

```bash
git clone https://github.com/shamilmohamed-net/threat-intelligence-platform.git
cd threat-intelligence-platform
python -m venv venv
venv\Scripts\activate          # Windows  (Linux: source venv/bin/activate)
pip install -r requirements.txt

copy alert_config.example.json alert_config.json   # Linux: cp
python app.py
```

Then open http://127.0.0.1:5000.

- **Run as Administrator (Windows) or root (Linux).** Packet capture and firewall blocking need it.
- **First run:** an `admin` account is created with a random password, shown once in the console. To choose your own, set the `ADMIN_PASSWORD` environment variable before the first run.

### Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `NETWORK_MONITOR_HOST` | `127.0.0.1` | Interface the dashboard listens on |
| `NETWORK_MONITOR_PORT` | `5000` | Dashboard port |
| `FLASK_SECRET` | random per start | Session signing key (set it to keep sessions across restarts) |
| `CORS_ORIGINS` | localhost only | Comma-separated origins allowed to open the live feed |
| `ADMIN_PASSWORD` | random | Password for the first admin account |

### Retraining the model

The CIC-IDS2017 dataset is not included because of its size. Download it from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html), place the CSV files in `datasets/`, then run:

```bash
python generate_dataset.py
python train_pipeline.py --dataset datasets/cicids_augmented.csv
```

## Security Notes

- Credentials (`alert_config.json`, the user database and keys) are excluded from the repository by `.gitignore`.
- There are no default passwords. The first admin password is random, or taken from `ADMIN_PASSWORD`.
- The live WebSocket feed only accepts connections from logged-in users.
- By default the dashboard listens only on localhost. Exposing it to a network should be done behind HTTPS.

## Tech Stack

Python · Flask · Flask-SocketIO · Scapy · scikit-learn · pandas · NumPy · SQLite · psutil

---

**Author:** Mohamed Shamil, BEng (Hons) Computer Networking & Cloud Security, London Metropolitan University
[Portfolio](https://shamilmohamed-net.github.io) · [LinkedIn](https://www.linkedin.com/in/shamil-sham-1082a92a3)
