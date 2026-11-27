# app.py — Complete Network Monitor + ML Dashboard

from flask import Flask, render_template, render_template_string, jsonify, request, session, redirect, url_for
from flask_socketio import SocketIO, emit
import json
import os
import socket
import sys
import threading
import time
import subprocess
import ipaddress
from datetime import datetime
from pathlib import Path
from collections import deque
from typing import Any, Dict, List, Optional, Tuple
import re
import warnings
warnings.filterwarnings("ignore")

try:
    # Avoid Windows cp1252 console crashes when printing emoji log lines.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np

try:
    import joblib
    import pandas as pd
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                                  f1_score, precision_score, recall_score, roc_auc_score)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    ML_DEPS_OK = True
except ImportError:
    ML_DEPS_OK = False

# Console spam: set NETWORK_MONITOR_VERBOSE=1 to log every DNS line
VERBOSE = os.environ.get("NETWORK_MONITOR_VERBOSE", "").lower() in ("1", "true", "yes")
MONITOR_HOST = os.environ.get("NETWORK_MONITOR_HOST", "127.0.0.1")
MONITOR_PORT = int(os.environ.get("NETWORK_MONITOR_PORT", "5000"))

import secrets
import hashlib
from functools import wraps

# ── New feature modules ───────────────────────────────────────────────────────
import database          # Feature 1: SQLite persistence
import online_learning   # Feature 2: incremental ML updates
import siem              # Feature 7: SIEM/CEF export
import linux_compat      # Feature 4/6: cross-platform blocking + Linux compat
import users as _users   # Feature 5: multi-user RBAC

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET", secrets.token_hex(32))
app.config["SESSION_COOKIE_SECURE"] = MONITOR_HOST not in ("127.0.0.1", "localhost")
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
_cors_default = "http://127.0.0.1:5000,http://localhost:5000"
_CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", _cors_default).split(",") if o.strip()]
socketio = SocketIO(app, cors_allowed_origins=_CORS_ORIGINS, async_mode="threading",
                   ping_timeout=60, ping_interval=25,
                   transports=["websocket", "polling"])

# ── Auth — delegated to users.py (multi-user RBAC) ───────────────────────────
login_required     = _users.login_required
api_login_required = _users.api_login_required
admin_required     = _users.admin_required

print("=" * 60)
print("🔒 THREAT INTEL AI - COMPLETE SECURITY PLATFORM")
print("=" * 60)

# Live snapshot
tcp_sessions: list = []
udp_endpoints: list = []
domains: list = []
conn_lock = threading.Lock()
total_domains = 0
previous_dns_keys = set()
_last_powershell_empty_err: Optional[str] = None

DNS_POLL_INTERVAL = 2.0
NETWORK_POLL_INTERVAL = 1.0
IPS_ENABLED = os.environ.get("NETWORK_IPS_ENABLED", "").lower() in ("1", "true", "yes")
IPS_MIN_HITS = int(os.environ.get("NETWORK_IPS_MIN_HITS", "3"))
IPS_RULE_PREFIX = os.environ.get("NETWORK_IPS_RULE_PREFIX", "ThreatIntelAI")

# ML
threat_detector: Optional["ThreatDetector"] = None
ml_load_error: Optional[str] = None
ml_training_lock = threading.Lock()
ml_training_state: str = "idle"
ML_LOG_MAX = 600
ml_training_log: deque = deque(maxlen=ML_LOG_MAX)
DATASET_CSV = Path("datasets") / "real_cicids_balanced.csv"

# Attack distribution from dataset
attack_distribution = {}
total_records = 0
attack_count = 0
network_threat_hits: Dict[str, int] = {}
network_blocked_ips: Dict[str, Dict[str, Any]] = {}
ips_lock = threading.Lock()
_MAX_TRACKED_IPS = 10_000  # prevent unbounded memory growth

def _evict_oldest(d: dict, max_size: int) -> None:
    """Drop the oldest 10 % of entries when the dict hits max_size. Must be called under ips_lock."""
    if len(d) >= max_size:
        for k in list(d.keys())[:max_size // 10]:
            d.pop(k, None)


class ThreatDetector:
    def __init__(self, model: Any, scaler: Any, features: List[str]) -> None:
        self.model = model
        self.scaler = scaler
        self.features = features

    def predict_from_network_flow(self, flow_data: Dict[str, Any]) -> Dict[str, Any]:
        feature_vector: List[float] = []
        for feature in self.features:
            if feature in flow_data and flow_data[feature] is not None and flow_data[feature] != "":
                feature_vector.append(float(flow_data[feature]))
            else:
                feature_vector.append(0.0)
        X = np.array(feature_vector, dtype=np.float64).reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        prediction = self.model.predict(X_scaled)[0]
        probability = self.model.predict_proba(X_scaled)[0]
        threat_probability = float(probability[1])
        if threat_probability >= 0.8:
            threat_level = "CRITICAL"
        elif threat_probability >= 0.6:
            threat_level = "HIGH"
        elif threat_probability >= 0.4:
            threat_level = "MEDIUM"
        elif threat_probability >= 0.2:
            threat_level = "LOW"
        else:
            threat_level = "NORMAL"
        return {
            "is_threat": bool(prediction == 1),
            "threat_probability": threat_probability,
            "confidence": float(max(probability) * 100),
            "threat_level": threat_level,
            "prediction": "ATTACK" if prediction == 1 else "BENIGN",
        }


def load_attack_distribution():
    global attack_distribution, total_records, attack_count
    try:
        if DATASET_CSV.is_file():
            df = pd.read_csv(DATASET_CSV)
            df['is_attack'] = (df['attack_label'] != 'BENIGN').astype(int)
            total_records = len(df)
            attack_count = int(df['is_attack'].sum())
            attack_distribution = df[df['is_attack'] == 1]['attack_label'].value_counts().to_dict()
            print(f"✅ Loaded attack distribution: {len(attack_distribution)} attack types")
    except Exception as e:
        print(f"⚠️ Could not load attack distribution: {e}")


def _parse_endpoint(endpoint: str) -> Tuple[Optional[int], Optional[str]]:
    if not endpoint or ":" not in endpoint:
        return None, None
    _host, _, port_s = endpoint.rpartition(":")
    try:
        return int(port_s), _host
    except ValueError:
        return None, None


def _flow_features_tcp(row: Dict[str, Any], feature_names: List[str]) -> Dict[str, float]:
    d = {fn: 0.0 for fn in feature_names}
    sp, _ = _parse_endpoint(str(row.get("local") or ""))
    dp, _ = _parse_endpoint(str(row.get("remote") or ""))
    if "source_port" in d and sp is not None:
        d["source_port"] = float(sp)
    if "destination_port" in d and dp is not None:
        d["destination_port"] = float(dp)
    return d


def _flow_features_udp(row: Dict[str, Any], feature_names: List[str]) -> Dict[str, float]:
    d = {fn: 0.0 for fn in feature_names}
    sp, _ = _parse_endpoint(str(row.get("local") or ""))
    if "source_port" in d and sp is not None:
        d["source_port"] = float(sp)
    return d


def _extract_remote_ip(endpoint: str) -> Optional[str]:
    if not endpoint:
        return None
    host = endpoint.rsplit(":", 1)[0].strip()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    return host or None


def _is_block_candidate_ip(value: str) -> bool:
    try:
        addr = ipaddress.ip_address(value)
    except Exception:
        return False
    if addr.is_loopback or addr.is_private or addr.is_link_local or addr.is_multicast:
        return False
    if addr.is_unspecified or addr.is_reserved:
        return False
    return True


def _block_remote_ip(ip: str) -> bool:
    """Block ip in BOTH inbound and outbound directions (Feature 4)."""
    if not IPS_ENABLED:
        return False
    try:
        ipaddress.ip_address(ip)  # validate
    except ValueError:
        return False
    return linux_compat.block_ip(ip, IPS_RULE_PREFIX, direction="both")


def _record_network_block(ip: str, reason: str, confidence: float, threat_probability: float) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with ips_lock:
        rec = network_blocked_ips.get(ip)
        if rec is None:
            network_blocked_ips[ip] = {
                "ip": ip,
                "count": 1,
                "reason": reason,
                "confidence": round(float(confidence), 2),
                "threat_probability": round(float(threat_probability), 4),
                "first_seen": now,
                "last_seen": now,
            }
        else:
            rec["count"] = int(rec.get("count", 0)) + 1
            rec["reason"] = reason
            rec["confidence"] = round(float(confidence), 2)
            rec["threat_probability"] = round(float(threat_probability), 4)
            rec["last_seen"] = now
    # Persist to DB and SIEM
    database.log_blocked_ip(ip, reason, confidence, threat_probability, direction="both")
    siem.send_ip_blocked(ip, reason, direction="both")


def _network_ips_snapshot() -> Dict[str, Any]:
    with ips_lock:
        rows = sorted(network_blocked_ips.values(), key=lambda x: x.get("last_seen", ""), reverse=True)
        return {"blocked_network_count": len(rows), "blocked_network_ips": rows[:100]}


def try_load_ml_model() -> None:
    global threat_detector, ml_load_error
    threat_detector = None
    ml_load_error = None
    if not ML_DEPS_OK:
        ml_load_error = "ML libraries missing"
        return
    mp = Path("models") / "best_threat_model.pkl"
    sp = Path("models") / "scaler.pkl"
    fp = Path("models") / "feature_names.txt"
    if not (mp.is_file() and sp.is_file() and fp.is_file()):
        ml_load_error = "No trained model yet — use Train button"
        return
    try:
        model = joblib.load(mp)
        scaler = joblib.load(sp)
        with open(fp, encoding="utf-8") as f:
            feature_names = [line.strip() for line in f if line.strip()]
        threat_detector = ThreatDetector(model, scaler, feature_names)
        ml_load_error = None
    except Exception as e:
        ml_load_error = str(e)
        threat_detector = None


def _ml_log(line: str) -> None:
    with ml_training_lock:
        ml_training_log.append(line)


def _run_ml_training_sync() -> None:
    global ml_training_state, attack_distribution, total_records, attack_count
    import warnings
    warnings.filterwarnings("ignore")
    if not ML_DEPS_OK:
        raise RuntimeError("ML dependencies not installed")
    if not DATASET_CSV.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET_CSV}")

    # ── 1. Load & inspect dataset ────────────────────────────────────────────
    _ml_log("Loading dataset…")
    df = pd.read_csv(DATASET_CSV)
    df["is_attack"] = (df["attack_label"] != "BENIGN").astype(int)
    total_records = len(df)
    attack_count = int(df["is_attack"].sum())
    attack_distribution = df[df["is_attack"] == 1]["attack_label"].value_counts().to_dict()
    attack_types = len(attack_distribution)
    class_ratio = attack_count / total_records
    _ml_log(f"Rows: {total_records:,} | Attacks: {attack_count:,} ({class_ratio:.1%}) | Types: {attack_types}")
    _ml_log(f"Attack breakdown: {dict(list(attack_distribution.items())[:5])}")

    # ── 2. Feature selection & data quality ──────────────────────────────────
    exclude_cols = ["flow_id", "source_ip", "destination_ip", "timestamp", "attack_label", "is_attack"]
    feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
    _ml_log(f"Features: {len(feature_cols)}")

    X = df[feature_cols].copy()
    nan_count = int(X.isna().sum().sum())
    inf_count = int(np.isinf(X.values).sum())
    if nan_count or inf_count:
        _ml_log(f"Data quality: {nan_count} NaNs, {inf_count} Infs → replaced with 0")
    X = X.fillna(0).replace([np.inf, -np.inf], 0).clip(-1e15, 1e15)
    y = df["is_attack"]

    # ── 3. Class imbalance handling ──────────────────────────────────────────
    use_balanced = class_ratio < 0.15 or class_ratio > 0.85
    cw = "balanced" if use_balanced else None
    if use_balanced:
        _ml_log(f"Class imbalance detected → class_weight='balanced' for tree models")

    # ── 4. Train / test split & scaling ─────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    _ml_log(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    # ── 5. Multi-model competition ───────────────────────────────────────────
    candidates = [
        ("Gradient Boosting", GradientBoostingClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.08,
            subsample=0.8, min_samples_leaf=5, random_state=42,
        )),
        ("Random Forest", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight=cw,
            oob_score=True, n_jobs=-1, random_state=42,
        )),
        ("Extra Trees", ExtraTreesClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight=cw,
            n_jobs=-1, random_state=42,
        )),
    ]

    results: List[Dict[str, Any]] = []
    for name, clf in candidates:
        _ml_log(f"Training {name}…")
        t0 = time.time()
        clf.fit(X_train_s, y_train)
        elapsed = time.time() - t0
        pred = clf.predict(X_test_s)
        acc  = float(accuracy_score(y_test, pred))
        f1   = float(f1_score(y_test, pred))
        oob  = f" OOB={clf.oob_score_:.4f}" if hasattr(clf, "oob_score_") else ""
        _ml_log(f"  {name}: acc={acc:.4f} f1={f1:.4f}{oob}  ({elapsed:.1f}s)")
        results.append({"name": name, "clf": clf, "pred": pred, "acc": acc, "f1": f1, "time": elapsed})

    # Pick winner by F1
    winner = max(results, key=lambda r: r["f1"])
    best_model  = winner["clf"]
    best_name   = winner["name"]
    best_pred   = winner["pred"]
    best_acc    = winner["acc"]
    best_f1     = winner["f1"]
    _ml_log(f"Winner: {best_name} (F1={best_f1:.4f})")

    # ── 6. Full metrics on winner ────────────────────────────────────────────
    best_prec = float(precision_score(y_test, best_pred))
    best_rec  = float(recall_score(y_test, best_pred))
    best_auc  = float(roc_auc_score(y_test, best_model.predict_proba(X_test_s)[:, 1]))
    _ml_log(f"Precision={best_prec:.4f} | Recall={best_rec:.4f} | AUC-ROC={best_auc:.4f}")

    # Per-class breakdown
    report = classification_report(y_test, best_pred,
                                   target_names=["BENIGN", "ATTACK"], output_dict=True)
    _ml_log(
        f"BENIGN  → prec={report['BENIGN']['precision']:.4f}  rec={report['BENIGN']['recall']:.4f}  "
        f"support={int(report['BENIGN']['support'])}"
    )
    _ml_log(
        f"ATTACK  → prec={report['ATTACK']['precision']:.4f}  rec={report['ATTACK']['recall']:.4f}  "
        f"support={int(report['ATTACK']['support'])}"
    )

    # ── 7. Feature importance (top 15) ───────────────────────────────────────
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        top_idx = np.argsort(importances)[::-1][:15]
        _ml_log("Top 15 features by importance:")
        for rank, i in enumerate(top_idx, 1):
            _ml_log(f"  {rank:2d}. {feature_cols[i]:<42s} {importances[i]:.4f}")

    # ── 8. Inference throughput benchmark ────────────────────────────────────
    bench_X = X_test_s[:500]
    t_bench = time.time()
    for _ in range(20):
        best_model.predict(bench_X)
    pred_per_s = int(500 * 20 / max(time.time() - t_bench, 1e-9))
    _ml_log(f"Throughput: {pred_per_s:,} predictions/second")

    # ── 9. Save model & artefacts ────────────────────────────────────────────
    Path("models").mkdir(exist_ok=True)
    joblib.dump(best_model, Path("models") / "best_threat_model.pkl")
    joblib.dump(scaler,     Path("models") / "scaler.pkl")
    with open(Path("models") / "feature_names.txt", "w", encoding="utf-8") as f:
        for col in feature_cols:
            f.write(col + "\n")

    # Model comparison table for the dashboard
    comparison = [{"name": r["name"], "acc": f"{r['acc']*100:.2f}%",
                   "f1": f"{r['f1']:.4f}", "time_s": f"{r['time']:.1f}"} for r in results]

    import json as _json
    with open(Path("models") / "metrics.json", "w", encoding="utf-8") as f:
        _json.dump({
            "model_name":    best_name,
            "accuracy":      f"{best_acc * 100:.2f}%",
            "f1":            f"{best_f1:.4f}",
            "precision":     f"{best_prec:.4f}",
            "recall":        f"{best_rec:.4f}",
            "auc":           f"{best_auc:.4f}",
            "pred_per_s":    str(pred_per_s),
            "total_records": total_records,
            "attack_count":  attack_count,
            "attack_types":  attack_types,
            "feature_count": len(feature_cols),
            "class_balanced": use_balanced,
            "comparison":    comparison,
        }, f, indent=2)

    _ml_log("Model saved successfully")
    try_load_ml_model()
    if threat_detector:
        packet_capture.set_detector(threat_detector)
        online_learning.init(threat_detector.features)
        _ml_log("Packet capture updated with new model")


def _ml_training_thread_main() -> None:
    global ml_training_state
    try:
        with ml_training_lock:
            ml_training_log.clear()
        ml_training_state = "running"
        _run_ml_training_sync()
        ml_training_state = "done"
        emit_live()
    except Exception as e:
        ml_training_state = "error"
        _ml_log(f"ERROR: {e}")
        emit_live()


try_load_ml_model()
load_attack_distribution()
if threat_detector:
    print(f"✅ ML Model loaded ({len(threat_detector.features)} features)")
    online_learning.init(threat_detector.features)
elif ml_load_error:
    print(f"⚠️ ML: {ml_load_error}")

import packet_capture

def _on_capture_threat(ip: str, reason: str, confidence: float, threat_prob: float) -> None:
    with ips_lock:
        _evict_oldest(network_threat_hits, _MAX_TRACKED_IPS)
        _evict_oldest(network_blocked_ips, _MAX_TRACKED_IPS)
        network_threat_hits[ip] = int(network_threat_hits.get(ip, 0)) + 1
        hits = network_threat_hits[ip]
    _alerts.notify_threat_detected(ip, reason, threat_prob)
    if IPS_ENABLED and hits >= IPS_MIN_HITS and ip not in network_blocked_ips:
        if _is_block_candidate_ip(ip):
            ok = _block_remote_ip(ip)
            if ok:
                _record_network_block(ip, reason, confidence, threat_prob)
                _alerts.notify_ip_blocked(ip, reason)

packet_capture.start_capture(threat_detector, on_threat=_on_capture_threat)
if not threat_detector:
    print("⚠️ No ML model yet — packet capture running, ML analysis starts after training")

from waf_middleware import get_waf_metrics
import alerts as _alerts
import device_info as _device_info


def snapshot_payload() -> Dict[str, Any]:
    waf_metrics = get_waf_metrics()
    net_ips = _network_ips_snapshot()
    waf_blocked = int(waf_metrics.get("blocked_count", 0))
    net_blocked = int(net_ips.get("blocked_network_count", 0))
    cap_flows = packet_capture.get_captured_flows(100)
    cap_status = packet_capture.get_capture_status()
    capture_threats = sum(1 for f in cap_flows if f.get("ml", {}).get("is_threat"))

    with conn_lock:
        payload: Dict[str, Any] = {
            "tcp_sessions": list(tcp_sessions),
            "udp_endpoints": list(udp_endpoints),
            "domains": list(domains),
            "total_tcp": len(tcp_sessions),
            "total_udp": len(udp_endpoints),
            "total_domains": total_domains,
            "attack_distribution": attack_distribution,
            "total_records": total_records,
            "attack_count": attack_count,
            "blocked_count": waf_blocked + net_blocked,
            "blocked_ips": list(waf_metrics.get("blocked_ips", [])),
            "blocked_network_count": net_blocked,
            "blocked_network_ips": list(net_ips.get("blocked_network_ips", [])),
            "ips_enabled": IPS_ENABLED,
            "ips_min_hits": IPS_MIN_HITS,
            "captured_flows": cap_flows,
            "capture_status": cap_status,
            "capture_threats": capture_threats,
        }
    payload["online_learning"] = online_learning.get_status()

    with ml_training_lock:
        metrics_path = Path("models") / "metrics.json"
        stored_metrics: Dict[str, Any] = {}
        if metrics_path.is_file():
            try:
                import json as _json
                with open(metrics_path, encoding="utf-8") as _f:
                    stored_metrics = _json.load(_f)
            except Exception:
                pass
        payload["ml"] = {
            "deps_ok": ML_DEPS_OK,
            "model_loaded": threat_detector is not None,
            "load_error": ml_load_error,
            "feature_count": len(threat_detector.features) if threat_detector else 0,
            "dataset_path": str(DATASET_CSV),
            "dataset_exists": DATASET_CSV.is_file(),
            "training_state": ml_training_state,
            "training_log_tail": list(ml_training_log)[-80:],
            "accuracy": stored_metrics.get("accuracy", "N/A"),
            "f1": stored_metrics.get("f1", "N/A"),
            "precision": stored_metrics.get("precision", "N/A"),
            "recall": stored_metrics.get("recall", "N/A"),
            "model_name": stored_metrics.get("model_name", "Unknown"),
        }
    return payload


def emit_live() -> None:
    try:
        socketio.emit("live", snapshot_payload(), namespace="/")
    except Exception as e:
        print(f"[emit] {e}")


def _powershell_json(ps_body: str, timeout: float = 30.0) -> Any:
    global _last_powershell_empty_err
    ps = "$ErrorActionPreference='SilentlyContinue';" + ps_body.strip()
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
        out = (r.stdout or "").strip()
        if not out:
            return []
        data = json.loads(out)
        if isinstance(data, dict):
            return [data]
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []



@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if request.method == "POST":
        client_ip = request.remote_addr or "unknown"
        if _users.check_lockout(client_ip):
            error = "Too many failed attempts. Try again in 15 minutes."
        else:
            u = request.form.get("username", "")
            p = request.form.get("password", "")
            user = _users.authenticate(u, p)
            if user:
                _users.clear_failed(client_ip)
                session["user"] = user
                return redirect("/")
            _users.record_failed(client_ip)
            error = "Invalid username or password."
    return render_template_string("""<!DOCTYPE html>
<html><head><title>Login — Threat Intel AI</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0f172a;display:flex;align-items:center;justify-content:center;height:100vh;font-family:'Segoe UI',sans-serif}
.card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:40px;width:360px}
h2{color:#e2e8f0;margin-bottom:24px;text-align:center}
label{color:#94a3b8;font-size:13px;display:block;margin-bottom:6px}
input{width:100%;padding:10px 14px;background:#0f172a;border:1px solid #334155;border-radius:8px;color:#e2e8f0;font-size:14px;margin-bottom:16px}
button{width:100%;padding:11px;background:#3b82f6;color:#fff;border:none;border-radius:8px;font-size:15px;cursor:pointer}
button:hover{background:#2563eb}
.err{color:#f87171;font-size:13px;margin-bottom:12px;text-align:center}
.brand{color:#64748b;font-size:12px;text-align:center;margin-bottom:20px}
</style></head>
<body><div class="card">
<h2>🔒 Threat Intel AI</h2>
<p class="brand">Network Security Platform</p>
{% if error %}<p class="err">{{ error }}</p>{% endif %}
<form method="post">
<label>Username</label><input name="username" type="text" autocomplete="username">
<label>Password</label><input name="password" type="password" autocomplete="current-password">
<button type="submit">Sign In</button>
</form></div></body></html>""", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


@app.route("/change-password", methods=["GET", "POST"])
@login_required
def change_password():
    msg = ""
    if request.method == "POST":
        u = request.form.get("username", "").strip()
        p = request.form.get("password", "").strip()
        current = _users.get_current_user()
        if u and len(p) >= 12 and current:
            res = _users.update_user(current["id"], username=u, password=p)
            msg = "Password updated successfully." if res.get("ok") else res.get("error", "Update failed.")
        else:
            msg = "Username required and password must be at least 12 characters."
    return render_template_string("""<!DOCTYPE html>
<html><head><title>Change Password</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0f172a;display:flex;align-items:center;justify-content:center;height:100vh;font-family:'Segoe UI',sans-serif}
.card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:40px;width:360px}
h2{color:#e2e8f0;margin-bottom:24px}
label{color:#94a3b8;font-size:13px;display:block;margin-bottom:6px}
input{width:100%;padding:10px 14px;background:#0f172a;border:1px solid #334155;border-radius:8px;color:#e2e8f0;font-size:14px;margin-bottom:16px}
button{width:100%;padding:11px;background:#3b82f6;color:#fff;border:none;border-radius:8px;font-size:15px;cursor:pointer}
.msg{color:#4ade80;font-size:13px;margin-bottom:12px}
a{color:#64748b;font-size:13px}
</style></head>
<body><div class="card">
<h2>Change Password</h2>
{% if msg %}<p class="msg">{{ msg }}</p>{% endif %}
<form method="post">
<label>New Username</label><input name="username" type="text">
<label>New Password</label><input name="password" type="password">
<button type="submit">Update</button>
</form><br><a href="/">← Back to dashboard</a>
</div></body></html>""", msg=msg)


@app.route('/')
@login_required
def home():
    return render_template('dashboard.html')

def fetch_tcp_established() -> list:
    return linux_compat.get_tcp_connections()


def fetch_process_id_name_map() -> Dict[int, str]:
    return linux_compat.get_process_map()


def fetch_udp_endpoints() -> list:
    return linux_compat.get_udp_endpoints()


def get_dns_client_cache_json():
    return linux_compat.get_dns_cache()


def monitor_network_stack():
    while True:
        try:
            proc_map = fetch_process_id_name_map()
            tcp = fetch_tcp_established()
            udp = fetch_udp_endpoints()
            for row in tcp:
                pid = row.get("pid")
                if isinstance(pid, int):
                    row["process"] = proc_map.get(pid, "")
                else:
                    row["process"] = ""
            for row in udp:
                pid = row.get("pid")
                if isinstance(pid, int):
                    row["process"] = proc_map.get(pid, "")
                else:
                    row["process"] = ""
            det = threat_detector
            if det is not None:
                for row in tcp:
                    try:
                        fd = _flow_features_tcp(row, det.features)
                        row["ml"] = det.predict_from_network_flow(fd)
                        if row["ml"].get("prediction") == "ATTACK":
                            remote = _extract_remote_ip(str(row.get("remote") or ""))
                            if remote and _is_block_candidate_ip(remote):
                                with ips_lock:
                                    _evict_oldest(network_threat_hits, _MAX_TRACKED_IPS)
                                    network_threat_hits[remote] = int(network_threat_hits.get(remote, 0)) + 1
                                    hits = network_threat_hits[remote]
                                if IPS_ENABLED and hits >= IPS_MIN_HITS and remote not in network_blocked_ips:
                                    ok = _block_remote_ip(remote)
                                    if ok:
                                        _record_network_block(
                                            remote,
                                            f"ML attack threshold reached ({hits} hits)",
                                            float(row["ml"].get("confidence") or 0.0),
                                            float(row["ml"].get("threat_probability") or 0.0),
                                        )
                    except Exception as e:
                        row["ml"] = {"error": "prediction failed", "prediction": "—"}
                        if VERBOSE:
                            print(f"[ml] TCP prediction error: {e}")
                for row in udp:
                    try:
                        fd = _flow_features_udp(row, det.features)
                        row["ml"] = det.predict_from_network_flow(fd)
                    except Exception as e:
                        row["ml"] = {"error": "prediction failed", "prediction": "—"}
                        if VERBOSE:
                            print(f"[ml] UDP prediction error: {e}")
            with conn_lock:
                tcp_sessions.clear()
                tcp_sessions.extend(tcp)
                udp_endpoints.clear()
                udp_endpoints.extend(udp)
            cap_flows = packet_capture.get_captured_flows(1000)
            threat_count = sum(1 for f in cap_flows if f.get("ml", {}).get("is_threat"))
            _alerts.record_snapshot(len(tcp), threat_count)
            _alerts.check_spikes(len(tcp), threat_count)
            emit_live()
        except Exception as e:
            print(f"[network monitor] {e}")
        time.sleep(NETWORK_POLL_INTERVAL)


def monitor_dns():
    global total_domains, previous_dns_keys, domains
    while True:
        try:
            rows = get_dns_client_cache_json()
            new_keys = set()
            for row in rows:
                name = (row.get("Name") or "").strip()
                data = row.get("Data")
                if isinstance(data, list):
                    data = data[0] if data else ""
                data = str(data).strip() if data is not None else ""
                entry = str(row.get("Entry") or "")
                if not name:
                    continue
                key = (name.lower(), data)
                new_keys.add(key)
                if key in previous_dns_keys:
                    continue
                with conn_lock:
                    domains.insert(0, {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "domain": name,
                        "resolved": data,
                        "type": entry,
                    })
                    total_domains += 1
                    while len(domains) > 120:
                        domains.pop()
                database.log_dns_event(name, data, entry)
            previous_dns_keys = new_keys
            emit_live()
        except Exception as e:
            print(f"[dns monitor] {e}")
        time.sleep(DNS_POLL_INTERVAL)


threading.Thread(target=monitor_network_stack, daemon=True).start()
threading.Thread(target=monitor_dns, daemon=True).start()
print("✅ Capture threads running")


@socketio.on("connect")
def on_ws_connect(auth=None):
    # Only authenticated dashboard users may receive live network data
    if not _users.get_current_user():
        return False  # reject the WebSocket connection
    emit("live", snapshot_payload())


@socketio.on("disconnect")
def on_ws_disconnect():
    pass


@app.route("/api/connections")
@api_login_required
def api_connections():
    return jsonify(snapshot_payload())


@app.route("/api/health")
def api_health():
    return jsonify({"ok": True})


@app.route("/api/ml/status")
@api_login_required
def api_ml_status():
    try:
        return jsonify(snapshot_payload()["ml"])
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/ml/train", methods=["POST"])
@api_login_required
def api_ml_train():
    if not ML_DEPS_OK:
        return jsonify({"ok": False, "error": "ML dependencies not installed"}), 503
    if not DATASET_CSV.is_file():
        return jsonify({"ok": False, "error": f"Dataset missing: {DATASET_CSV}"}), 400
    with ml_training_lock:
        if ml_training_state == "running":
            return jsonify({"ok": False, "error": "Training already in progress"}), 409
    threading.Thread(target=_ml_training_thread_main, daemon=True).start()
    return jsonify({"ok": True, "message": "Training started"})


def _lan_ip_hint() -> Optional[str]:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return str(ip)
    except Exception:
        return None

@app.route('/waf-status')
@api_login_required
def waf_status():
    from waf_middleware import get_waf_status
    return jsonify(get_waf_status())

@app.route("/api/device-info")
@api_login_required
def api_device_info():
    try:
        data = _device_info.get_device_info(include_public_ip=True)
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/alerts/config", methods=["GET"])
@api_login_required
def api_alerts_config_get():
    cfg = _alerts.get_config()
    # Never send passwords back to the browser in plain text
    safe = dict(cfg)
    if safe.get("email_password"):
        safe["email_password"] = "••••••••"
    if safe.get("telegram_token"):
        tok = safe["telegram_token"]
        safe["telegram_token"] = tok[:8] + "…" if len(tok) > 8 else tok
    return jsonify(safe)


@app.route("/api/alerts/config", methods=["POST"])
@api_login_required
def api_alerts_config_post():
    data = request.get_json(force=True, silent=True) or {}
    # Load existing config so we don't overwrite masked fields
    current = _alerts.get_config()
    updates: Dict[str, Any] = {}
    for k, v in data.items():
        if k == "email_password" and (str(v).startswith("••") or v == "__KEEP__"):
            updates[k] = current.get("email_password", "")
        elif k == "telegram_token" and (str(v).endswith("…") or v == "__KEEP__"):
            updates[k] = current.get("telegram_token", "")
        else:
            updates[k] = v
    cfg = _alerts.update_config(updates)
    return jsonify({"ok": True, "config": cfg})


@app.route("/api/alerts/test", methods=["POST"])
@api_login_required
def api_alerts_test():
    data    = request.get_json(force=True, silent=True) or {}
    channel = data.get("channel", "all")
    result  = _alerts.send_test_alert(channel=channel)
    if result["ok"]:
        return jsonify({"ok": True, "sent_to": result["sent_to"],
                        "message": f"Test sent via: {', '.join(result['sent_to'])}"})
    cfg = _alerts.get_config()
    active = [c for c in ("telegram", "discord", "email")
              if cfg.get(f"{c}_enabled")]
    if not active:
        return jsonify({"ok": False, "error": "No channels enabled — configure at least one"}), 400
    return jsonify({"ok": False, "error": "All channels failed — check your credentials"}), 502


@app.route("/api/alerts/log", methods=["GET"])
@api_login_required
def api_alerts_log():
    return jsonify({"log": _alerts.get_alert_log()})


@app.route("/api/alerts/email-stats", methods=["GET"])
@api_login_required
def api_alerts_email_stats():
    return jsonify(_alerts.get_email_stats())


@app.route("/api/alerts/email-diagnose", methods=["POST"])
@api_login_required
def api_alerts_email_diagnose():
    cfg = _alerts.get_config()
    # Allow overriding config fields from request body (so user can test without saving first)
    body = request.get_json(force=True, silent=True) or {}
    for k in ("email_smtp_host", "email_smtp_port", "email_username", "email_password", "email_to"):
        if k in body:
            v = body[k]
            if k == "email_password" and (str(v).startswith("••") or v == "__KEEP__"):
                pass  # keep the real password already in cfg
            else:
                cfg[k] = v
    steps = _alerts.email_diagnose(cfg)
    ok    = all(s["ok"] for s in steps)
    return jsonify({"ok": ok, "steps": steps})


# ── History API (Feature 1 — database forensics) ─────────────────────────────

@app.route("/api/history/stats")
@api_login_required
def api_history_stats():
    hours = int(request.args.get("hours", 24))
    return jsonify(database.get_stats(hours))


@app.route("/api/history/flows")
@api_login_required
def api_history_flows():
    hours  = int(request.args.get("hours", 24))
    limit  = int(request.args.get("limit", 500))
    threats = request.args.get("threats_only", "false").lower() == "true"
    return jsonify(database.query_flows(hours, limit, threats))


@app.route("/api/history/alerts")
@api_login_required
def api_history_alerts():
    hours = int(request.args.get("hours", 24))
    limit = int(request.args.get("limit", 200))
    return jsonify(database.query_alerts(hours, limit))


@app.route("/api/history/blocked-ips")
@api_login_required
def api_history_blocked_ips():
    hours = int(request.args.get("hours", 168))
    limit = int(request.args.get("limit", 200))
    return jsonify(database.query_blocked_ips(hours, limit))


@app.route("/api/history/dns")
@api_login_required
def api_history_dns():
    hours = int(request.args.get("hours", 24))
    limit = int(request.args.get("limit", 200))
    return jsonify(database.query_dns_events(hours, limit))


# ── Online learning API (Feature 2) ──────────────────────────────────────────

@app.route("/api/online-learning/status")
@api_login_required
def api_ol_status():
    return jsonify(online_learning.get_status())


@app.route("/api/online-learning/trigger", methods=["POST"])
@api_login_required
def api_ol_trigger():
    result = online_learning.trigger_update()
    if result:
        return jsonify({"ok": True, **result})
    return jsonify({"ok": False, "error": "Not enough samples or model not initialised"}), 400


# ── WAF model training API (Feature 3) ───────────────────────────────────────

@app.route("/api/ml/train-waf", methods=["POST"])
@api_login_required
def api_ml_train_waf():
    if not ML_DEPS_OK:
        return jsonify({"ok": False, "error": "ML dependencies not installed"}), 503
    from waf_model import train_waf_model
    log: list = []
    result = train_waf_model(log_fn=lambda line: log.append(line))
    if result.get("ok"):
        from waf_middleware import load_ml_model as _reload_waf
        _reload_waf()
    return jsonify({**result, "log": log})


# ── SIEM config API (Feature 7) ───────────────────────────────────────────────

@app.route("/api/siem/config", methods=["GET"])
@api_login_required
def api_siem_config_get():
    return jsonify(siem.get_config())


@app.route("/api/siem/config", methods=["POST"])
@api_login_required
def api_siem_config_post():
    data = request.get_json(force=True, silent=True) or {}
    cfg  = siem.update_config(data)
    return jsonify({"ok": True, "config": cfg})


@app.route("/api/siem/test", methods=["POST"])
@api_login_required
def api_siem_test():
    result = siem.test_connection()
    status = 200 if result["ok"] else 502
    return jsonify(result), status


# ── User management API (Feature 5) ──────────────────────────────────────────

@app.route("/api/users", methods=["GET"])
@admin_required
def api_users_list():
    return jsonify(_users.list_users())


@app.route("/api/users", methods=["POST"])
@admin_required
def api_users_create():
    data = request.get_json(force=True, silent=True) or {}
    result = _users.create_user(
        data.get("username", ""),
        data.get("password", ""),
        data.get("role", _users.ROLE_VIEWER),
    )
    return jsonify(result), (200 if result.get("ok") else 400)


@app.route("/api/users/<int:user_id>", methods=["PUT"])
@admin_required
def api_users_update(user_id: int):
    data = request.get_json(force=True, silent=True) or {}
    result = _users.update_user(user_id, **data)
    return jsonify(result), (200 if result.get("ok") else 400)


@app.route("/api/users/<int:user_id>", methods=["DELETE"])
@admin_required
def api_users_delete(user_id: int):
    current = _users.get_current_user()
    if current and current.get("id") == user_id:
        return jsonify({"ok": False, "error": "Cannot delete your own account"}), 400
    result = _users.delete_user(user_id)
    return jsonify(result)


@app.route("/api/me")
@api_login_required
def api_me():
    return jsonify(_users.get_current_user() or {})


if __name__ == "__main__":
    lan = _lan_ip_hint()
    print("\n" + "=" * 60)
    print("🔒 THREAT INTEL AI - COMPLETE SECURITY PLATFORM")
    print("=" * 60)
    print(f"📍 URL: http://127.0.0.1:{MONITOR_PORT}/")
    if MONITOR_HOST in ("0.0.0.0", "::") and lan:
        print(f"📍 LAN: http://{lan}:{MONITOR_PORT}/")
    print("=" * 60)
    print("✅ IDS Active | ✅ IPS Active | ✅ Self-Learning ML | ✅ Real-Time")
    print("=" * 60 + "\n")
    socketio.run(app, host=MONITOR_HOST, port=MONITOR_PORT, debug=False, allow_unsafe_werkzeug=True)