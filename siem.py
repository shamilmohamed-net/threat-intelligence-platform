# siem.py — SIEM integration: CEF / LEEF / JSON export over syslog UDP/TCP/TLS

import json
import socket
import ssl
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

_lock = threading.Lock()
_config: Dict[str, Any] = {
    "enabled":   False,
    "protocol":  "udp",          # udp | tcp | tcp_tls
    "host":      "127.0.0.1",
    "port":      514,
    "format":    "cef",          # cef | leef | json
    "facility":  16,             # 16 = local0
    "app_name":  "ThreatIntelAI",
}

CONFIG_PATH = Path("siem_config.json")

_SYSLOG_SEV = {"INFO": 6, "WARNING": 4, "HIGH": 3, "CRITICAL": 2}


# ── Config ────────────────────────────────────────────────────────────────────

def load_config() -> None:
    if CONFIG_PATH.is_file():
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                with _lock:
                    _config.update(json.load(f))
        except Exception:
            pass


def save_config() -> None:
    with _lock:
        data = dict(_config)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_config() -> Dict[str, Any]:
    with _lock:
        return dict(_config)


def update_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    allowed = set(_config.keys())
    with _lock:
        for k, v in updates.items():
            if k in allowed:
                _config[k] = v
    save_config()
    return get_config()


# ── Formatters ────────────────────────────────────────────────────────────────

def _pri(severity: str) -> int:
    return (_config.get("facility", 16) * 8) + _SYSLOG_SEV.get(severity, 6)


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%b %d %H:%M:%S")


def _host() -> str:
    try:
        return socket.gethostname()
    except Exception:
        return "unknown"


def _ext_str(ext: Dict[str, Any]) -> str:
    def _esc(v: str) -> str:
        return str(v).replace("\\", "\\\\").replace("=", "\\=").replace("|", "\\|")
    return " ".join(f"{k}={_esc(v)}" for k, v in ext.items())


def _format_cef(event_type: str, severity: str, msg: str,
                ext: Dict[str, Any]) -> str:
    sev_num = {"INFO": 1, "WARNING": 3, "HIGH": 7, "CRITICAL": 10}.get(severity, 5)
    app = _config.get("app_name", "ThreatIntelAI")
    cef = (f"CEF:0|ThreatIntelAI|NetworkMonitor|1.0"
           f"|{event_type}|{msg}|{sev_num}|{_ext_str(ext)}")
    return f"{_ts()} {_host()} {app}: {cef}"


def _format_leef(event_type: str, severity: str, msg: str,
                 ext: Dict[str, Any]) -> str:
    tab_ext = "\t".join(f"{k}={v}" for k, v in ext.items())
    return f"LEEF:2.0|ThreatIntelAI|NetworkMonitor|1.0|{event_type}|\t{tab_ext}"


def _format_json(event_type: str, severity: str, msg: str,
                 ext: Dict[str, Any]) -> str:
    return json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "app": _config.get("app_name", "ThreatIntelAI"),
        "host": _host(),
        "event_type": event_type,
        "severity": severity,
        "message": msg,
        **ext,
    })


def _format(event_type: str, severity: str, msg: str,
            ext: Dict[str, Any]) -> str:
    fmt = _config.get("format", "cef")
    if fmt == "json":
        return _format_json(event_type, severity, msg, ext)
    if fmt == "leef":
        return _format_leef(event_type, severity, msg, ext)
    return _format_cef(event_type, severity, msg, ext)


# ── Transport ─────────────────────────────────────────────────────────────────

def _send(message: str, severity: str) -> bool:
    host     = _config.get("host", "127.0.0.1")
    port     = int(_config.get("port", 514))
    protocol = _config.get("protocol", "udp")
    pri      = _pri(severity)
    payload  = f"<{pri}>{message}".encode("utf-8", errors="replace")
    try:
        if protocol == "udp":
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.settimeout(5.0)
                s.sendto(payload, (host, port))
        elif protocol == "tcp":
            with socket.create_connection((host, port), timeout=5.0) as s:
                s.sendall(payload + b"\n")
        elif protocol == "tcp_tls":
            ctx = ssl.create_default_context()
            with socket.create_connection((host, port), timeout=5.0) as raw:
                with ctx.wrap_socket(raw, server_hostname=host) as s:
                    s.sendall(payload + b"\n")
        return True
    except Exception as e:
        print(f"[siem] send error: {e}")
        return False


# ── Public API ────────────────────────────────────────────────────────────────

def send_event(event_type: str, severity: str, msg: str,
               **ext: Any) -> bool:
    if not _config.get("enabled"):
        return False
    message = _format(event_type, severity, msg, ext)
    return _send(message, severity)


def send_threat_detected(ip: str, reason: str, threat_prob: float) -> bool:
    return send_event(
        "ThreatDetected", "HIGH",
        f"Threat detected from {ip}: {reason}",
        src=ip, reason=reason,
        threatProbability=str(round(threat_prob, 4)),
    )


def send_ip_blocked(ip: str, reason: str, direction: str = "both") -> bool:
    return send_event(
        "IPBlocked", "HIGH",
        f"IP blocked: {ip} ({direction})",
        src=ip, reason=reason, direction=direction,
    )


def send_alert_event(event_key: str, severity: str, msg: str) -> bool:
    return send_event("Alert", severity, msg, eventKey=event_key)


def test_connection() -> Dict[str, Any]:
    ok = send_event("TestEvent", "INFO", "SIEM connectivity test from ThreatIntelAI",
                    testKey="ping")
    return {"ok": ok, "host": _config.get("host"), "port": _config.get("port"),
            "protocol": _config.get("protocol"), "format": _config.get("format")}


load_config()
