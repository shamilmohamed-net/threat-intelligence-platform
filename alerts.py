# alerts.py — Multi-channel alert system: Telegram, Discord, Email + smart detection

import json
import os
import queue
import smtplib
import ssl
import threading
import time
from collections import deque
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import urllib.error
import urllib.parse

# ─── Credential encryption (Fernet AES-128-CBC + HMAC) ───────────────────────

_KEY_PATH = Path(".secret.key")
_FERNET   = None

def _get_fernet():
    global _FERNET
    if _FERNET is not None:
        return _FERNET
    try:
        from cryptography.fernet import Fernet
        if _KEY_PATH.exists():
            key = _KEY_PATH.read_bytes().strip()
        else:
            key = Fernet.generate_key()
            _KEY_PATH.write_bytes(key)
            # Restrict to owner-read only on non-Windows
            try:
                os.chmod(_KEY_PATH, 0o600)
            except Exception:
                pass
        _FERNET = Fernet(key)
        return _FERNET
    except ImportError:
        return None

# Fields that get encrypted at rest
_SENSITIVE = ("email_password", "telegram_token", "discord_webhook_url")

def _encrypt_val(plaintext: str) -> str:
    if not plaintext:
        return plaintext
    f = _get_fernet()
    if f is None:
        return plaintext
    return "ENC:" + f.encrypt(plaintext.encode()).decode()

def _decrypt_val(value: str) -> str:
    if not value or not value.startswith("ENC:"):
        return value
    f = _get_fernet()
    if f is None:
        return value
    try:
        return f.decrypt(value[4:].encode()).decode()
    except Exception:
        return ""

def _encrypt_config(data: dict) -> dict:
    out = dict(data)
    for field in _SENSITIVE:
        if field in out and out[field]:
            out[field] = _encrypt_val(out[field])
    return out

def _decrypt_config(data: dict) -> dict:
    out = dict(data)
    for field in _SENSITIVE:
        if field in out and out[field]:
            out[field] = _decrypt_val(out[field])
    return out

# ─── Config ───────────────────────────────────────────────────────────────────

ALERT_CONFIG_PATH = Path("alert_config.json")
_config_lock = threading.Lock()

_DEFAULT_CONFIG: Dict[str, Any] = {
    # Telegram
    "telegram_enabled":    False,
    "telegram_token":      "",
    "telegram_chat_id":    "",
    # Discord
    "discord_enabled":     False,
    "discord_webhook_url": "",
    # Email
    "email_enabled":       False,
    "email_smtp_host":     "smtp.gmail.com",
    "email_smtp_port":     587,
    "email_username":      "",
    "email_password":      "",
    "email_to":            "",
    "email_cooldown":      120,     # separate cooldown for email (seconds)
    "email_min_severity":  "WARNING",  # email-specific min severity
    "email_on_spike":      True,
    "email_on_threat":     True,
    "email_on_block":      True,
    "email_on_sustained":  True,
    "email_critical_bypass": True,  # CRITICAL always emails, ignores cooldown
    # Global toggles
    "master_enabled":      True,
    "alert_on_spike":      True,
    "alert_on_threat":     True,
    "alert_on_block":      True,
    "alert_on_sustained":  True,
    # Detection tuning
    "spike_std_multiplier":    2.0,
    "spike_min_pct":           40,
    "spike_window_seconds":    60,
    "sustained_seconds":       30,
    "cooldown_seconds":        60,
    "min_severity":            "WARNING",
}

_config: Dict[str, Any] = dict(_DEFAULT_CONFIG)
SEVERITY_ORDER = {"INFO": 0, "WARNING": 1, "HIGH": 2, "CRITICAL": 3}


def load_config() -> None:
    global _config
    if ALERT_CONFIG_PATH.is_file():
        try:
            with open(ALERT_CONFIG_PATH, encoding="utf-8") as f:
                saved = json.load(f)
            # Detect any sensitive fields stored in plaintext (no ENC: prefix)
            needs_encryption = _get_fernet() is not None and any(
                field in saved and saved[field] and not str(saved[field]).startswith("ENC:")
                for field in _SENSITIVE
            )
            saved = _decrypt_config(saved)
            merged = dict(_DEFAULT_CONFIG)
            merged.update(saved)
            with _config_lock:
                _config = merged
            if needs_encryption:
                save_config()  # Migrate plaintext credentials to encrypted form
        except Exception:
            pass


def save_config() -> None:
    with _config_lock:
        data = dict(_config)
    # Encrypt sensitive fields before writing to disk
    encrypted = _encrypt_config(data)
    with open(ALERT_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(encrypted, f, indent=2)


def get_config() -> Dict[str, Any]:
    with _config_lock:
        return dict(_config)


def update_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    allowed = set(_DEFAULT_CONFIG.keys())
    with _config_lock:
        for k, v in updates.items():
            if k in allowed:
                _config[k] = v
        data = dict(_config)
    save_config()
    return data


# ─── Alert log ────────────────────────────────────────────────────────────────

alert_log: List[Dict[str, Any]] = []
_log_lock  = threading.Lock()
LOG_MAX    = 200


def _add_log(severity: str, title: str, body: str, channels: List[str]) -> None:
    entry = {
        "time":     datetime.now().strftime("%H:%M:%S"),
        "date":     datetime.now().strftime("%Y-%m-%d"),
        "severity": severity,
        "title":    title,
        "body":     body,
        "channels": channels,
    }
    with _log_lock:
        alert_log.insert(0, entry)
        while len(alert_log) > LOG_MAX:
            alert_log.pop()


def get_alert_log() -> List[Dict[str, Any]]:
    with _log_lock:
        return list(alert_log)


# ─── Cooldown ─────────────────────────────────────────────────────────────────

_cooldowns: Dict[str, float] = {}
_cd_lock = threading.Lock()


def _can_fire(event_key: str, cooldown_secs: float) -> bool:
    now = time.time()
    with _cd_lock:
        # Prune stale entries to prevent unbounded growth
        if len(_cooldowns) > 5000:
            cutoff = now - max(cooldown_secs, 3600)
            stale = [k for k, v in _cooldowns.items() if v < cutoff]
            for k in stale:
                del _cooldowns[k]
        last = _cooldowns.get(event_key, 0.0)
        if now - last < cooldown_secs:
            return False
        _cooldowns[event_key] = now
        return True


def _reset_cooldown(event_key: str) -> None:
    with _cd_lock:
        _cooldowns.pop(event_key, None)


# ─── Channel: Telegram ────────────────────────────────────────────────────────

def _telegram_send(token: str, chat_id: str, html: str) -> bool:
    url  = f"https://api.telegram.org/bot{token}/sendMessage"
    body = json.dumps({
        "chat_id":    chat_id,
        "text":       html,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }).encode()
    try:
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.status == 200
    except Exception as e:
        print(f"[alerts/telegram] {e}")
        return False


def _telegram_msg(severity: str, title: str, body: str) -> str:
    icons = {"INFO": "ℹ️", "WARNING": "⚠️", "HIGH": "🚨", "CRITICAL": "🔴"}
    icon  = icons.get(severity, "⚠️")
    ts    = datetime.now().strftime("%H:%M:%S")
    return (
        f"{icon} <b>[{severity}] {title}</b>\n\n"
        f"{body}\n\n"
        f"<i>🕐 {ts}  |  Threat Intel AI</i>"
    )


# ─── Channel: Discord ─────────────────────────────────────────────────────────

_DISCORD_COLOURS = {"INFO": 0x00d4ff, "WARNING": 0xf97316, "HIGH": 0xef4444, "CRITICAL": 0x7f1d1d}


def _discord_send(webhook_url: str, severity: str, title: str, body: str) -> bool:
    colour = _DISCORD_COLOURS.get(severity, 0xf97316)
    ts     = datetime.now().isoformat()
    payload = json.dumps({
        "username":   "Threat Intel AI",
        "avatar_url": "https://cdn-icons-png.flaticon.com/512/2092/2092663.png",
        "embeds": [{
            "title":       title,
            "description": body,
            "color":       colour,
            "footer":      {"text": "Threat Intel AI  •  Network Security Platform"},
            "timestamp":   ts,
            "fields": [{"name": "Severity", "value": f"`{severity}`", "inline": True}],
        }]
    }).encode()
    try:
        req = urllib.request.Request(webhook_url, data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.status in (200, 204)
    except Exception as e:
        print(f"[alerts/discord] {e}")
        return False


# ─── Channel: Email (queue-based — never blocks the monitor loop) ─────────────

_SEV_COLOURS_HEX  = {"INFO": "#00d4ff", "WARNING": "#f97316", "HIGH": "#ef4444", "CRITICAL": "#b91c1c"}
_SEV_ICONS        = {"INFO": "ℹ️", "WARNING": "⚠️", "HIGH": "🚨", "CRITICAL": "🔴"}
_SEV_LABELS       = {"INFO": "Information", "WARNING": "Warning", "HIGH": "High Alert", "CRITICAL": "Critical"}

# Dedicated FIFO queue — worker thread drains it, nothing ever blocks
_email_queue: queue.Queue = queue.Queue(maxsize=500)
_email_sent_count   = 0
_email_failed_count = 0
_email_queue_lock   = threading.Lock()


def get_email_stats() -> Dict[str, int]:
    return {
        "queued":  _email_queue.qsize(),
        "sent":    _email_sent_count,
        "failed":  _email_failed_count,
    }


def _email_html(severity: str, title: str, body: str) -> str:
    colour    = _SEV_COLOURS_HEX.get(severity, "#f97316")
    icon      = _SEV_ICONS.get(severity, "⚠️")
    label     = _SEV_LABELS.get(severity, severity)
    ts        = datetime.now().strftime("%A, %d %B %Y  %H:%M:%S")
    body_rows = ""
    for line in body.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        if ":" in line:
            k, _, v = line.partition(":")
            body_rows += f"""
            <tr>
              <td style="padding:8px 12px;color:#94a3b8;font-size:12px;white-space:nowrap;width:36%;border-bottom:1px solid rgba(255,255,255,0.05);">{k.strip()}</td>
              <td style="padding:8px 12px;color:#e2e8f0;font-size:13px;font-weight:600;border-bottom:1px solid rgba(255,255,255,0.05);">{v.strip()}</td>
            </tr>"""
        else:
            body_rows += f"""
            <tr>
              <td colspan="2" style="padding:8px 12px;color:#cbd5e1;font-size:13px;border-bottom:1px solid rgba(255,255,255,0.05);">{line}</td>
            </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head>
<body style="margin:0;padding:0;background:#0f172a;font-family:'Segoe UI',Arial,sans-serif;">
<table width="100%" cellpadding="0" cellspacing="0" style="background:#0f172a;padding:28px 16px;">
  <tr><td align="center">
    <table width="560" cellpadding="0" cellspacing="0" style="max-width:560px;width:100%;background:#1e293b;border-radius:14px;overflow:hidden;border:1px solid {colour}44;">

      <!-- Header bar -->
      <tr><td style="background:linear-gradient(135deg,{colour},{colour}99);padding:22px 28px;">
        <div style="font-size:26px;margin-bottom:6px;">{icon}</div>
        <div style="color:#fff;font-size:20px;font-weight:700;margin-bottom:4px;">{title}</div>
        <div style="color:rgba(255,255,255,0.75);font-size:12px;letter-spacing:0.5px;">{label} &nbsp;·&nbsp; Threat Intel AI</div>
      </td></tr>

      <!-- Body table -->
      <tr><td style="padding:20px 0 0 0;">
        <table width="100%" cellpadding="0" cellspacing="0">
          {body_rows}
        </table>
      </td></tr>

      <!-- Timestamp footer -->
      <tr><td style="padding:16px 28px 22px;border-top:1px solid rgba(255,255,255,0.06);margin-top:12px;">
        <div style="display:flex;align-items:center;gap:10px;">
          <div style="flex:1;">
            <div style="font-size:11px;color:#64748b;">🕐 {ts}</div>
            <div style="font-size:11px;color:#475569;margin-top:2px;">Sent by Threat Intel AI — Network Security Platform</div>
          </div>
          <div style="background:{colour}22;border:1px solid {colour}55;border-radius:6px;padding:4px 10px;font-size:10px;font-weight:700;color:{colour};letter-spacing:0.5px;">{severity}</div>
        </div>
      </td></tr>

    </table>
  </td></tr>
</table>
</body></html>"""


def _smtp_send(cfg: Dict[str, Any], severity: str, title: str, body: str) -> bool:
    """Low-level SMTP send — called only from the worker thread."""
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"[{severity}] {title} — Threat Intel AI"
        msg["From"]    = f"Threat Intel AI <{cfg['email_username']}>"
        msg["To"]      = cfg["email_to"]
        msg["X-Priority"] = "1" if severity == "CRITICAL" else "3"
        msg.attach(MIMEText(body.replace("\n", "  "), "plain"))
        msg.attach(MIMEText(_email_html(severity, title, body), "html"))

        ctx  = ssl.create_default_context()
        port = int(cfg.get("email_smtp_port", 587))
        host = cfg["email_smtp_host"]

        if port == 465:
            with smtplib.SMTP_SSL(host, port, context=ctx, timeout=15) as s:
                s.login(cfg["email_username"], cfg["email_password"])
                s.sendmail(cfg["email_username"], cfg["email_to"], msg.as_string())
        else:
            with smtplib.SMTP(host, port, timeout=15) as s:
                s.ehlo()
                s.starttls(context=ctx)
                s.ehlo()
                s.login(cfg["email_username"], cfg["email_password"])
                s.sendmail(cfg["email_username"], cfg["email_to"], msg.as_string())
        return True
    except Exception as e:
        print(f"[alerts/email] {e}")
        return False


def email_diagnose(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Run step-by-step SMTP diagnostics synchronously.
    Returns a list of steps each with {step, ok, detail}.
    """
    import socket as _socket
    steps: List[Dict[str, Any]] = []

    def _step(name: str, ok: bool, detail: str) -> None:
        steps.append({"step": name, "ok": ok, "detail": detail})

    host     = cfg.get("email_smtp_host", "").strip()
    port     = int(cfg.get("email_smtp_port", 587))
    username = cfg.get("email_username", "").strip()
    password = cfg.get("email_password", "").strip()
    to_addr  = cfg.get("email_to", "").strip()

    # 1 — config present
    missing = [f for f, v in [("SMTP host", host), ("username", username),
                               ("password", password), ("recipient", to_addr)] if not v]
    if missing:
        _step("Config check", False, f"Missing: {', '.join(missing)}")
        return steps
    _step("Config check", True, f"host={host}:{port}  from={username}  to={to_addr}")

    # 2 — DNS resolve
    try:
        ip = _socket.gethostbyname(host)
        _step("DNS resolve", True, f"{host} → {ip}")
    except Exception as e:
        _step("DNS resolve", False, f"Cannot resolve '{host}': {e}")
        return steps

    # 3 — TCP connect
    try:
        s = _socket.create_connection((host, port), timeout=8)
        s.close()
        _step("TCP connect", True, f"Port {port} is reachable")
    except Exception as e:
        _step("TCP connect", False, f"Cannot connect to {host}:{port} — {e}  (firewall or wrong port?)")
        return steps

    # 4 — SMTP handshake + auth + send
    ctx = ssl.create_default_context()
    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, context=ctx, timeout=15) as s:
                _step("SSL handshake", True, "TLS connection established")
                try:
                    s.login(username, password)
                    _step("SMTP login", True, f"Authenticated as {username}")
                except smtplib.SMTPAuthenticationError as e:
                    _step("SMTP login", False,
                          f"Auth failed — {e.smtp_error.decode(errors='replace') if hasattr(e,'smtp_error') else e}. "
                          "For Gmail: use an App Password, NOT your real password.")
                    return steps
                except Exception as e:
                    _step("SMTP login", False, str(e))
                    return steps

                try:
                    ts    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    msg   = MIMEMultipart("alternative")
                    msg["Subject"] = "[TEST] Threat Intel AI — diagnostic send"
                    msg["From"]    = f"Threat Intel AI <{username}>"
                    msg["To"]      = to_addr
                    msg.attach(MIMEText(f"Diagnostic test sent at {ts}.\nIf you see this, email alerts are working.", "plain"))
                    s.sendmail(username, to_addr, msg.as_string())
                    _step("Send email", True, f"Test email delivered to {to_addr} ✓")
                except Exception as e:
                    _step("Send email", False, str(e))
        else:
            with smtplib.SMTP(host, port, timeout=15) as s:
                s.ehlo()
                try:
                    s.starttls(context=ctx)
                    s.ehlo()
                    _step("STARTTLS", True, "Upgraded to TLS")
                except Exception as e:
                    _step("STARTTLS", False, f"TLS upgrade failed: {e}")
                    return steps

                try:
                    s.login(username, password)
                    _step("SMTP login", True, f"Authenticated as {username}")
                except smtplib.SMTPAuthenticationError as e:
                    err_msg = e.smtp_error.decode(errors="replace") if hasattr(e, "smtp_error") else str(e)
                    hint = ""
                    if "gmail" in host:
                        hint = " → For Gmail: go to myaccount.google.com → Security → App Passwords and use that 16-char code, NOT your Google password."
                    elif "outlook" in host or "hotmail" in host:
                        hint = " → For Outlook: use your full email and real password (or App Password if 2FA is on)."
                    _step("SMTP login", False, f"Authentication failed: {err_msg}{hint}")
                    return steps
                except Exception as e:
                    _step("SMTP login", False, str(e))
                    return steps

                try:
                    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    msg = MIMEMultipart("alternative")
                    msg["Subject"] = "[TEST] Threat Intel AI — diagnostic send"
                    msg["From"]    = f"Threat Intel AI <{username}>"
                    msg["To"]      = to_addr
                    msg.attach(MIMEText(
                        f"Diagnostic test sent at {ts}.\nIf you see this, email alerts are working correctly.", "plain"))
                    msg.attach(MIMEText(_email_html("INFO", "Test Email", f"Sent: {ts}\nRecipient: {to_addr}"), "html"))
                    s.sendmail(username, to_addr, msg.as_string())
                    _step("Send email", True, f"Test email delivered to {to_addr} ✓  Check your inbox (and spam folder).")
                except Exception as e:
                    _step("Send email", False, str(e))

    except Exception as e:
        _step("Connection", False, str(e))

    return steps


def _email_worker() -> None:
    """Background thread — drains the queue instantly, retries HIGH+ once."""
    global _email_sent_count, _email_failed_count
    while True:
        try:
            # Block with short timeout so new items fire immediately
            item: Tuple = _email_queue.get(timeout=1)
            cfg, severity, title, body = item
            ok = _smtp_send(cfg, severity, title, body)
            if ok:
                with _email_queue_lock:
                    _email_sent_count += 1
            else:
                with _email_queue_lock:
                    _email_failed_count += 1
                if SEVERITY_ORDER.get(severity, 0) >= 2:
                    time.sleep(3)
                    ok2 = _smtp_send(cfg, severity, title, body)
                    with _email_queue_lock:
                        if ok2:
                            _email_sent_count += 1
                        else:
                            _email_failed_count += 1
        except queue.Empty:
            pass
        except Exception as e:
            print(f"[alerts/email-worker] {e}")


# Start the worker immediately on import
threading.Thread(target=_email_worker, daemon=True, name="email-alert-worker").start()


def _email_enqueue(cfg: Dict[str, Any], severity: str, title: str, body: str) -> bool:
    """Put email on the queue and return immediately — never blocks."""
    if not (cfg.get("email_username") and cfg.get("email_password") and cfg.get("email_to")):
        return False
    try:
        _email_queue.put_nowait((cfg, severity, title, body))
        return True
    except queue.Full:
        print("[alerts/email] Queue full (500 items) — dropping alert")
        return False


def _should_email(cfg: Dict[str, Any], event_key: str, severity: str) -> bool:
    """Check email-specific cooldown, per-type toggle, and severity filter."""
    if not cfg.get("email_enabled"):
        return False

    # Per-event-type toggles
    if event_key.startswith("spike") and not cfg.get("email_on_spike", True):
        return False
    if event_key.startswith("threat") and not cfg.get("email_on_threat", True):
        return False
    if event_key.startswith("block") and not cfg.get("email_on_block", True):
        return False
    if event_key == "sustained_attack" and not cfg.get("email_on_sustained", True):
        return False

    # CRITICAL always bypasses cooldown if bypass is on
    if severity == "CRITICAL" and cfg.get("email_critical_bypass", True):
        with _cd_lock:
            _cooldowns[f"email_{event_key}"] = time.time()  # reset so next non-critical still cools
        return True

    email_min = cfg.get("email_min_severity", "WARNING")
    if SEVERITY_ORDER.get(severity, 0) < SEVERITY_ORDER.get(email_min, 0):
        return False

    cooldown = float(cfg.get("email_cooldown", 120))
    return _can_fire(f"email_{event_key}", cooldown)


# ─── Dispatcher ───────────────────────────────────────────────────────────────

def _dispatch(severity: str, title: str, body: str,
              event_key: str = "generic") -> List[str]:
    cfg = get_config()
    if not cfg.get("master_enabled"):
        return []

    min_sev = cfg.get("min_severity", "WARNING")
    if SEVERITY_ORDER.get(severity, 0) < SEVERITY_ORDER.get(min_sev, 0):
        return []

    queued: List[str] = []

    # Telegram — fire in background thread, don't wait
    if cfg.get("telegram_enabled") and cfg.get("telegram_token") and cfg.get("telegram_chat_id"):
        html = _telegram_msg(severity, title, body)
        t = threading.Thread(
            target=lambda: _telegram_send(cfg["telegram_token"], cfg["telegram_chat_id"], html),
            daemon=True)
        t.start()
        queued.append("telegram")

    # Discord — fire in background thread, don't wait
    if cfg.get("discord_enabled") and cfg.get("discord_webhook_url"):
        t = threading.Thread(
            target=lambda: _discord_send(cfg["discord_webhook_url"], severity, title, body),
            daemon=True)
        t.start()
        queued.append("discord")

    # Email — enqueue (instant return, worker sends asynchronously)
    if _should_email(cfg, event_key, severity):
        if _email_enqueue(cfg, severity, title, body):
            queued.append("email")

    _add_log(severity, title, body, queued)

    # Persist to database
    try:
        import database
        database.log_alert(event_key, severity, f"{title}: {body}", queued, bool(queued))
    except Exception:
        pass

    # Forward to SIEM
    try:
        import siem
        siem.send_alert_event(event_key, severity, title)
    except Exception:
        pass

    return queued


def send_alert(severity: str, title: str, body: str, event_key: str = "generic") -> List[str]:
    cfg      = get_config()
    cooldown = float(cfg.get("cooldown_seconds", 60))
    if not _can_fire(event_key, cooldown):
        return []
    return _dispatch(severity, title, body, event_key=event_key)


def send_test_alert(channel: str = "all") -> Dict[str, Any]:
    cfg   = get_config()
    ts    = datetime.now().strftime("%H:%M:%S")
    title = "Test Alert — Threat Intel AI"
    body  = (
        "Status: Connected successfully\n"
        f"Time: {ts}\n"
        "Platform: Threat Intel AI Network Security\n"
        "Note: Alerts will fire automatically when spikes or threats are detected"
    )
    queued: List[str] = []

    if channel in ("all", "telegram") and cfg.get("telegram_enabled"):
        html = _telegram_msg("INFO", title, body)
        threading.Thread(
            target=lambda: _telegram_send(cfg.get("telegram_token",""), cfg.get("telegram_chat_id",""), html),
            daemon=True).start()
        queued.append("telegram")

    if channel in ("all", "discord") and cfg.get("discord_enabled"):
        threading.Thread(
            target=lambda: _discord_send(cfg.get("discord_webhook_url",""), "INFO", title, body),
            daemon=True).start()
        queued.append("discord")

    if channel in ("all", "email") and cfg.get("email_enabled"):
        if _email_enqueue(cfg, "INFO", title, body):
            queued.append("email")

    _add_log("INFO", title, body, queued)
    return {"sent_to": queued, "ok": len(queued) > 0}


# ─── Smart detection ──────────────────────────────────────────────────────────

_history: deque = deque(maxlen=300)  # (timestamp, tcp_count, threat_count)
_history_lock = threading.Lock()

# Sustained attack tracking
_threat_nonzero_since: Optional[float] = None
_sustained_alerted = False


def record_snapshot(tcp_count: int, threat_count: int) -> None:
    with _history_lock:
        _history.append((time.time(), tcp_count, threat_count))


def _rolling_stats(values: List[float]):
    if len(values) < 2:
        return None, None
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    std = variance ** 0.5
    return mean, std


def check_spikes(tcp_count: int, threat_count: int) -> None:
    global _threat_nonzero_since, _sustained_alerted
    cfg = get_config()
    if not cfg.get("master_enabled"):
        return

    window  = float(cfg.get("spike_window_seconds", 60))
    std_mul = float(cfg.get("spike_std_multiplier", 2.0))
    min_pct = float(cfg.get("spike_min_pct", 40))
    now     = time.time()

    with _history_lock:
        snap = list(_history)

    window_vals = [(tc, thr) for ts, tc, thr in snap if now - ts <= window]
    if len(window_vals) < 3:
        return

    tcp_vals = [v[0] for v in window_vals]
    thr_vals = [v[1] for v in window_vals]

    # ── TCP spike ──
    if cfg.get("alert_on_spike"):
        mean_tcp, std_tcp = _rolling_stats(tcp_vals)
        if mean_tcp and mean_tcp > 0:
            threshold = max(mean_tcp + std_mul * std_tcp, mean_tcp * (1 + min_pct / 100))
            if tcp_count > threshold:
                delta = int(tcp_count - mean_tcp)
                severity = "CRITICAL" if tcp_count > mean_tcp * 3 else "HIGH" if tcp_count > mean_tcp * 2 else "WARNING"
                send_alert(
                    severity=severity,
                    title="Network Spike Detected",
                    body=(
                        f"TCP connections surged to {tcp_count} "
                        f"(+{delta} above {int(mean_tcp)} avg, σ={int(std_tcp):.0f})\n"
                        f"Threshold: {int(threshold)}  |  Possible port scan or flood."
                    ),
                    event_key="spike_tcp",
                )

    # ── Threat spike ──
    if cfg.get("alert_on_spike"):
        mean_thr, std_thr = _rolling_stats(thr_vals)
        if mean_thr and mean_thr > 0:
            thr_threshold = max(mean_thr + std_mul * std_thr, mean_thr * (1 + min_pct / 100))
            if threat_count > thr_threshold:
                delta = int(threat_count - mean_thr)
                send_alert(
                    severity="HIGH",
                    title="Attack Flow Spike",
                    body=(
                        f"ML-flagged attack flows jumped to {threat_count} "
                        f"(+{delta} above {int(mean_thr)} avg)\n"
                        f"Possible active intrusion attempt."
                    ),
                    event_key="spike_threat",
                )

    # ── Sustained attack ──
    if cfg.get("alert_on_sustained"):
        sustained_secs = float(cfg.get("sustained_seconds", 30))
        if threat_count > 0:
            if _threat_nonzero_since is None:
                _threat_nonzero_since = now
                _sustained_alerted    = False
            elif not _sustained_alerted and (now - _threat_nonzero_since) >= sustained_secs:
                duration = int(now - _threat_nonzero_since)
                send_alert(
                    severity="CRITICAL",
                    title="Sustained Attack Ongoing",
                    body=(
                        f"Attack flows have persisted for {duration}s continuously.\n"
                        f"Current attack count: {threat_count}\n"
                        f"Immediate investigation recommended."
                    ),
                    event_key="sustained_attack",
                )
                _sustained_alerted = True
        else:
            _threat_nonzero_since = None
            _sustained_alerted    = False


# ─── Convenience callers from app.py ─────────────────────────────────────────

def notify_threat_detected(ip: str, reason: str, threat_prob: float) -> None:
    cfg = get_config()
    if not cfg.get("master_enabled") or not cfg.get("alert_on_threat"):
        return
    pct = int(threat_prob * 100)
    severity = "CRITICAL" if pct >= 80 else "HIGH" if pct >= 60 else "WARNING"
    send_alert(
        severity=severity,
        title="Threat Detected",
        body=f"IP: {ip}\nReason: {reason}\nConfidence: {pct}%",
        event_key=f"threat_{ip}",
    )


def notify_ip_blocked(ip: str, reason: str) -> None:
    cfg = get_config()
    if not cfg.get("master_enabled") or not cfg.get("alert_on_block"):
        return
    send_alert(
        severity="HIGH",
        title="IP Auto-Blocked by IPS",
        body=f"Firewall rule created for: {ip}\nReason: {reason}",
        event_key=f"block_{ip}",
    )


load_config()
