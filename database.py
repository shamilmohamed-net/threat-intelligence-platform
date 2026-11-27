# database.py — SQLite persistence: flows, alerts, blocked IPs, DNS events

import json
import queue
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path("data") / "threatintel.db"
_write_queue: queue.Queue = queue.Queue(maxsize=10_000)
_initialized = False


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    global _initialized
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = _get_conn()
    with conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS flows (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            src_ip TEXT,
            dst_ip TEXT,
            src_port INTEGER,
            dst_port INTEGER,
            protocol TEXT,
            duration_ms REAL,
            total_bytes INTEGER,
            total_packets INTEGER,
            is_threat INTEGER DEFAULT 0,
            threat_probability REAL,
            threat_level TEXT,
            prediction TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_flows_ts ON flows(ts);
        CREATE INDEX IF NOT EXISTS idx_flows_src_ip ON flows(src_ip);
        CREATE INDEX IF NOT EXISTS idx_flows_is_threat ON flows(is_threat);

        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            event_key TEXT,
            severity TEXT,
            message TEXT,
            channels TEXT,
            ok INTEGER DEFAULT 1
        );
        CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts);
        CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);

        CREATE TABLE IF NOT EXISTS blocked_ips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            ip TEXT NOT NULL,
            reason TEXT,
            confidence REAL,
            threat_probability REAL,
            direction TEXT DEFAULT 'both',
            source TEXT DEFAULT 'IPS'
        );
        CREATE INDEX IF NOT EXISTS idx_blocked_ips_ip ON blocked_ips(ip);
        CREATE INDEX IF NOT EXISTS idx_blocked_ips_ts ON blocked_ips(ts);

        CREATE TABLE IF NOT EXISTS dns_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            domain TEXT NOT NULL,
            resolved TEXT,
            record_type TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_dns_ts ON dns_events(ts);
        CREATE INDEX IF NOT EXISTS idx_dns_domain ON dns_events(domain);
        """)
    conn.close()
    _initialized = True


def _writer_thread() -> None:
    conn = _get_conn()
    batch: List = []
    last_flush = time.time()
    while True:
        try:
            item = _write_queue.get(timeout=1.0)
            batch.append(item)
        except queue.Empty:
            pass
        if batch and (len(batch) >= 50 or time.time() - last_flush > 2.0):
            try:
                with conn:
                    for sql, params in batch:
                        conn.execute(sql, params)
                batch.clear()
                last_flush = time.time()
            except Exception as e:
                print(f"[db] write error: {e}")
                batch.clear()


def _enqueue(sql: str, params: tuple) -> None:
    try:
        _write_queue.put_nowait((sql, params))
    except queue.Full:
        pass  # drop under pressure — telemetry is non-critical


def log_flow(flow: Dict[str, Any]) -> None:
    ml = flow.get("ml") or {}
    _enqueue(
        """INSERT INTO flows
           (ts, src_ip, dst_ip, src_port, dst_port, protocol,
            duration_ms, total_bytes, total_packets,
            is_threat, threat_probability, threat_level, prediction)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            flow.get("ts", datetime.now().isoformat()),
            flow.get("src_ip"), flow.get("dst_ip"),
            flow.get("src_port"), flow.get("dst_port"),
            flow.get("protocol", "TCP"),
            flow.get("duration_ms"), flow.get("total_bytes"), flow.get("total_packets"),
            1 if ml.get("is_threat") else 0,
            ml.get("threat_probability"),
            ml.get("threat_level"),
            ml.get("prediction"),
        ),
    )


def log_alert(event_key: str, severity: str, message: str,
              channels: List[str], ok: bool) -> None:
    _enqueue(
        "INSERT INTO alerts (ts, event_key, severity, message, channels, ok) VALUES (?,?,?,?,?,?)",
        (datetime.now().isoformat(), event_key, severity, message,
         json.dumps(channels), 1 if ok else 0),
    )


def log_blocked_ip(ip: str, reason: str, confidence: float,
                   threat_probability: float, direction: str = "both",
                   source: str = "IPS") -> None:
    _enqueue(
        """INSERT INTO blocked_ips
           (ts, ip, reason, confidence, threat_probability, direction, source)
           VALUES (?,?,?,?,?,?,?)""",
        (datetime.now().isoformat(), ip, reason,
         round(float(confidence), 4), round(float(threat_probability), 4),
         direction, source),
    )


def log_dns_event(domain: str, resolved: str, record_type: str) -> None:
    _enqueue(
        "INSERT INTO dns_events (ts, domain, resolved, record_type) VALUES (?,?,?,?)",
        (datetime.now().isoformat(), domain, resolved, record_type),
    )


def query_flows(hours: int = 24, limit: int = 500,
                threats_only: bool = False) -> List[Dict]:
    conn = _get_conn()
    try:
        where = "WHERE ts >= datetime('now', ?)"
        params: list = [f"-{hours} hours"]
        if threats_only:
            where += " AND is_threat = 1"
        cur = conn.execute(
            f"SELECT * FROM flows {where} ORDER BY ts DESC LIMIT ?",
            params + [limit],
        )
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def query_alerts(hours: int = 24, limit: int = 200) -> List[Dict]:
    conn = _get_conn()
    try:
        cur = conn.execute(
            "SELECT * FROM alerts WHERE ts >= datetime('now', ?) ORDER BY ts DESC LIMIT ?",
            (f"-{hours} hours", limit),
        )
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def query_blocked_ips(hours: int = 168, limit: int = 200) -> List[Dict]:
    conn = _get_conn()
    try:
        cur = conn.execute(
            """SELECT * FROM blocked_ips
               WHERE ts >= datetime('now', ?) ORDER BY ts DESC LIMIT ?""",
            (f"-{hours} hours", limit),
        )
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def query_dns_events(hours: int = 24, limit: int = 200) -> List[Dict]:
    conn = _get_conn()
    try:
        cur = conn.execute(
            """SELECT * FROM dns_events
               WHERE ts >= datetime('now', ?) ORDER BY ts DESC LIMIT ?""",
            (f"-{hours} hours", limit),
        )
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def get_stats(hours: int = 24) -> Dict[str, Any]:
    conn = _get_conn()
    try:
        since = f"-{hours} hours"
        flow_count = conn.execute(
            "SELECT COUNT(*) FROM flows WHERE ts >= datetime('now', ?)", (since,)
        ).fetchone()[0]
        threat_count = conn.execute(
            "SELECT COUNT(*) FROM flows WHERE ts >= datetime('now', ?) AND is_threat=1",
            (since,),
        ).fetchone()[0]
        alert_count = conn.execute(
            "SELECT COUNT(*) FROM alerts WHERE ts >= datetime('now', ?)", (since,)
        ).fetchone()[0]
        blocked_count = conn.execute(
            "SELECT COUNT(DISTINCT ip) FROM blocked_ips WHERE ts >= datetime('now', ?)",
            (since,),
        ).fetchone()[0]
        return {
            "flows": flow_count,
            "threats": threat_count,
            "alerts": alert_count,
            "blocked_ips": blocked_count,
            "hours": hours,
        }
    finally:
        conn.close()


# Initialise on import
init_db()
threading.Thread(target=_writer_thread, daemon=True, name="db-writer").start()
