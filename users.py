# users.py — Multi-user RBAC backed by SQLite

import hashlib
import os
import secrets
import sqlite3
import threading
import time
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import jsonify, redirect, session

DB_PATH = Path("data") / "users.db"
_lock   = threading.Lock()

ROLES       = {"admin", "viewer"}
ROLE_ADMIN  = "admin"
ROLE_VIEWER = "viewer"

_login_attempts: Dict[str, List[float]] = {}
_login_lock = threading.Lock()
_LOGIN_MAX   = 5
_LOGIN_SECS  = 900   # 15 minutes


# ── DB init ───────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    c = sqlite3.connect(str(DB_PATH), timeout=15.0, check_same_thread=False)
    c.execute("PRAGMA journal_mode=WAL")
    c.row_factory = sqlite3.Row
    return c


def _init_db() -> None:
    c = _conn()
    with c:
        c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            salt TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'viewer',
            created_at TEXT DEFAULT (datetime('now')),
            last_login TEXT,
            active INTEGER DEFAULT 1
        )""")
    c.close()


# ── Password hashing ──────────────────────────────────────────────────────────

def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt.encode(), 200_000
    ).hex()


# ── CRUD ──────────────────────────────────────────────────────────────────────

def create_user(username: str, password: str,
                role: str = ROLE_VIEWER) -> Dict[str, Any]:
    if role not in ROLES:
        return {"ok": False, "error": f"Invalid role: {role}"}
    if len(password) < 12:
        return {"ok": False, "error": "Password must be at least 12 characters"}
    salt = secrets.token_hex(16)
    pw_hash = _hash(password, salt)
    c = _conn()
    try:
        with c:
            c.execute(
                "INSERT INTO users (username, salt, password_hash, role) VALUES (?,?,?,?)",
                (username, salt, pw_hash, role),
            )
        return {"ok": True, "username": username, "role": role}
    except sqlite3.IntegrityError:
        return {"ok": False, "error": "Username already exists"}
    finally:
        c.close()


def authenticate(username: str, password: str) -> Optional[Dict[str, Any]]:
    c = _conn()
    try:
        row = c.execute(
            "SELECT * FROM users WHERE username=? AND active=1", (username,)
        ).fetchone()
        if row is None:
            return None
        expected = _hash(password, row["salt"])
        if not secrets.compare_digest(expected, row["password_hash"]):
            return None
        c.execute(
            "UPDATE users SET last_login=datetime('now') WHERE id=?", (row["id"],)
        )
        c.commit()
        return {"id": row["id"], "username": row["username"], "role": row["role"]}
    finally:
        c.close()


def list_users() -> List[Dict[str, Any]]:
    c = _conn()
    try:
        rows = c.execute(
            "SELECT id, username, role, created_at, last_login, active FROM users ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        c.close()


def update_user(user_id: int, **kwargs) -> Dict[str, Any]:
    updates: Dict[str, Any] = {}
    if "password" in kwargs:
        pw = kwargs.pop("password")
        if len(pw) < 12:
            return {"ok": False, "error": "Password must be at least 12 characters"}
        salt = secrets.token_hex(16)
        updates["salt"] = salt
        updates["password_hash"] = _hash(pw, salt)
    for k, v in kwargs.items():
        if k in ("role", "active", "username"):
            if k == "role" and v not in ROLES:
                return {"ok": False, "error": f"Invalid role: {v}"}
            updates[k] = v
    if not updates:
        return {"ok": False, "error": "Nothing to update"}
    set_clause = ", ".join(f"{k}=?" for k in updates)
    vals = list(updates.values()) + [user_id]
    c = _conn()
    try:
        with c:
            c.execute(f"UPDATE users SET {set_clause} WHERE id=?", vals)
        return {"ok": True}
    except sqlite3.IntegrityError as e:
        return {"ok": False, "error": str(e)}
    finally:
        c.close()


def delete_user(user_id: int) -> Dict[str, Any]:
    c = _conn()
    try:
        with c:
            c.execute("DELETE FROM users WHERE id=?", (user_id,))
        return {"ok": True}
    finally:
        c.close()


# ── Rate limiting ─────────────────────────────────────────────────────────────

def check_lockout(ip: str) -> bool:
    now = time.time()
    with _login_lock:
        recent = [t for t in _login_attempts.get(ip, [])
                  if now - t < _LOGIN_SECS]
        _login_attempts[ip] = recent
        return len(recent) >= _LOGIN_MAX


def record_failed(ip: str) -> None:
    now = time.time()
    with _login_lock:
        attempts = _login_attempts.get(ip, [])
        attempts.append(now)
        _login_attempts[ip] = attempts[-(_LOGIN_MAX * 2):]


def clear_failed(ip: str) -> None:
    with _login_lock:
        _login_attempts.pop(ip, None)


# ── Flask decorators ──────────────────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user"):
            return redirect("/login")
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        user = session.get("user")
        if not user:
            return redirect("/login")
        if user.get("role") != ROLE_ADMIN:
            return jsonify({"error": "Admin access required"}), 403
        return f(*args, **kwargs)
    return decorated


def api_login_required(f):
    """Allows both admin and viewer."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user"):
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated


def get_current_user() -> Optional[Dict[str, Any]]:
    return session.get("user")


def is_admin() -> bool:
    u = session.get("user")
    return bool(u and u.get("role") == ROLE_ADMIN)


# ── Bootstrap default admin ───────────────────────────────────────────────────

_init_db()

if not list_users():
    # No hard-coded credentials: use ADMIN_PASSWORD if set, otherwise generate
    # a strong random password and show it once in the console.
    _admin_pw = os.environ.get("ADMIN_PASSWORD") or secrets.token_urlsafe(18)
    _res = create_user("admin", _admin_pw, ROLE_ADMIN)
    if _res.get("ok"):
        print("=" * 60)
        print("RBAC: Initial admin account created")
        print("  Username: admin")
        if os.environ.get("ADMIN_PASSWORD"):
            print("  Password: (taken from the ADMIN_PASSWORD environment variable)")
        else:
            print(f"  Password: {_admin_pw}")
            print("  This is shown only once. Change it at /admin/users")
        print("=" * 60)
    del _admin_pw
