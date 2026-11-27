# waf_middleware.py — WAF using a dedicated HTTP model (waf_model.py)
# Falls back to the network-flow model if the WAF model hasn't been trained yet.

import threading
import traceback
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from flask import jsonify, request

# ── Model state ───────────────────────────────────────────────────────────────

ML_LOADED    = False
model        = None
scaler       = None
feature_names: List[str] = []
_using_waf_model = False   # True = dedicated WAF model; False = fallback

_waf_blocked: Dict[str, Any] = {}
_waf_lock = threading.Lock()


def load_ml_model() -> None:
    global ML_LOADED, model, scaler, feature_names, _using_waf_model

    # 1. Try dedicated WAF model first
    try:
        from waf_model import load_waf_model, WAF_FEATURES
        m, s, feats = load_waf_model()
        if m is not None:
            model, scaler, feature_names = m, s, feats
            ML_LOADED = True
            _using_waf_model = True
            print(f"WAF: Dedicated WAF model loaded ({len(feature_names)} features)")
            return
    except Exception as e:
        print(f"WAF: dedicated model load error: {e}")

    # 2. Fall back to the network-flow model
    try:
        import joblib
        mp = Path("models/best_threat_model.pkl")
        sp = Path("models/scaler.pkl")
        fp = Path("models/feature_names.txt")
        if mp.is_file() and sp.is_file() and fp.is_file():
            model = joblib.load(mp)
            scaler = joblib.load(sp)
            with open(fp, encoding="utf-8") as f:
                feature_names = [line.strip() for line in f if line.strip()]
            ML_LOADED = True
            _using_waf_model = False
            print(f"WAF: Using network-flow fallback model ({len(feature_names)} features)")
        else:
            print("WAF: No model available — protection inactive")
    except Exception as e:
        print(f"WAF: fallback model load error: {e}")


load_ml_model()


# ── Feature extraction ────────────────────────────────────────────────────────

def _extract_dedicated() -> Dict[str, float]:
    from waf_model import extract_waf_features
    url  = request.url or ""
    body = (request.get_data(as_text=True) or "")[:65536]
    ua   = request.headers.get("User-Agent", "")
    return extract_waf_features(url, request.method, body, ua)


def _extract_fallback() -> Dict[str, float]:
    """Build a feature dict padded to the network-flow feature set."""
    import re
    url  = request.url or ""
    body = (request.get_data(as_text=True) or "")[:65536]
    ua   = request.headers.get("User-Agent", "")
    sql_kws = ["select", "union", "insert", "drop", "exec", "execute",
               "declare", "cast", "create", "alter", "truncate"]
    base: Dict[str, float] = {f: 0.0 for f in feature_names}
    base["url_length"]         = min(len(url) / 1000, 1.0)
    base["num_params"]         = float(url.count("&") + url.count("="))
    base["num_special_chars"]  = float(url.count("'") + url.count('"') + url.count(";"))
    base["body_length"]        = min(len(body) / 10000, 1.0)
    base["has_sql_keywords"]   = 1.0 if any(re.search(r"\b" + k + r"\b", body.lower()) for k in sql_kws) else 0.0
    base["has_xss_patterns"]   = 1.0 if any(p in body.lower() for p in ["<script", "javascript:", "alert(", "onerror"]) else 0.0
    base["is_bot"]             = 1.0 if any(b in ua.lower() for b in ["bot", "crawler", "scanner"]) else 0.0
    base["sql_injection_score"]= min(body.lower().count("'") / 10, 1.0)
    base["xss_score"]          = min(body.lower().count("<") / 10, 1.0)
    unique = len(set(body)) if body else 0
    base["entropy"]            = min(unique / 50, 1.0)
    return base


def _extract_features() -> Dict[str, float]:
    return _extract_dedicated() if _using_waf_model else _extract_fallback()


# ── WAF decorator ─────────────────────────────────────────────────────────────

def waf_protect(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not ML_LOADED:
            return func(*args, **kwargs)

        client_ip = request.remote_addr or "unknown"
        if request.path in ("/health", "/ping", "/waf-status", "/api/health"):
            return func(*args, **kwargs)

        try:
            feats = _extract_features()
            vec   = np.array([feats.get(f, 0.0) for f in feature_names],
                             dtype=np.float64).reshape(1, -1)
            X_s   = scaler.transform(vec)
            pred  = model.predict(X_s)[0]
            proba = model.predict_proba(X_s)[0]
            conf  = float(max(proba) * 100)
            threat_prob = float(proba[1])

            if pred == 1 and conf > 70:
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with _waf_lock:
                    if len(_waf_blocked) >= 10_000:
                        oldest = sorted(_waf_blocked.keys(),
                                        key=lambda k: _waf_blocked[k].get("first_seen", ""))
                        for k in oldest[:1_000]:
                            del _waf_blocked[k]
                    rec = _waf_blocked.get(client_ip)
                    if rec is None:
                        _waf_blocked[client_ip] = {
                            "ip": client_ip, "count": 1,
                            "last_reason": f"ML {conf:.1f}%",
                            "first_seen": now, "last_seen": now,
                        }
                    else:
                        rec["count"] += 1
                        rec["last_reason"] = f"ML {conf:.1f}%"
                        rec["last_seen"] = now
                return jsonify({"status": "blocked", "reason": "ML detected threat",
                                "confidence": conf}), 403

        except Exception as e:
            print(f"WAF error [{request.method} {request.path}]: {e}\n"
                  f"{traceback.format_exc()}")

        return func(*args, **kwargs)
    return wrapper


# ── Metrics ───────────────────────────────────────────────────────────────────

def get_waf_metrics() -> Dict[str, Any]:
    with _waf_lock:
        ips = sorted(_waf_blocked.values(),
                     key=lambda x: x.get("last_seen", ""), reverse=True)
        return {"blocked_count": len(ips), "blocked_ips": ips[:100]}


def get_waf_status() -> Dict[str, Any]:
    return {
        "ml_loaded":       ML_LOADED,
        "using_waf_model": _using_waf_model,
        "features":        len(feature_names),
        "status":          "active" if ML_LOADED else "inactive",
    }
