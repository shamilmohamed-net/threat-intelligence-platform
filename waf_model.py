# waf_model.py — Dedicated WAF model trainer (HTTP-specific features)
# Trains on synthetic OWASP-style data; swap _generate_dataset() for a real
# dataset (e.g. CSIC 2010, HTTPCSIC) when available.

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    WAF_ML_OK = True
except ImportError:
    WAF_ML_OK = False

WAF_MODEL_PATH  = Path("models") / "waf_model.pkl"
WAF_SCALER_PATH = Path("models") / "waf_scaler.pkl"
WAF_FEAT_PATH   = Path("models") / "waf_feature_names.txt"

# 24 HTTP-specific features (matches extract_waf_features() below)
WAF_FEATURES: List[str] = [
    "url_length", "num_params", "num_special_chars", "num_slashes",
    "num_dots", "num_equals", "body_length", "has_sql_keywords",
    "has_xss_patterns", "is_bot", "sql_injection_score", "xss_score",
    "entropy", "num_digits", "num_alpha", "path_length",
    "has_null_bytes", "has_path_traversal", "has_command_injection",
    "content_type_mismatch", "unusual_method", "large_body",
    "many_params", "url_entropy",
]


# ── Synthetic training data ───────────────────────────────────────────────────

def _generate_dataset(n_benign: int = 10_000,
                      n_attack: int = 10_000) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)

    def _entropy(n: int) -> float:
        return float(rng.uniform(3.0, 4.5)) if n < 100 else float(rng.uniform(4.0, 6.5))

    def benign() -> List[float]:
        url_len = int(rng.integers(10, 150))
        n_params = int(rng.integers(0, 5))
        body = int(rng.integers(0, 2000))
        return [
            url_len, n_params, int(rng.integers(0, 8)),
            int(rng.integers(1, 6)), int(rng.integers(0, 4)), n_params,
            body, 0.0, 0.0, 0.0, 0.0, 0.0,
            _entropy(url_len),
            int(rng.integers(0, 20)), int(rng.integers(5, 50)), int(rng.integers(5, 80)),
            0.0, 0.0, 0.0, 0.0, 0.0,
            1.0 if body > 50_000 else 0.0,
            1.0 if n_params > 20 else 0.0,
            _entropy(url_len),
        ]

    def sqli() -> List[float]:
        url_len = int(rng.integers(80, 600))
        n_params = int(rng.integers(2, 20))
        return [
            url_len, n_params, int(rng.integers(10, 50)),
            int(rng.integers(2, 10)), int(rng.integers(3, 20)), n_params,
            int(rng.integers(0, 1000)), 1.0, 0.0, 0.0,
            float(rng.uniform(0.3, 1.0)), 0.0,
            float(rng.uniform(4.5, 7.0)),
            int(rng.integers(5, 40)), int(rng.integers(10, 80)), int(rng.integers(30, 300)),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0 if n_params > 10 else 0.0,
            float(rng.uniform(4.5, 7.0)),
        ]

    def xss() -> List[float]:
        url_len = int(rng.integers(60, 500))
        n_params = int(rng.integers(1, 12))
        return [
            url_len, n_params, int(rng.integers(15, 60)),
            int(rng.integers(1, 8)), int(rng.integers(2, 15)), n_params,
            int(rng.integers(100, 5000)), 0.0, 1.0, 0.0, 0.0,
            float(rng.uniform(0.3, 1.0)),
            float(rng.uniform(4.0, 6.5)),
            int(rng.integers(0, 20)), int(rng.integers(5, 50)), int(rng.integers(20, 200)),
            0.0, 0.0, 0.0, 0.0, 0.0,
            1.0 if int(rng.integers(100, 5000)) > 50_000 else 0.0,
            0.0, float(rng.uniform(4.0, 6.5)),
        ]

    def path_traversal() -> List[float]:
        url_len = int(rng.integers(50, 400))
        return [
            url_len, int(rng.integers(0, 6)), int(rng.integers(10, 40)),
            int(rng.integers(4, 20)), int(rng.integers(6, 25)), int(rng.integers(0, 5)),
            int(rng.integers(0, 300)), 0.0, 0.0, 0.0, 0.0, 0.0,
            float(rng.uniform(3.5, 5.5)),
            int(rng.integers(0, 15)), int(rng.integers(5, 40)), int(rng.integers(25, 150)),
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            float(rng.uniform(3.5, 5.5)),
        ]

    def cmd_injection() -> List[float]:
        url_len = int(rng.integers(60, 500))
        n_params = int(rng.integers(1, 10))
        return [
            url_len, n_params, int(rng.integers(12, 45)),
            int(rng.integers(2, 12)), int(rng.integers(2, 15)), n_params,
            int(rng.integers(0, 2000)), 0.0, 0.0, 0.0, 0.0, 0.0,
            float(rng.uniform(4.0, 7.0)),
            int(rng.integers(0, 25)), int(rng.integers(5, 55)), int(rng.integers(20, 200)),
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            float(rng.uniform(4.0, 7.0)),
        ]

    def bot_scanner() -> List[float]:
        url_len = int(rng.integers(5, 120))
        return [
            url_len, int(rng.integers(0, 4)), int(rng.integers(0, 6)),
            int(rng.integers(1, 5)), int(rng.integers(0, 4)), int(rng.integers(0, 3)),
            0, 0.0, 0.0, 1.0, 0.0, 0.0,
            float(rng.uniform(2.0, 4.0)),
            int(rng.integers(0, 12)), int(rng.integers(3, 35)), int(rng.integers(5, 80)),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            float(rng.uniform(2.0, 4.0)),
        ]

    attack_fns = [sqli, xss, path_traversal, cmd_injection, bot_scanner]
    X_b = np.array([benign() for _ in range(n_benign)], dtype=np.float64)
    X_a = np.array([attack_fns[i % len(attack_fns)]() for i in range(n_attack)],
                   dtype=np.float64)
    X = np.vstack([X_b, X_a])
    y = np.array([0] * n_benign + [1] * n_attack)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


# ── Training ──────────────────────────────────────────────────────────────────

def train_waf_model(log_fn: Callable = print) -> Dict[str, Any]:
    if not WAF_ML_OK:
        return {"ok": False, "error": "ML dependencies not installed"}

    log_fn("WAF: Generating synthetic HTTP training data (10k benign + 10k attack)…")
    X, y = _generate_dataset()
    log_fn(f"WAF: {len(X)} samples, {X.shape[1]} features")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    log_fn("WAF: Training Random Forest (100 trees)…")
    model = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=2,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    model.fit(X_tr_s, y_train)

    pred = model.predict(X_te_s)
    acc = float(accuracy_score(y_test, pred))
    f1  = float(f1_score(y_test, pred))
    log_fn(f"WAF: accuracy={acc:.4f}  f1={f1:.4f}")

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, WAF_MODEL_PATH)
    joblib.dump(scaler, WAF_SCALER_PATH)
    with open(WAF_FEAT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(WAF_FEATURES))
    log_fn("WAF: Dedicated model saved to models/waf_model.pkl")

    return {"ok": True, "accuracy": f"{acc:.4f}", "f1": f"{f1:.4f}",
            "features": len(WAF_FEATURES)}


def load_waf_model() -> Tuple[Optional[Any], Optional[Any], List[str]]:
    if not WAF_ML_OK:
        return None, None, WAF_FEATURES
    if not (WAF_MODEL_PATH.is_file() and WAF_SCALER_PATH.is_file()):
        return None, None, WAF_FEATURES
    try:
        m = joblib.load(WAF_MODEL_PATH)
        s = joblib.load(WAF_SCALER_PATH)
        return m, s, WAF_FEATURES
    except Exception as e:
        print(f"[waf_model] load error: {e}")
        return None, None, WAF_FEATURES


# ── Feature extraction from an HTTP request ───────────────────────────────────

def extract_waf_features(url: str, method: str, body: str,
                         user_agent: str) -> Dict[str, float]:
    import math
    import re

    path = url.split("?")[0] if "?" in url else url

    def char_entropy(s: str) -> float:
        if not s:
            return 0.0
        freq = {}
        for c in s:
            freq[c] = freq.get(c, 0) + 1
        total = len(s)
        return -sum((v / total) * math.log2(v / total) for v in freq.values())

    sql_kws = ["select", "union", "insert", "drop", "exec", "execute",
               "declare", "cast", "create", "alter", "truncate", "delete", "from", "where"]
    xss_pats = ["<script", "javascript:", "alert(", "onerror", "onload",
                "document.cookie", "eval(", "<iframe", "src=data:"]
    cmd_pats  = [";ls", ";cat", "|ls", "|id", "&&id", "$(", "`id`", "/etc/passwd"]
    trav_pats = ["../", "..\\", "%2e%2e", "..%2f"]

    combined = (url + " " + body).lower()

    n_params = url.count("&") + (1 if "?" in url else 0)
    body_len = len(body)

    return {
        "url_length":            float(len(url)),
        "num_params":            float(n_params),
        "num_special_chars":     float(sum(url.count(c) for c in ("'", '"', ";", "-", "\\"))),
        "num_slashes":           float(url.count("/")),
        "num_dots":              float(url.count(".")),
        "num_equals":            float(url.count("=")),
        "body_length":           float(min(body_len, 65536)),
        "has_sql_keywords":      1.0 if any(re.search(r"\b" + k + r"\b", combined) for k in sql_kws) else 0.0,
        "has_xss_patterns":      1.0 if any(p in combined for p in xss_pats) else 0.0,
        "is_bot":                1.0 if any(b in user_agent.lower() for b in ["bot", "crawler", "scanner", "nmap", "sqlmap", "nikto"]) else 0.0,
        "sql_injection_score":   min(combined.count("'") / 5.0, 1.0),
        "xss_score":             min(combined.count("<") / 5.0, 1.0),
        "entropy":               char_entropy(url),
        "num_digits":            float(sum(c.isdigit() for c in url)),
        "num_alpha":             float(sum(c.isalpha() for c in url)),
        "path_length":           float(len(path)),
        "has_null_bytes":        1.0 if "\x00" in combined or "%00" in combined else 0.0,
        "has_path_traversal":    1.0 if any(p in combined for p in trav_pats) else 0.0,
        "has_command_injection": 1.0 if any(p in combined for p in cmd_pats) else 0.0,
        "content_type_mismatch": 0.0,  # set by caller if needed
        "unusual_method":        1.0 if method not in ("GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS") else 0.0,
        "large_body":            1.0 if body_len > 50_000 else 0.0,
        "many_params":           1.0 if n_params > 20 else 0.0,
        "url_entropy":           char_entropy(url),
    }
