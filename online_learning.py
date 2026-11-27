# online_learning.py — Incremental model updates via SGD partial_fit

import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import joblib
    from sklearn.linear_model import SGDClassifier
    from sklearn.preprocessing import StandardScaler
    ONLINE_ML_OK = True
except ImportError:
    ONLINE_ML_OK = False

_lock = threading.Lock()
_sample_buffer: deque = deque(maxlen=5_000)  # (vec, label) pairs
_online_model: Optional[Any] = None
_online_scaler: Optional[Any] = None
_feature_names: List[str] = []
_samples_seen: int = 0
_last_update_time: float = time.time()

UPDATE_INTERVAL = 300.0   # seconds between retrains
MIN_SAMPLES = 100          # minimum buffer size to trigger update

ONLINE_MODEL_PATH = Path("models") / "online_model.pkl"
ONLINE_SCALER_PATH = Path("models") / "online_scaler.pkl"


def _load_feature_names() -> List[str]:
    fp = Path("models") / "feature_names.txt"
    if fp.is_file():
        with open(fp, encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    return []


def init(feature_names: Optional[List[str]] = None) -> None:
    global _online_model, _online_scaler, _feature_names
    if not ONLINE_ML_OK:
        return
    _feature_names = feature_names or _load_feature_names()
    if not _feature_names:
        return
    if ONLINE_MODEL_PATH.is_file() and ONLINE_SCALER_PATH.is_file():
        try:
            _online_model = joblib.load(ONLINE_MODEL_PATH)
            _online_scaler = joblib.load(ONLINE_SCALER_PATH)
            print("[online_learning] Loaded existing online model")
            return
        except Exception:
            pass
    _online_model = SGDClassifier(
        loss="log_loss", penalty="l2", alpha=1e-4,
        class_weight="balanced", random_state=42,
    )
    _online_scaler = StandardScaler()
    print("[online_learning] Initialised fresh SGD online model")


def add_sample(features: Dict[str, float], is_threat: bool) -> None:
    if not ONLINE_ML_OK or not _feature_names:
        return
    vec = [float(features.get(f, 0.0)) for f in _feature_names]
    with _lock:
        _sample_buffer.append((vec, 1 if is_threat else 0))


def _do_update() -> Optional[Dict[str, Any]]:
    global _online_model, _online_scaler, _samples_seen, _last_update_time
    if not ONLINE_ML_OK or _online_model is None:
        return None
    with _lock:
        if len(_sample_buffer) < MIN_SAMPLES:
            return None
        batch = list(_sample_buffer)
        _sample_buffer.clear()

    X = np.array([s[0] for s in batch], dtype=np.float64)
    y = np.array([s[1] for s in batch], dtype=np.int32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).clip(-1e10, 1e10)

    _online_scaler.partial_fit(X)
    X_s = _online_scaler.transform(X)
    try:
        _online_model.partial_fit(X_s, y, classes=[0, 1])
    except Exception as e:
        print(f"[online_learning] partial_fit error: {e}")
        return None

    _samples_seen += len(batch)
    _last_update_time = time.time()

    try:
        Path("models").mkdir(exist_ok=True)
        joblib.dump(_online_model, ONLINE_MODEL_PATH)
        joblib.dump(_online_scaler, ONLINE_SCALER_PATH)
    except Exception as e:
        print(f"[online_learning] save error: {e}")

    n_threats = int(y.sum())
    print(f"[online_learning] Updated: {len(batch)} samples ({n_threats} threats), "
          f"total seen={_samples_seen}")
    return {"samples": len(batch), "threats": n_threats, "total_seen": _samples_seen}


def trigger_update() -> Optional[Dict[str, Any]]:
    """Force an update right now (called from API endpoint)."""
    return _do_update()


def predict(features: Dict[str, float]) -> Optional[Dict[str, Any]]:
    if not ONLINE_ML_OK or _online_model is None or _samples_seen < 50:
        return None
    vec = np.array([[features.get(f, 0.0) for f in _feature_names]], dtype=np.float64)
    vec = np.nan_to_num(vec, nan=0.0).clip(-1e10, 1e10)
    X_s = _online_scaler.transform(vec)
    try:
        pred = _online_model.predict(X_s)[0]
        proba = _online_model.predict_proba(X_s)[0]
        return {
            "is_threat": bool(pred == 1),
            "threat_probability": float(proba[1]),
            "source": "online_model",
        }
    except Exception:
        return None


def get_status() -> Dict[str, Any]:
    with _lock:
        buf = len(_sample_buffer)
    return {
        "enabled": ONLINE_ML_OK and _online_model is not None,
        "samples_seen": _samples_seen,
        "buffer_size": buf,
        "feature_count": len(_feature_names),
        "last_update_ts": _last_update_time,
        "update_interval_s": UPDATE_INTERVAL,
        "min_samples": MIN_SAMPLES,
    }


def _update_loop() -> None:
    while True:
        time.sleep(60)
        with _lock:
            buf = len(_sample_buffer)
        if buf >= MIN_SAMPLES and (time.time() - _last_update_time) >= UPDATE_INTERVAL:
            _do_update()


if ONLINE_ML_OK:
    threading.Thread(target=_update_loop, daemon=True, name="online-learning").start()
