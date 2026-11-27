# packet_capture.py — Real-time packet capture with full CIC-IDS2017 feature extraction
# Requires: scapy>=2.5  +  Npcap (https://npcap.com/) on Windows

import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    # Pre-configure Scapy before full import to prevent Windows interface-scan hang
    import scapy.config as _scapy_cfg
    _scapy_cfg.conf.use_pcap = True   # force Npcap backend
    _scapy_cfg.conf.verb = 0          # suppress banner/warnings
    from scapy.all import IP, TCP, UDP, sniff as scapy_sniff, conf as scapy_conf, get_if_list
    SCAPY_OK = True
except Exception:
    SCAPY_OK = False

# Flow is considered idle after this many seconds with no packets
FLOW_IDLE_TIMEOUT = 120.0
# Force-export any flow older than this (prevents stale long-lived flows)
FLOW_ACTIVE_TIMEOUT = 120.0
# Gap between packets that splits active vs idle periods (seconds)
ACTIVE_IDLE_THRESHOLD = 1.0
# Snapshot active flows this often even if not expired (real-time detection)
SNAPSHOT_INTERVAL = 3.0
# Minimum packets in a flow before we run ML on a snapshot
SNAPSHOT_MIN_PACKETS = 5


def _stats(vals: List[float]) -> Tuple[float, float, float, float]:
    """Return (mean, std, max, min). Returns all-zeros for empty input."""
    if not vals:
        return 0.0, 0.0, 0.0, 0.0
    a = np.array(vals, dtype=np.float64)
    return float(a.mean()), float(a.std()), float(a.max()), float(a.min())


class Flow:
    """Accumulates per-packet statistics for one bidirectional network flow."""

    __slots__ = [
        "src_ip", "dst_ip", "src_port", "dst_port", "protocol",
        "start_ts", "last_ts",
        "fwd_sizes", "bwd_sizes",
        "fwd_ts", "bwd_ts", "all_ts",
        "fwd_flags", "bwd_flags",
        "fwd_hdr_bytes", "bwd_hdr_bytes",
        "init_win_fwd", "init_win_bwd",
        "active_periods", "idle_periods",
        "_last_active_start", "_last_pkt_ts",
        "act_data_pkt_fwd", "_min_seg_fwd",
        "_last_snapshot_pkts",
    ]

    def __init__(self, src_ip: str, dst_ip: str, src_port: int, dst_port: int, protocol: int):
        self.src_ip = src_ip
        self.dst_ip = dst_ip
        self.src_port = src_port
        self.dst_port = dst_port
        self.protocol = protocol
        self.start_ts: float = 0.0
        self.last_ts: float = 0.0
        self.fwd_sizes: List[float] = []
        self.bwd_sizes: List[float] = []
        self.fwd_ts: List[float] = []
        self.bwd_ts: List[float] = []
        self.all_ts: List[float] = []
        self.fwd_flags: List[int] = []
        self.bwd_flags: List[int] = []
        self.fwd_hdr_bytes: int = 0
        self.bwd_hdr_bytes: int = 0
        self.init_win_fwd: int = 0
        self.init_win_bwd: int = 0
        self.active_periods: List[float] = []
        self.idle_periods: List[float] = []
        self._last_active_start: float = 0.0
        self._last_pkt_ts: float = 0.0
        self.act_data_pkt_fwd: int = 0
        self._min_seg_fwd: float = float("inf")
        self._last_snapshot_pkts: int = 0

    def add_packet(self, is_fwd: bool, pkt_len: int, hdr_len: int,
                   payload_len: int, flags: int, win: int, ts: float) -> None:
        if self.start_ts == 0.0:
            self.start_ts = ts
            self._last_active_start = ts

        # Track active / idle periods based on inter-packet gap
        if self._last_pkt_ts > 0:
            gap = ts - self._last_pkt_ts
            if gap > ACTIVE_IDLE_THRESHOLD:
                active_dur = self._last_pkt_ts - self._last_active_start
                if active_dur > 0:
                    self.active_periods.append(active_dur)
                self.idle_periods.append(gap)
                self._last_active_start = ts

        self._last_pkt_ts = ts
        self.last_ts = ts
        self.all_ts.append(ts)

        if is_fwd:
            self.fwd_sizes.append(float(pkt_len))
            self.fwd_ts.append(ts)
            self.fwd_flags.append(flags)
            self.fwd_hdr_bytes += hdr_len
            if len(self.fwd_ts) == 1:
                self.init_win_fwd = win
            if payload_len > 0:
                self.act_data_pkt_fwd += 1
                self._min_seg_fwd = min(self._min_seg_fwd, float(payload_len))
        else:
            self.bwd_sizes.append(float(pkt_len))
            self.bwd_ts.append(ts)
            self.bwd_flags.append(flags)
            self.bwd_hdr_bytes += hdr_len
            if len(self.bwd_ts) == 1:
                self.init_win_bwd = win

    @staticmethod
    def _iats_us(timestamps: List[float]) -> List[float]:
        if len(timestamps) < 2:
            return []
        return [(timestamps[i + 1] - timestamps[i]) * 1e6 for i in range(len(timestamps) - 1)]

    @staticmethod
    def _flag_count(flags_list: List[int], bit: int) -> int:
        return sum(1 for f in flags_list if f & bit)

    def total_packets(self) -> int:
        return len(self.fwd_sizes) + len(self.bwd_sizes)

    def extract_features(self) -> Dict[str, float]:
        """Compute all 78 CIC-IDS2017 features from accumulated statistics."""
        dur_us = max((self.last_ts - self.start_ts) * 1e6, 0.0)
        dur_s = max(self.last_ts - self.start_ts, 1e-9)

        fwd_n = len(self.fwd_sizes)
        bwd_n = len(self.bwd_sizes)
        total_pkts = fwd_n + bwd_n
        fwd_bytes = sum(self.fwd_sizes)
        bwd_bytes = sum(self.bwd_sizes)
        total_bytes = fwd_bytes + bwd_bytes
        all_sizes = self.fwd_sizes + self.bwd_sizes

        fpm, fps, fpmax, fpmin = _stats(self.fwd_sizes)
        bpm, bps, bpmax, bpmin = _stats(self.bwd_sizes)
        apm, aps, apmax, apmin = _stats(all_sizes)

        flow_iats = self._iats_us(sorted(self.all_ts))
        fwd_iats = self._iats_us(self.fwd_ts)
        bwd_iats = self._iats_us(self.bwd_ts)

        fi_m, fi_s, fi_max, fi_min = _stats(flow_iats)
        fw_m, fw_s, fw_max, fw_min = _stats(fwd_iats)
        bw_m, bw_s, bw_max, bw_min = _stats(bwd_iats)

        all_flags = self.fwd_flags + self.bwd_flags
        FC = self._flag_count
        fin = FC(all_flags, 0x01)
        syn = FC(all_flags, 0x02)
        rst = FC(all_flags, 0x04)
        psh = FC(all_flags, 0x08)
        ack = FC(all_flags, 0x10)
        urg = FC(all_flags, 0x20)
        ece = FC(all_flags, 0x40)
        cwe = FC(all_flags, 0x80)

        # Finalize active period
        active_p = list(self.active_periods)
        if self._last_active_start > 0 and self.last_ts > self._last_active_start:
            active_p.append(self.last_ts - self._last_active_start)

        act_m, act_s, act_max, act_min = _stats([p * 1e6 for p in active_p])
        idl_m, idl_s, idl_max, idl_min = _stats([p * 1e6 for p in self.idle_periods])

        min_seg = self._min_seg_fwd if self._min_seg_fwd != float("inf") else 0.0

        return {
            "source_port":                float(self.src_port),
            "destination_port":           float(self.dst_port),
            "Flow Duration":              dur_us,
            "Total Fwd Packets":          float(fwd_n),
            "Total Backward Packets":     float(bwd_n),
            "Total Length of Fwd Packets": fwd_bytes,
            "Total Length of Bwd Packets": bwd_bytes,
            "Fwd Packet Length Max":      fpmax,
            "Fwd Packet Length Min":      fpmin,
            "Fwd Packet Length Mean":     fpm,
            "Fwd Packet Length Std":      fps,
            "Bwd Packet Length Max":      bpmax,
            "Bwd Packet Length Min":      bpmin,
            "Bwd Packet Length Mean":     bpm,
            "Bwd Packet Length Std":      bps,
            "Flow Bytes/s":               total_bytes / dur_s,
            "Flow Packets/s":             total_pkts / dur_s,
            "Flow IAT Mean":              fi_m,
            "Flow IAT Std":               fi_s,
            "Flow IAT Max":               fi_max,
            "Flow IAT Min":               fi_min,
            "Fwd IAT Total":              sum(fwd_iats),
            "Fwd IAT Mean":               fw_m,
            "Fwd IAT Std":                fw_s,
            "Fwd IAT Max":                fw_max,
            "Fwd IAT Min":                fw_min,
            "Bwd IAT Total":              sum(bwd_iats),
            "Bwd IAT Mean":               bw_m,
            "Bwd IAT Std":                bw_s,
            "Bwd IAT Max":                bw_max,
            "Bwd IAT Min":                bw_min,
            "Fwd PSH Flags":              float(FC(self.fwd_flags, 0x08)),
            "Bwd PSH Flags":              float(FC(self.bwd_flags, 0x08)),
            "Fwd URG Flags":              float(FC(self.fwd_flags, 0x20)),
            "Bwd URG Flags":              float(FC(self.bwd_flags, 0x20)),
            "Fwd Header Length":          float(self.fwd_hdr_bytes),
            "Bwd Header Length":          float(self.bwd_hdr_bytes),
            "Fwd Packets/s":              fwd_n / dur_s,
            "Bwd Packets/s":              bwd_n / dur_s,
            "Min Packet Length":          apmin,
            "Max Packet Length":          apmax,
            "Packet Length Mean":         apm,
            "Packet Length Std":          aps,
            "Packet Length Variance":     aps ** 2,
            "FIN Flag Count":             float(fin),
            "SYN Flag Count":             float(syn),
            "RST Flag Count":             float(rst),
            "PSH Flag Count":             float(psh),
            "ACK Flag Count":             float(ack),
            "URG Flag Count":             float(urg),
            "CWE Flag Count":             float(cwe),
            "ECE Flag Count":             float(ece),
            "Down/Up Ratio":              bwd_n / fwd_n if fwd_n else 0.0,
            "Average Packet Size":        total_bytes / total_pkts if total_pkts else 0.0,
            "Avg Fwd Segment Size":       fwd_bytes / fwd_n if fwd_n else 0.0,
            "Avg Bwd Segment Size":       bwd_bytes / bwd_n if bwd_n else 0.0,
            "Fwd Avg Bytes/Bulk":         0.0,
            "Fwd Avg Packets/Bulk":       0.0,
            "Fwd Avg Bulk Rate":          0.0,
            "Bwd Avg Bytes/Bulk":         0.0,
            "Bwd Avg Packets/Bulk":       0.0,
            "Bwd Avg Bulk Rate":          0.0,
            "Subflow Fwd Packets":        float(fwd_n),
            "Subflow Fwd Bytes":          fwd_bytes,
            "Subflow Bwd Packets":        float(bwd_n),
            "Subflow Bwd Bytes":          bwd_bytes,
            "Init_Win_bytes_forward":     float(self.init_win_fwd),
            "Init_Win_bytes_backward":    float(self.init_win_bwd),
            "act_data_pkt_fwd":           float(self.act_data_pkt_fwd),
            "min_seg_size_forward":       min_seg,
            "Active Mean":                act_m,
            "Active Std":                 act_s,
            "Active Max":                 act_max,
            "Active Min":                 act_min,
            "Idle Mean":                  idl_m,
            "Idle Std":                   idl_s,
            "Idle Max":                   idl_max,
            "Idle Min":                   idl_min,
        }


class FlowManager:
    """Manages active flows, exports them when complete or timed-out."""

    def __init__(self, on_flow_ready: Callable, feature_names: List[str]):
        self._flows: Dict[tuple, Flow] = {}
        self._lock = threading.Lock()
        self.on_flow_ready = on_flow_ready
        self.feature_names = feature_names
        self.packets_seen: int = 0

    def process_packet(self, pkt) -> None:
        if not pkt.haslayer(IP):
            return

        ip = pkt[IP]
        ts = float(pkt.time)
        proto = ip.proto

        if pkt.haslayer(TCP):
            layer = pkt[TCP]
            src_port, dst_port = layer.sport, layer.dport
            flags = int(layer.flags)
            win = int(layer.window)
            hdr_len = ip.ihl * 4 + layer.dataofs * 4
        elif pkt.haslayer(UDP):
            layer = pkt[UDP]
            src_port, dst_port = layer.sport, layer.dport
            flags, win = 0, 0
            hdr_len = ip.ihl * 4 + 8
        else:
            return

        src_ip, dst_ip = ip.src, ip.dst
        pkt_len = len(pkt)
        payload_len = max(pkt_len - hdr_len, 0)

        # Canonical key: always (smaller_side → larger_side) as forward
        if (src_ip, src_port) <= (dst_ip, dst_port):
            key = (src_ip, dst_ip, src_port, dst_port, proto)
            is_fwd = True
        else:
            key = (dst_ip, src_ip, dst_port, src_port, proto)
            is_fwd = False

        with self._lock:
            self.packets_seen += 1
            flow = self._flows.get(key)
            if flow is None:
                flow = Flow(key[0], key[1], key[2], key[3], proto)
                self._flows[key] = flow
            flow.add_packet(is_fwd, pkt_len, hdr_len, payload_len, flags, win, ts)

            # TCP FIN or RST → flow ended, export immediately
            if proto == 6 and (flags & 0x01 or flags & 0x04):
                self._export(key, flow)

    def _export(self, key: tuple, flow: Flow) -> None:
        """Export a flow for ML analysis. Must be called with self._lock held."""
        if flow.total_packets() < 2:
            self._flows.pop(key, None)
            return
        features = flow.extract_features()
        self._flows.pop(key, None)
        threading.Thread(
            target=self.on_flow_ready,
            args=(features, flow),
            daemon=True,
        ).start()

    def expire_and_snapshot(self) -> None:
        """Expire timed-out flows; snapshot long-lived active ones."""
        now = time.time()
        to_expire = []
        to_snapshot = []

        with self._lock:
            for key, flow in list(self._flows.items()):
                idle = now - flow.last_ts
                age = now - flow.start_ts
                if idle > FLOW_IDLE_TIMEOUT or age > FLOW_ACTIVE_TIMEOUT:
                    to_expire.append((key, flow))
                elif (flow.total_packets() - flow._last_snapshot_pkts >= SNAPSHOT_MIN_PACKETS):
                    to_snapshot.append((key, flow))
                    flow._last_snapshot_pkts = flow.total_packets()

            for key, flow in to_expire:
                self._export(key, flow)

        # Snapshot active flows without removing them from the table
        for key, flow in to_snapshot:
            features = flow.extract_features()
            threading.Thread(
                target=self.on_flow_ready,
                args=(features, flow),
                daemon=True,
            ).start()

    def active_count(self) -> int:
        with self._lock:
            return len(self._flows)


# ── Module-level state ────────────────────────────────────────────────────────

_detector = None
_on_threat_cb: Optional[Callable] = None
_manager: Optional[FlowManager] = None
_running = False

captured_flows: deque = deque(maxlen=300)
_capture_lock = threading.Lock()

capture_status: Dict[str, Any] = {
    "active": False,
    "scapy_ok": SCAPY_OK,
    "packets_seen": 0,
    "flows_analysed": 0,
    "error": None,
}


def set_detector(det) -> None:
    global _detector
    _detector = det


def _on_flow_ready(features: Dict[str, float], flow: "Flow") -> None:
    global capture_status

    det = _detector
    if det is None:
        return

    try:
        result = det.predict_from_network_flow(features)
    except Exception as e:
        result = {
            "prediction": "ERROR",
            "threat_level": "NORMAL",
            "threat_probability": 0.0,
            "confidence": 0.0,
            "is_threat": False,
        }

    with _capture_lock:
        capture_status["flows_analysed"] += 1

    if result.get("is_threat") and callable(_on_threat_cb):
        remote_ip = flow.dst_ip if flow.src_port > flow.dst_port else flow.src_ip
        _on_threat_cb(
            remote_ip,
            f"ML {result['threat_level']} on port {flow.dst_port}",
            result.get("confidence", 0.0),
            result.get("threat_probability", 0.0),
        )

    proto_name = "TCP" if flow.protocol == 6 else ("UDP" if flow.protocol == 17 else str(flow.protocol))
    record = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "src_ip": flow.src_ip,
        "dst_ip": flow.dst_ip,
        "src_port": int(flow.src_port),
        "dst_port": int(flow.dst_port),
        "protocol": proto_name,
        "fwd_pkts": len(flow.fwd_sizes),
        "bwd_pkts": len(flow.bwd_sizes),
        "total_bytes": int(sum(flow.fwd_sizes) + sum(flow.bwd_sizes)),
        "duration_ms": round((flow.last_ts - flow.start_ts) * 1000, 1),
        "ml": result,
    }

    with _capture_lock:
        captured_flows.appendleft(record)

    # Persist flow to SQLite
    try:
        import database
        database.log_flow({
            "ts":           datetime.now().isoformat(),
            "src_ip":       flow.src_ip,
            "dst_ip":       flow.dst_ip,
            "src_port":     int(flow.src_port),
            "dst_port":     int(flow.dst_port),
            "protocol":     proto_name,
            "duration_ms":  round((flow.last_ts - flow.start_ts) * 1000, 1),
            "total_bytes":  int(sum(flow.fwd_sizes) + sum(flow.bwd_sizes)),
            "total_packets": flow.total_packets(),
            "ml":           result,
        })
    except Exception:
        pass

    # Feed online learning model
    try:
        import online_learning
        online_learning.add_sample(features, result.get("is_threat", False))
    except Exception:
        pass


def _expire_loop() -> None:
    while _running:
        if _manager:
            _manager.expire_and_snapshot()
            with _capture_lock:
                capture_status["packets_seen"] = _manager.packets_seen
                capture_status["active_flows"] = _manager.active_count()
        time.sleep(SNAPSHOT_INTERVAL)


def _pick_interface() -> Optional[str]:
    """Return the best sniffing interface on Windows, or None to use Scapy default."""
    try:
        default = str(scapy_conf.iface)
        if default and "loopback" not in default.lower() and "lo" != default.lower():
            return default
    except Exception:
        pass
    try:
        ifaces = [i for i in get_if_list()
                  if "loopback" not in i.lower() and i.lower() not in ("lo", "any")]
        if ifaces:
            return ifaces[0]
    except Exception:
        pass
    return None


def _get_local_ip() -> str:
    """Get the primary outbound IP address of this machine."""
    import socket as _sock
    try:
        s = _sock.socket(_sock.AF_INET, _sock.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "0.0.0.0"


def _raw_socket_loop() -> None:
    """
    Fallback packet capture using Windows raw sockets — no Npcap needed.
    Requires Administrator. Parses packets with Scapy's IP() constructor.
    """
    import socket as _sock
    local_ip = _get_local_ip()
    print(f"[capture] Trying raw socket fallback on {local_ip} ...")
    try:
        s = _sock.socket(_sock.AF_INET, _sock.SOCK_RAW, _sock.IPPROTO_IP)
        s.bind((local_ip, 0))
        s.setsockopt(_sock.IPPROTO_IP, _sock.IP_HDRINCL, 1)
        s.ioctl(_sock.SIO_RCVALL, _sock.RCVALL_ON)
    except PermissionError:
        msg = "Permission denied — restart the app as Administrator to capture packets"
        capture_status["error"] = msg
        capture_status["active"] = False
        print(f"[capture] {msg}")
        return
    except Exception as e:
        capture_status["error"] = str(e)
        capture_status["active"] = False
        print(f"[capture] Raw socket failed: {e}")
        return

    capture_status["error"] = None
    capture_status["active"] = True
    print(f"[capture] Raw socket capture active on {local_ip}")

    try:
        while _running:
            try:
                data, _ = s.recvfrom(65535)
                if SCAPY_OK and _manager:
                    _manager.process_packet(IP(data))
            except Exception as _e:
                print(f"[capture] raw socket recv error: {_e}")
    finally:
        try:
            s.ioctl(_sock.SIO_RCVALL, _sock.RCVALL_OFF)
            s.close()
        except Exception:
            pass


def _sniff_loop(iface: Optional[str]) -> None:
    """Try Scapy with a 6-second probe. If 0 packets, fall back to raw socket."""
    global capture_status
    chosen = iface or _pick_interface()
    print(f"[capture] Probing Scapy on: {chosen or '(default)'}")

    # Phase 1 — 6-second probe to test if Npcap is delivering packets
    try:
        capture_status["error"] = None
        probe_kwargs: Dict[str, Any] = {
            "prn": _manager.process_packet,
            "store": False,
            "filter": "ip",
            "timeout": 6,
        }
        if chosen:
            probe_kwargs["iface"] = chosen
        scapy_sniff(**probe_kwargs)
    except Exception as e:
        print(f"[capture] Scapy probe error: {e}")
        if _running:
            print("[capture] Falling back to raw socket")
            _raw_socket_loop()
        return

    if not _running:
        return

    if _manager.packets_seen == 0:
        print("[capture] Scapy got 0 packets — falling back to raw socket")
        _raw_socket_loop()
        return

    # Phase 2 — Scapy is working, continue without timeout
    print(f"[capture] Scapy confirmed ({_manager.packets_seen} pkts) — running full capture")
    try:
        full_kwargs: Dict[str, Any] = {
            "prn": _manager.process_packet,
            "store": False,
            "filter": "ip",
        }
        if chosen:
            full_kwargs["iface"] = chosen
        scapy_sniff(**full_kwargs)
    except Exception as e:
        print(f"[capture] Scapy full capture stopped: {e}")
    if _running:
        capture_status["active"] = False


def _zero_packet_watchdog() -> None:
    """Safety net: if still 0 packets after 15 s, force raw socket."""
    time.sleep(15)
    if _running and capture_status.get("packets_seen", 0) == 0 and capture_status.get("active"):
        print("[capture] Watchdog: 0 packets after 15 s — forcing raw socket")
        _raw_socket_loop()


def start_capture(detector=None, iface: Optional[str] = None,
                  on_threat: Optional[Callable] = None) -> bool:
    global _detector, _on_threat_cb, _manager, _running, capture_status

    if not SCAPY_OK:
        capture_status["error"] = "scapy not installed — run: pip install scapy"
        print("[capture] scapy not installed. Run: pip install scapy")
        return False

    _detector = detector
    _on_threat_cb = on_threat
    feature_names = detector.features if detector else []
    _manager = FlowManager(_on_flow_ready, feature_names)
    _running = True
    capture_status.update({"active": True, "error": None, "packets_seen": 0, "flows_analysed": 0})

    threading.Thread(target=_expire_loop, daemon=True, name="flow-expire").start()
    threading.Thread(target=_sniff_loop, args=(iface,), daemon=True, name="pkt-sniff").start()
    threading.Thread(target=_zero_packet_watchdog, daemon=True, name="pkt-watchdog").start()
    print("[capture] Packet capture starting (Scapy → raw socket fallback if needed)")
    return True


def get_captured_flows(limit: int = 100) -> List[Dict[str, Any]]:
    with _capture_lock:
        return list(captured_flows)[:limit]


def get_capture_status() -> Dict[str, Any]:
    with _capture_lock:
        return dict(capture_status)
