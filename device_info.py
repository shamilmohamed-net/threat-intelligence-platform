# device_info.py — Collects local device and network information

import os
import platform
import socket
import subprocess
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import psutil

_public_ip_cache: Optional[str] = None
_public_ip_lock = threading.Lock()
_public_ip_fetched_at: float = 0.0
PUBLIC_IP_TTL = 300.0  # re-fetch every 5 minutes


def _fetch_public_ip() -> Optional[str]:
    """Fetch public IP from ipify (single HTTPS call)."""
    try:
        import urllib.request
        with urllib.request.urlopen("https://api.ipify.org", timeout=5) as r:
            return r.read().decode().strip()
    except Exception:
        try:
            import urllib.request
            with urllib.request.urlopen("https://ifconfig.me/ip", timeout=5) as r:
                return r.read().decode().strip()
        except Exception:
            return None


def get_public_ip() -> Optional[str]:
    global _public_ip_cache, _public_ip_fetched_at
    with _public_ip_lock:
        if _public_ip_cache and time.time() - _public_ip_fetched_at < PUBLIC_IP_TTL:
            return _public_ip_cache
    ip = _fetch_public_ip()
    with _public_ip_lock:
        _public_ip_cache = ip
        _public_ip_fetched_at = time.time()
    return ip


def _local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.5)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "Unknown"


def _get_gateway_windows() -> str:
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-Command", "(Get-NetRoute -DestinationPrefix '0.0.0.0/0' | Sort-Object RouteMetric | Select-Object -First 1).NextHop"],
            text=True, encoding="utf-8", errors="replace", timeout=10
        ).strip()
        return out or "Unknown"
    except Exception:
        return "Unknown"


def _get_dns_servers_windows() -> List[str]:
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-Command", "(Get-DnsClientServerAddress -AddressFamily IPv4 | Where-Object {$_.ServerAddresses} | Select-Object -ExpandProperty ServerAddresses) -join ','"],
            text=True, encoding="utf-8", errors="replace", timeout=10
        ).strip()
        if not out:
            return []
        seen = []
        for s in out.split(","):
            s = s.strip()
            if s and s not in seen:
                seen.append(s)
        return seen[:6]
    except Exception:
        return []


def _net_interfaces() -> List[Dict[str, Any]]:
    results = []
    try:
        stats = psutil.net_if_stats()
        addrs = psutil.net_if_addrs()
        io    = psutil.net_io_counters(pernic=True)

        for name, stat in stats.items():
            addr_list = addrs.get(name, [])
            ipv4 = next((a.address for a in addr_list if a.family == socket.AF_INET), "—")
            ipv6 = next((a.address for a in addr_list if a.family == socket.AF_INET6), None)
            mac  = next((a.address for a in addr_list if a.family == psutil.AF_LINK), "—")

            nic_io = io.get(name)
            sent_mb    = round(nic_io.bytes_sent    / 1_048_576, 2) if nic_io else 0
            recv_mb    = round(nic_io.bytes_recv    / 1_048_576, 2) if nic_io else 0
            pkt_sent   = nic_io.packets_sent if nic_io else 0
            pkt_recv   = nic_io.packets_recv if nic_io else 0
            err_in     = nic_io.errin  if nic_io else 0
            err_out    = nic_io.errout if nic_io else 0

            results.append({
                "name":     name,
                "status":   "UP" if stat.isup else "DOWN",
                "speed_mb": stat.speed or 0,
                "mtu":      stat.mtu,
                "ipv4":     ipv4,
                "ipv6":     ipv6,
                "mac":      mac,
                "sent_mb":  sent_mb,
                "recv_mb":  recv_mb,
                "pkt_sent": pkt_sent,
                "pkt_recv": pkt_recv,
                "err_in":   err_in,
                "err_out":  err_out,
            })
    except Exception as e:
        print(f"[device_info] _net_interfaces error: {e}")
    # Sort: UP interfaces first, then by name
    results.sort(key=lambda x: (0 if x["status"] == "UP" else 1, x["name"]))
    return results


def _listening_ports() -> List[Dict[str, Any]]:
    results = []
    try:
        conns = psutil.net_connections(kind="inet")
        seen  = set()
        for c in conns:
            if c.status != psutil.CONN_LISTEN:
                continue
            port  = c.laddr.port if c.laddr else None
            proto = "TCP" if c.type == socket.SOCK_STREAM else "UDP"
            key   = (proto, port)
            if key in seen or port is None:
                continue
            seen.add(key)
            try:
                proc = psutil.Process(c.pid).name() if c.pid else "—"
            except Exception:
                proc = "—"
            results.append({"proto": proto, "port": port, "process": proc})
    except Exception as e:
        print(f"[device_info] _listening_ports error: {e}")
    results.sort(key=lambda x: x["port"])
    return results[:40]


# Speed measurement — track delta between calls
_last_io_time: float = 0.0
_last_io_bytes_sent: int = 0
_last_io_bytes_recv: int = 0
_net_speed_lock = threading.Lock()


def _net_speed_kbps() -> Dict[str, float]:
    global _last_io_time, _last_io_bytes_sent, _last_io_bytes_recv
    with _net_speed_lock:
        try:
            io  = psutil.net_io_counters()
            now = time.time()
            dt  = now - _last_io_time if _last_io_time else 1.0
            if dt <= 0:
                dt = 1.0
            up_kbps   = round((io.bytes_sent - _last_io_bytes_sent) / dt / 1024, 1) if _last_io_bytes_sent else 0.0
            down_kbps = round((io.bytes_recv - _last_io_bytes_recv) / dt / 1024, 1) if _last_io_bytes_recv else 0.0
            _last_io_time       = now
            _last_io_bytes_sent = io.bytes_sent
            _last_io_bytes_recv = io.bytes_recv
            return {"upload_kbps": max(0.0, up_kbps), "download_kbps": max(0.0, down_kbps)}
        except Exception:
            return {"upload_kbps": 0.0, "download_kbps": 0.0}


def get_device_info(include_public_ip: bool = True) -> Dict[str, Any]:
    speed = _net_speed_kbps()

    # Total bytes across all NICs
    try:
        total_io = psutil.net_io_counters()
        total_sent_gb = round(total_io.bytes_sent / 1_073_741_824, 3)
        total_recv_gb = round(total_io.bytes_recv / 1_073_741_824, 3)
    except Exception:
        total_sent_gb = total_recv_gb = 0

    return {
        "timestamp":       datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hostname":        socket.gethostname(),
        "local_ip":        _local_ip(),
        "public_ip":       get_public_ip() if include_public_ip else "—",
        "os":              f"{platform.system()} {platform.release()}",
        "os_version":      platform.version(),
        "machine":         platform.machine(),
        "processor":       platform.processor() or platform.machine(),
        "python_version":  platform.python_version(),
        "gateway":         _get_gateway_windows(),
        "dns_servers":     _get_dns_servers_windows(),
        "interfaces":      _net_interfaces(),
        "listening_ports": _listening_ports(),
        "upload_kbps":     speed["upload_kbps"],
        "download_kbps":   speed["download_kbps"],
        "total_sent_gb":   total_sent_gb,
        "total_recv_gb":   total_recv_gb,
    }


# Warm up the speed baseline on import
_net_speed_kbps()
