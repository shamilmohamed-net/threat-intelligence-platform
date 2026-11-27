# linux_compat.py — Cross-platform network monitoring and IP blocking
# Windows: PowerShell + Windows Firewall
# Linux:   psutil + iptables

import ipaddress
import json
import platform
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple

IS_WINDOWS = platform.system() == "Windows"


# ── TCP / UDP / Process / DNS ─────────────────────────────────────────────────

def get_tcp_connections() -> List[Dict[str, Any]]:
    return _tcp_windows() if IS_WINDOWS else _tcp_linux()


def get_udp_endpoints() -> List[Dict[str, Any]]:
    return _udp_windows() if IS_WINDOWS else _udp_linux()


def get_process_map() -> Dict[int, str]:
    return _proc_map_windows() if IS_WINDOWS else _proc_map_linux()


def get_dns_cache() -> List[Dict[str, Any]]:
    return _dns_cache_windows() if IS_WINDOWS else []


def block_ip(ip: str, rule_prefix: str, direction: str = "both") -> bool:
    """Block ip in both directions by default (fixes Feature 4)."""
    return (_block_ip_windows(ip, rule_prefix, direction)
            if IS_WINDOWS else _block_ip_linux(ip, direction))


# ── Windows helpers ───────────────────────────────────────────────────────────

def _ps_json(ps_body: str, timeout: float = 30.0) -> Any:
    ps = "$ErrorActionPreference='SilentlyContinue';" + ps_body.strip()
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout,
        )
        out = (r.stdout or "").strip()
        if not out:
            return []
        data = json.loads(out)
        return [data] if isinstance(data, dict) else (data if isinstance(data, list) else [])
    except Exception:
        return []


def _tcp_windows() -> List[Dict[str, Any]]:
    ps = r"""
    $rows = Get-NetTCPConnection -State Established -ErrorAction SilentlyContinue |
      Select-Object LocalAddress,LocalPort,RemoteAddress,RemotePort,OwningProcess |
      Sort-Object RemoteAddress,RemotePort
    if ($null -eq $rows) { '[]'; exit }
    if ($rows -isnot [System.Array]) { $rows = @($rows) }
    $rows | ConvertTo-Json -Compress -Depth 6
    """
    out = []
    for row in _ps_json(ps):
        if not isinstance(row, dict):
            continue
        la, lp = row.get("LocalAddress"), row.get("LocalPort")
        ra, rp = row.get("RemoteAddress"), row.get("RemotePort")
        pid = row.get("OwningProcess")
        try:
            pid_out: Any = int(pid) if pid is not None else ""
        except (TypeError, ValueError):
            pid_out = ""
        out.append({
            "local":  f"{la}:{lp}" if la and lp is not None else "",
            "remote": f"{ra}:{rp}" if ra and rp is not None else "",
            "pid":    pid_out,
        })
    return out[:400]


def _udp_windows() -> List[Dict[str, Any]]:
    ps = r"""
    $rows = Get-NetUDPEndpoint -ErrorAction SilentlyContinue |
      Select-Object LocalAddress,LocalPort,OwningProcess |
      Sort-Object LocalAddress,LocalPort
    if ($null -eq $rows) { '[]'; exit }
    if ($rows -isnot [System.Array]) { $rows = @($rows) }
    $rows | ConvertTo-Json -Compress -Depth 6
    """
    out = []
    for row in _ps_json(ps):
        if not isinstance(row, dict):
            continue
        la, lp = row.get("LocalAddress"), row.get("LocalPort")
        pid = row.get("OwningProcess")
        try:
            pid_out: Any = int(pid) if pid is not None else ""
        except (TypeError, ValueError):
            pid_out = ""
        out.append({
            "local": f"{la}:{lp}" if la and lp is not None else "",
            "pid":   pid_out,
        })
    return out[:400]


def _proc_map_windows() -> Dict[int, str]:
    ps = r"""
    $rows = Get-Process -ErrorAction SilentlyContinue | Select-Object Id, ProcessName
    if ($null -eq $rows) { '[]'; exit }
    if ($rows -isnot [System.Array]) { $rows = @($rows) }
    $rows | ConvertTo-Json -Compress -Depth 4
    """
    out: Dict[int, str] = {}
    for row in _ps_json(ps, timeout=45.0):
        if not isinstance(row, dict):
            continue
        pid, name = row.get("Id"), row.get("ProcessName")
        if name is None:
            continue
        try:
            out[int(pid)] = str(name)
        except (TypeError, ValueError):
            pass
    return out


def _dns_cache_windows() -> List[Dict[str, Any]]:
    ps = r"""
    $rows = Get-DnsClientCache -ErrorAction SilentlyContinue |
      Select-Object Name, Data, Entry, Type |
      Where-Object { $_.Name -and $_.Data }
    if ($null -eq $rows) { '[]'; exit }
    if ($rows -isnot [System.Array]) { $rows = @($rows) }
    $rows | ConvertTo-Json -Compress -Depth 4
    """
    return _ps_json(ps, timeout=25.0)


def _block_ip_windows(ip: str, rule_prefix: str, direction: str = "both") -> bool:
    try:
        validated = str(ipaddress.ip_address(ip))
    except ValueError:
        return False
    safe_prefix = re.sub(r"[^A-Za-z0-9\-]", "", rule_prefix)[:50]
    dirs = []
    if direction in ("both", "outbound"):
        dirs.append("Outbound")
    if direction in ("both", "inbound"):
        dirs.append("Inbound")
    ps_parts = []
    for d in dirs:
        name = f"{safe_prefix}-Block-{d[:3]}-{validated}"
        ps_parts.append(
            f"$name = '{name}'\n"
            "$ex = Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue\n"
            "if ($null -eq $ex) {\n"
            f"  New-NetFirewallRule -DisplayName $name -Direction {d} -Action Block "
            f"-RemoteAddress '{validated}' -Protocol Any -Profile Any "
            "-ErrorAction SilentlyContinue | Out-Null\n"
            "}\n"
        )
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-Command", "\n".join(ps_parts)],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=20.0,
        )
        return r.returncode == 0
    except Exception:
        return False


# ── Linux helpers ─────────────────────────────────────────────────────────────

def _tcp_linux() -> List[Dict[str, Any]]:
    try:
        import psutil
        out = []
        for c in psutil.net_connections(kind="tcp"):
            if c.status != "ESTABLISHED" or not c.raddr:
                continue
            out.append({
                "local":  f"{c.laddr.ip}:{c.laddr.port}" if c.laddr else "",
                "remote": f"{c.raddr.ip}:{c.raddr.port}",
                "pid":    c.pid or "",
            })
        return out[:400]
    except Exception:
        return []


def _udp_linux() -> List[Dict[str, Any]]:
    try:
        import psutil
        return [
            {"local": f"{c.laddr.ip}:{c.laddr.port}" if c.laddr else "",
             "pid": c.pid or ""}
            for c in psutil.net_connections(kind="udp")
        ][:400]
    except Exception:
        return []


def _proc_map_linux() -> Dict[int, str]:
    try:
        import psutil
        return {p.pid: p.name() for p in psutil.process_iter(["pid", "name"])}
    except Exception:
        return {}


def _block_ip_linux(ip: str, direction: str = "both") -> bool:
    try:
        validated = str(ipaddress.ip_address(ip))
    except ValueError:
        return False
    cmds = []
    if direction in ("both", "inbound"):
        cmds.append(["iptables", "-A", "INPUT", "-s", validated, "-j", "DROP"])
    if direction in ("both", "outbound"):
        cmds.append(["iptables", "-A", "OUTPUT", "-d", validated, "-j", "DROP"])
    ok = True
    for cmd in cmds:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10.0)
            if r.returncode != 0:
                ok = False
        except Exception:
            ok = False
    return ok
