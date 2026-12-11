"""Pengaman sebelum memakai GPU: memori terpadu yang tersisa, beban GPU, dan proses bihaba lain.

Semua angka di sini PERKIRAAN dari alat bawaan macOS tanpa sudo:
  - memori tersedia ≈ halaman free + inactive + speculative + purgeable (vm_stat)
  - beban GPU = "Device Utilization %" dari ioreg (IOAccelerator), sesaat
Fungsi parse murni supaya bisa diuji offline dengan contoh keluaran.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field

GB = 1024 ** 3
AVAILABLE_KEYS = ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
ENGINE_RX = re.compile(r"(?:^|/)bihaba-(?:qwen35|transformer|supertonic)(?:\s|$)|bihaba_serve\.cli\s+serve|bihaba-serve\s+serve")


def parse_vm_stat(text: str) -> int:
    m = re.search(r"page size of (\d+) bytes", text)
    if not m:
        raise ValueError("format vm_stat tidak dikenal")
    page = int(m.group(1))
    pages = 0
    for key in AVAILABLE_KEYS:
        km = re.search(rf"^{re.escape(key)}:\s+(\d+)\.?\s*$", text, re.M)
        if km:
            pages += int(km.group(1))
    return pages * page


def parse_gpu_util(text: str) -> int | None:
    vals = [int(v) for v in re.findall(r'"Device Utilization %"\s*=\s*(\d+)', text)]
    return max(vals) if vals else None


def parse_engine_procs(ps_text: str, self_pid: int) -> list[tuple[int, str]]:
    out = []
    for line in ps_text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid, cmd = int(parts[0]), parts[1]
        if pid != self_pid and ENGINE_RX.search(cmd):
            out.append((pid, cmd[:160]))
    return out


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


@dataclass
class Status:
    total_gb: float | None
    available_gb: float | None
    gpu_util: int | None
    engines: list = field(default_factory=list)


def read_status() -> Status:
    total = _run(["sysctl", "-n", "hw.memsize"]).strip()
    vm = _run(["vm_stat"])
    try:
        avail = parse_vm_stat(vm) / GB if vm else None
    except ValueError:
        avail = None
    return Status(
        total_gb=int(total) / GB if total.isdigit() else None,
        available_gb=avail,
        gpu_util=parse_gpu_util(_run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])),
        engines=parse_engine_procs(_run(["ps", "-axo", "pid=,command="]), os.getpid()),
    )


def check(st: Status, *, need_gb: float, max_gpu_util: int = 15) -> list[str]:
    """Daftar alasan menolak (kosong = aman). Status yang tidak terbaca dilaporkan, bukan diabaikan."""
    why = []
    if st.available_gb is None:
        why.append("memori tersedia tidak terbaca (vm_stat)")
    elif st.available_gb < need_gb:
        why.append(f"memori tersedia ±{st.available_gb:.1f} GB < kebutuhan {need_gb:.1f} GB")
    if st.gpu_util is not None and st.gpu_util > max_gpu_util:
        why.append(f"GPU sedang dipakai {st.gpu_util}% (> {max_gpu_util}%)")
    for pid, cmd in st.engines:
        why.append(f"proses bihaba lain aktif: pid {pid} {cmd}")
    return why
