"""Menjaga model asli tetap utuh.

- Sidik jari: ukuran + sha256 setiap file di folder model. Dicatat sebelum run, diverifikasi sesudahnya.
- Keluaran (adapter, log, data turunan) tidak boleh berada di dalam folder model, termasuk lewat symlink.
Trainer tidak pernah me-merge adapter ke bobot asli.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


class ModelGuardError(RuntimeError):
    pass


def _sha256(p: Path, chunk: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def fingerprint(model_dir: str | Path) -> dict:
    root = Path(model_dir).expanduser().resolve()
    if not (root / "config.json").is_file():
        raise ModelGuardError(f"{root} bukan folder model (tidak ada config.json)")
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            files[p.relative_to(root).as_posix()] = {"size": p.stat().st_size, "sha256": _sha256(p)}
    return {"path": str(root), "files": files}


def diff(before: dict, after: dict) -> list[str]:
    b, a = before["files"], after["files"]
    out = [f"hilang: {k}" for k in sorted(b.keys() - a.keys())]
    out += [f"baru: {k}" for k in sorted(a.keys() - b.keys())]
    out += [f"berubah: {k}" for k in sorted(b.keys() & a.keys()) if b[k] != a[k]]
    return out


def verify(model_dir: str | Path, before: dict) -> None:
    d = diff(before, fingerprint(model_dir))
    if d:
        raise ModelGuardError("MODEL ASLI BERUBAH: " + "; ".join(d[:10]))


def assert_outside(model_dir: str | Path, out_path: str | Path) -> None:
    m = Path(model_dir).expanduser().resolve()
    o = Path(out_path).expanduser().resolve()
    if o == m or m in o.parents:
        raise ModelGuardError(f"keluaran {o} berada di dalam folder model {m}: ditolak")
