"""Manifest run: semua yang dibutuhkan untuk mengulang eksperimen persis sama."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
import time
from pathlib import Path

TRACKED_PACKAGES = ("mlx", "mlx-lm", "tokenizers")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def config_hash(cfg: dict) -> str:
    canon = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest()


def package_versions(names=TRACKED_PACKAGES) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out


def build_manifest(*, seed: int, config: dict, data_hash: str, n_samples: int, n_tokens: int,
                   serve_git: dict | None, trainer_git: dict | None, extra: dict | None = None) -> dict:
    m = {
        "format": "bihaba-trainer/manifest/v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": seed,
        "config": config,
        "config_sha256": config_hash(config),
        "data": {"token_sha256": data_hash, "samples": n_samples, "tokens": n_tokens},
        "code": {"bihaba_serve": serve_git, "bihaba_trainer": trainer_git},
        "env": {"python": platform.python_version(), "machine": platform.machine(), "packages": package_versions()},
    }
    if extra:
        m.update(extra)
    return m


def write_json_atomic(path: str | Path, obj: dict) -> None:
    """Tulis via file sementara + os.replace: run yang dihentikan di tengah tidak meninggalkan JSON setengah jadi."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
