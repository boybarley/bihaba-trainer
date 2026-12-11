"""Baca/tulis safetensors dengan stdlib saja (tanpa numpy/mlx): cukup untuk menyalin tensor adapter byte-per-byte.

Format: 8 byte panjang header (u64 LE) + header JSON (dipad spasi ke kelipatan 8) + data tensor berurutan.
"""
from __future__ import annotations

import json
import os
import struct
import tempfile
from pathlib import Path

DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "I32": 4, "I64": 8, "U8": 1, "U32": 4}


def read(path: str | Path) -> tuple[dict, dict[str, tuple[str, list[int], bytes]]]:
    """→ (metadata, {nama: (dtype, shape, bytes)})."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 64 << 20:
            raise ValueError(f"{path}: header safetensors tidak wajar ({n} byte)")
        h = json.loads(f.read(n))
        data = f.read()
    meta = h.pop("__metadata__", None) or {}
    out = {}
    for k, v in h.items():
        s, e = v["data_offsets"]
        nbytes = DTYPE_BYTES[v["dtype"]]
        for d in v["shape"]:
            nbytes *= d
        if e - s != nbytes or e > len(data):
            raise ValueError(f"{path}: tensor {k} ukuran data tidak cocok dengan bentuknya")
        out[k] = (v["dtype"], list(v["shape"]), data[s:e])
    return meta, out


def write(path: str | Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str]) -> None:
    """Tulis atomik (file sementara + fsync + os.replace). Nama tensor diurutkan agar keluaran deterministik."""
    header: dict = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    off = 0
    order = sorted(tensors)
    for k in order:
        dt, shape, b = tensors[k]
        header[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
    hb = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
    hb += b" " * (-len(hb) % 8)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for k in order:
                f.write(tensors[k][2])
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
