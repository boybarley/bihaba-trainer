"""Satu-satunya titik impor bihaba_serve.

Trainer tidak menyalin kode serve: template chat, tokenizer, deteksi model, dan pencarian binary engine
diambil dari salinan bihaba_serve yang SAMA dengan yang menyajikan model. Dengan begitu tokenisasi data latih
identik dengan tokenisasi saat melayani ("yang dilatih = yang dilayani").

Lokasi: env BIHABA_SERVE_DIR (folder yang berisi paket bihaba_serve), default ~/bihaba-next/python.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

DEFAULT_SERVE_DIR = Path.home() / "bihaba-next" / "python"


class ServeLinkError(RuntimeError):
    pass


def serve_python_dir() -> Path:
    raw = os.environ.get("BIHABA_SERVE_DIR")
    d = Path(raw).expanduser() if raw else DEFAULT_SERVE_DIR
    if not (d / "bihaba_serve" / "templates.py").is_file():
        raise ServeLinkError(
            f"bihaba_serve tidak ditemukan di {d}. Set BIHABA_SERVE_DIR ke folder `python` milik bihaba-next/bihaba-serve."
        )
    return d.resolve()


def import_serve() -> ModuleType:
    """Impor bihaba_serve dari serve_python_dir(). Menolak kalau sudah terimpor dari lokasi lain."""
    d = serve_python_dir()
    mod = sys.modules.get("bihaba_serve")
    if mod is None:
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        import bihaba_serve as mod  # noqa: PLC0415
    loc = Path(mod.__file__).resolve().parent.parent
    if loc != d:
        raise ServeLinkError(f"bihaba_serve sudah terimpor dari {loc}, bukan {d}: tokenisasi bisa berbeda dari server.")
    return mod


def format_messages():
    import_serve()
    from bihaba_serve.templates import format_messages as fm  # noqa: PLC0415
    return fm


def load_tokenizer(model_dir: str | Path):
    import_serve()
    from bihaba_serve.detector import detect_model  # noqa: PLC0415
    from bihaba_serve.tokenizer import ResilientTokenizer  # noqa: PLC0415
    info = detect_model(model_dir)
    return ResilientTokenizer(model_dir, template=info.template)


def engine_command(model_dir: str | Path, *, top_k_moe: int = 0, max_spec: int = 7, max_seq: int = 16384,
                   prefill_chunk: int | None = None, rep_penalty: float = 1.0,
                   cards: list[tuple[str, str, float | None]] | None = None) -> tuple[list[str], dict]:
    """Perintah + env untuk menjalankan daemon engine, dengan argumen yang sama seperti EngineDaemon di server.

    cards: [(nama, file .safetensors, skala|None)] → `--card nama=path[,skala]`. Engine memotong skala di koma
    TERAKHIR dan nama di '=' PERTAMA, jadi koma di path atau '=' di nama ditolak di sini."""
    import_serve()
    from bihaba_serve.daemon import default_prefill_chunk, engine_env, find_engine_binary  # noqa: PLC0415
    from bihaba_serve.detector import detect_model  # noqa: PLC0415
    info = detect_model(model_dir)
    bin_path = find_engine_binary(info.engine, serve_python_dir().parent)
    cmd = [
        str(bin_path), str(info.path), "--daemon",
        "--rep-penalty", str(rep_penalty),
        "--spec", str(max_spec),
        "--max-seq", str(max_seq),
        "--prefill-chunk", str(prefill_chunk if prefill_chunk is not None else default_prefill_chunk(info)),
    ]
    if top_k_moe > 0:
        cmd += ["--top-k", str(top_k_moe)]
    for name, path, scale in cards or []:
        if not name or "=" in name or "," in str(path):
            raise ServeLinkError(f"kartu {name!r} / path {path!r}: '=' di nama atau ',' di path tidak bisa dipakai engine")
        cmd += ["--card", f"{name}={path}" + (f",{float(scale)!r}" if scale is not None else "")]
    return cmd, engine_env(bin_path)


def git_state(repo: str | Path) -> dict | None:
    """Commit HEAD + apakah ada perubahan belum di-commit. None kalau bukan repo git."""
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10, check=True).stdout.strip() != ""
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": head, "dirty": dirty}


def serve_git_state() -> dict | None:
    return git_state(serve_python_dir().parent)
