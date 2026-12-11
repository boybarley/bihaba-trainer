"""bihaba-train: perintah trainer.

  bihaba-train cek  --model ~/models/Bihaba-bagus-pakai [--mlx]   # lingkungan, template, pengaman; tanpa GPU
  bihaba-train data --model ~/models/Bihaba-bagus-pakai --data x.jsonl [--max-len N]
"""
from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

from . import __version__, guard, serve_link
from .data import DataError, load_dataset, render_conversation
from .manifest import package_versions

PROBE = [
    {"role": "system", "content": "Kamu Bihaba."},
    {"role": "user", "content": "Halo, apa kabar?"},
    {"role": "assistant", "content": "Baik. Ada yang bisa saya bantu?"},
    {"role": "user", "content": "Jelaskan LoRA singkat."},
    {"role": "assistant", "content": "LoRA melatih matriks kecil berperingkat rendah di atas bobot beku."},
]


def template_consistency(tok, fmt) -> list[str]:
    """Bandingkan prompt sampel latih dengan jalur tokenisasi SERVER (format_chat_with_prefix). Kosong = identik."""
    errs = []
    for s, k in zip(render_conversation(PROBE, tok, fmt, source="probe"), (2, 4)):
        server_ids, _ = tok.format_chat_with_prefix(PROBE[:k])
        if list(s.ids[: s.prompt_len]) != list(server_ids):
            errs.append(f"{s.source}: prompt latih ({s.prompt_len} tok) ≠ prompt server ({len(server_ids)} tok)")
    return errs


def _mlx_lazy_load(model: Path) -> str:
    import mlx.core as mx  # noqa: PLC0415
    from mlx.utils import tree_flatten  # noqa: PLC0415
    from mlx_lm.utils import load_model  # noqa: PLC0415
    loaded = load_model(model, lazy=True)
    m = loaded[0] if isinstance(loaded, tuple) else loaded
    n = sum(v.size for _, v in tree_flatten(m.parameters()))
    peak = getattr(mx, "get_peak_memory", None)
    peak_gb = peak() / guard.GB if peak else float("nan")
    return f"{type(m).__module__}: {n / 1e9:.2f} G elemen parameter (terkuantisasi), puncak memori {peak_gb:.2f} GB"


def _tokenizer(model):
    try:
        return serve_link.load_tokenizer(model)
    except (FileNotFoundError, ImportError) as e:
        print("GAGAL memuat tokenizer:", e)
        return None


def cmd_cek(a) -> int:
    ok = True
    print(f"bihaba-trainer {__version__} | Python {platform.python_version()} | {platform.machine()}")
    print("paket:", ", ".join(f"{k}={v}" for k, v in package_versions().items()))
    try:
        d = serve_link.serve_python_dir()
        print(f"bihaba_serve: {d} {serve_link.serve_git_state()}")
    except serve_link.ServeLinkError as e:
        print("GAGAL:", e)
        return 1
    try:
        cmd, _ = serve_link.engine_command(a.model)
        print("engine:", cmd[0])
    except (FileNotFoundError, ValueError) as e:
        print("PERINGATAN engine:", e)
    tok = _tokenizer(a.model)
    if tok is None:
        return 1
    errs = template_consistency(tok, serve_link.format_messages())
    print("template latih vs server:", "IDENTIK" if not errs else "BEDA")
    for e in errs:
        ok = False
        print("  ", e)
    st = guard.read_status()
    print(f"memori: total {st.total_gb or 0:.0f} GB, tersedia ±{st.available_gb or 0:.1f} GB | GPU {st.gpu_util}% | "
          f"proses bihaba lain: {len(st.engines)}")
    if a.mlx:
        try:
            print("mlx-lm (lazy, tanpa materialisasi bobot):", _mlx_lazy_load(Path(a.model).expanduser()))
        except Exception as e:  # noqa: BLE001 — laporkan apa adanya: ini justru yang ingin diketahui
            ok = False
            print(f"mlx-lm GAGAL memuat: {type(e).__name__}: {e}")
    print("HASIL:", "LULUS" if ok else "GAGAL")
    return 0 if ok else 1


def cmd_data(a) -> int:
    tok = _tokenizer(a.model)
    if tok is None:
        return 1
    try:
        ds = load_dataset(a.data, tok, serve_link.format_messages(), max_len=a.max_len)
    except DataError as e:
        print("DATA GAGAL:", e)
        return 1
    lens = sorted(len(s.ids) for s in ds.samples)
    print(f"sampel {len(ds.samples)} | token {ds.n_tokens} | token target {ds.n_target} "
          f"({100 * ds.n_target / ds.n_tokens:.1f}%) | panjang median {lens[len(lens) // 2]} maks {lens[-1]}")
    print("token_sha256", ds.token_hash())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bihaba-train")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cek", help="cek lingkungan, template, dan pengaman (tanpa GPU)")
    c.add_argument("--model", required=True)
    c.add_argument("--mlx", action="store_true", help="coba muat model di mlx-lm secara lazy (bobot tidak dimaterialisasi)")
    c.set_defaults(fn=cmd_cek)
    d = sub.add_parser("data", help="tokenisasi dataset JSONL dengan template server, cetak statistik + hash")
    d.add_argument("--model", required=True)
    d.add_argument("--data", required=True)
    d.add_argument("--max-len", type=int, default=None)
    d.set_defaults(fn=cmd_data)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
