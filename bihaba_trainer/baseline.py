"""Tahap 0: baseline LoRA mlx-lm (`mlx_lm.lora`) pada data dan seed yang sama. Ini garis yang harus dikalahkan.

Yang dicatat: token latih/s (median laporan, laporan pertama dibuang sebagai pemanasan), puncak memori, loss,
waktu dinding, status GPU saat mulai (SAH/TIDAK SAH), sidik jari model sebelum & sesudah, dan manifest lengkap.
Adapter disimpan di runs/<run>/adapter, tidak pernah di folder model.
"""
from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

from . import guard, model_guard, serve_link
from .manifest import build_manifest, write_json_atomic

RX_TRAIN = re.compile(r"Iter (\d+): Train loss ([\d.]+).*?Tokens/sec ([\d.]+).*?Peak mem ([\d.]+) GB")
RX_VAL = re.compile(r"Iter (\d+): Val loss ([\d.]+)")


def parse_log(text: str) -> dict:
    tr = [(int(i), float(loss), float(tps), float(mem)) for i, loss, tps, mem in RX_TRAIN.findall(text)]
    va = [(int(i), float(loss)) for i, loss in RX_VAL.findall(text)]
    if not tr:
        return {"ok": False}
    tps = [t[2] for t in tr[1:]] or [tr[0][2]]
    return {
        "ok": True,
        "reports": len(tr),
        "train_tok_per_s_median": statistics.median(tps),
        "train_tok_per_s_min": min(tps),
        "train_tok_per_s_max": max(tps),
        "peak_mem_gb": max(t[3] for t in tr),
        "train_loss_first": tr[0][1],
        "train_loss_last": tr[-1][1],
        "val_loss_first": va[0][1] if va else None,
        "val_loss_last": va[-1][1] if va else None,
    }


def prepare_data(src_dir: Path, dst_dir: Path) -> dict:
    """mlx-lm butuh train.jsonl + valid.jsonl berisi {"messages": ...} saja."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "valid"):
        n = 0
        with open(src_dir / f"{split}.jsonl", encoding="utf-8") as f, open(dst_dir / f"{split}.jsonl", "w", encoding="utf-8") as g:
            for line in f:
                if line.strip():
                    g.write(json.dumps({"messages": json.loads(line)["messages"]}, ensure_ascii=False) + "\n")
                    n += 1
        counts[split] = n
    return counts


def mlx_lm_command(*, model: str, data: Path, adapter: Path, iters: int, batch_size: int, lr: float,
                   num_layers: int, seed: int, max_seq: int) -> list[str]:
    return [sys.executable, "-m", "mlx_lm.lora", "--model", model, "--train", "--data", str(data),
            "--fine-tune-type", "lora", "--iters", str(iters), "--batch-size", str(batch_size),
            "--learning-rate", str(lr), "--num-layers", str(num_layers), "--mask-prompt", "--seed", str(seed),
            "--max-seq-length", str(max_seq), "--adapter-path", str(adapter), "--steps-per-report", "10",
            "--steps-per-eval", str(iters), "--val-batches", "10", "--save-every", str(iters)]


def run(*, model: str, data_dir: str, runs_dir: str, iters: int, batch_size: int, lr: float, num_layers: int,
        seed: int, max_seq: int, force: bool) -> int:
    model_p = Path(model).expanduser().resolve()
    st = guard.read_status()
    why = guard.check(st, need_gb=4.0)
    sah = not why
    for w in why:
        print("PERINGATAN:", w)
    if not sah and not force:
        print("Ditolak: angka kecepatan tidak akan sah. Ulangi saat GPU kosong, atau --paksa untuk uji kebenaran saja.")
        return 2
    run_dir = Path(runs_dir).resolve() / f"baseline-mlxlm-{model_p.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    model_guard.assert_outside(model_p, run_dir)
    print("sidik jari model (sha256 semua file)…")
    fp = model_guard.fingerprint(model_p)
    counts = prepare_data(Path(data_dir), run_dir / "data")
    cmd = mlx_lm_command(model=str(model_p), data=run_dir / "data", adapter=run_dir / "adapter", iters=iters,
                         batch_size=batch_size, lr=lr, num_layers=num_layers, seed=seed, max_seq=max_seq)
    print("$", " ".join(cmd))
    t0 = time.perf_counter()
    with open(run_dir / "train.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        lines = []
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            lines.append(line)
        rc = proc.wait()
    wall = time.perf_counter() - t0
    model_guard.verify(model_p, fp)
    print("model asli: UTUH (sha256 sama dengan sebelum run)")
    metrics = {"returncode": rc, "wall_s": round(wall, 1), "sah": sah, "status_awal": vars(st), **parse_log("".join(lines))}
    cfg = {"tool": "mlx_lm.lora", "model": str(model_p), "data_dir": str(Path(data_dir).resolve()), "iters": iters,
           "batch_size": batch_size, "lr": lr, "num_layers": num_layers, "max_seq": max_seq, "mask_prompt": True,
           "lora": "default mlx-lm (rank 8, scale 20, dropout 0)", "counts": counts}
    data_meta = json.loads((Path(data_dir) / "meta.json").read_text()) if (Path(data_dir) / "meta.json").exists() else {}
    man = build_manifest(seed=seed, config=cfg, data_hash=data_meta.get("train_sha256", "?"),
                         n_samples=counts["train"], n_tokens=-1, serve_git=serve_link.serve_git_state(),
                         trainer_git=serve_link.git_state(Path(__file__).resolve().parents[1]),
                         extra={"model_fingerprint": fp, "metrics": metrics, "command": cmd})
    write_json_atomic(run_dir / "manifest.json", man)
    write_json_atomic(run_dir / "metrics.json", metrics)
    print(json.dumps({k: metrics.get(k) for k in ("returncode", "sah", "wall_s", "train_tok_per_s_median",
                                                   "peak_mem_gb", "train_loss_first", "train_loss_last",
                                                   "val_loss_last")}, indent=1))
    print("run:", run_dir)
    return 0 if rc == 0 and metrics.get("ok") else 1
