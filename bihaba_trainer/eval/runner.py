"""Eval: prompt dibangun lewat jalur tokenisasi SERVER, lalu digenerasi oleh backend yang dipilih.

Backend `engine` = engine bihaba (yang benar-benar menyajikan). Backend `mlx` = mlx-lm (opsional dengan adapter),
dipakai untuk menilai hasil latih baseline sebelum engine mendukung adapter. Prompt token kedua backend identik,
jadi selisih skor hanya berasal dari bobot/numerik, bukan dari template.
Greedy (temperature 0) + seed tetap → bisa diulang.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

Generate = Callable[[list[int]], list[int]]


@dataclass
class EvalResult:
    n: int
    valid: float
    exact: float
    field_acc: float
    gen_tokens: int
    seconds: float
    rows: list = field(default_factory=list, repr=False)

    def summary(self) -> dict:
        return {"n": self.n, "valid": round(self.valid, 4), "exact": round(self.exact, 4),
                "field_acc": round(self.field_acc, 4), "gen_tokens": self.gen_tokens,
                "seconds": round(self.seconds, 2), "gen_tok_per_s": round(self.gen_tokens / max(self.seconds, 1e-9), 1)}


def load_rows(path: str | Path, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def evaluate(rows: list[dict], gen: Generate, tok, scorer: Callable[[str, dict], dict]) -> EvalResult:
    out, t0, ntok = [], time.perf_counter(), 0
    for r in rows:
        msgs = r["messages"]
        if msgs[-1]["role"] != "assistant":
            raise ValueError("baris eval harus diakhiri jawaban asisten acuan")
        prompt_ids, _ = tok.format_chat_with_prefix(msgs[:-1])
        ids = gen(prompt_ids)
        ntok += len(ids)
        text = tok.decode(ids)
        out.append({"prompt": msgs[-2]["content"], "output": text, "answer": r["answer"], **scorer(text, r["answer"])})
    n = len(out)
    if n == 0:
        raise ValueError("eval kosong")
    return EvalResult(n=n, valid=sum(o["valid"] for o in out) / n, exact=sum(o["exact"] for o in out) / n,
                      field_acc=sum(o["field_acc"] for o in out) / n, gen_tokens=ntok,
                      seconds=time.perf_counter() - t0, rows=out)


def engine_backend(client, *, max_tokens: int, seed: int, cards: dict[str, float] | None = None) -> Generate:
    def gen(prompt_ids: list[int]) -> list[int]:
        return client.generate(prompt_ids, max_tokens=max_tokens, seed=seed, temperature=0.0, cards=cards).tokens
    return gen


def mlx_backend(model_dir: str | Path, *, max_tokens: int, eos_ids: set[int], adapter: str | Path | None = None):
    """Greedy mlx-lm. Berhenti di EOS mlx-lm ATAU EOS bihaba (himpunan sama dengan server)."""
    from mlx_lm import load  # noqa: PLC0415
    from mlx_lm.generate import stream_generate  # noqa: PLC0415
    model, mtok = load(str(Path(model_dir).expanduser()), adapter_path=str(adapter) if adapter else None)

    def gen(prompt_ids: list[int]) -> list[int]:
        ids = []
        for resp in stream_generate(model, mtok, prompt=prompt_ids, max_tokens=max_tokens):
            ids.append(int(resp.token))
            if resp.token in eos_ids:
                break
        return ids
    return gen
