"""Bench rollout GRPO: G sampel per prompt, engine bihaba (berurutan, berbagi prefix lewat state live) vs mlx-lm
`batch_generate` (G sekuens sekaligus). Adapter/kartu sama di kedua sisi, temperature sama, prompt dari jalur server.

Pola adil seperti bihaba-serve/scripts/banding_mlx.py: kedua backend dimuat sekali, ronde berselang-seling dengan
urutan dibalik tiap ronde, jeda pendingin, median + rentang. Token dihitung dari id yang benar-benar dihasilkan.
"""
from __future__ import annotations

import inspect
import statistics
import time
from typing import Callable

# backend: fungsi(prompts: list[list[int]], group: int, seed: int) -> jumlah token dihasilkan
Backend = Callable[[list, int, int], int]


def run_rounds(backends: dict[str, Backend], prompts: list, group: int, rounds: int, seed: int,
               pause_s: float = 0.0, sleep=time.sleep, clock=time.perf_counter) -> dict:
    names = list(backends)
    res = {n: [] for n in names}
    for r in range(rounds):
        order = names if r % 2 == 0 else names[::-1]
        for i, n in enumerate(order):
            if pause_s and (r or i):
                sleep(pause_s)
            t0 = clock()
            ntok = backends[n](prompts, group, seed + r)
            dt = clock() - t0
            res[n].append({"tokens": ntok, "seconds": dt, "tok_per_s": ntok / dt if dt > 0 else 0.0})
    out = {}
    for n, rs in res.items():
        tps = [x["tok_per_s"] for x in rs]
        out[n] = {"median_tok_per_s": statistics.median(tps), "min": min(tps), "max": max(tps), "rounds": rs}
    return out


# Bawaan SamplingConfig engine: top_p 0,95, top_k 40, min_p 0,05. make_sampler(temp) mlx-lm: semuanya mati.
# Tanpa menyamakan ini, model yang yakin (p_top1 > 0,95) praktis greedy di engine (run 2026-12-12 00:00: token/ronde
# engine identik 3 ronde, mlx bervariasi). Engine tetap hanya bisa memilih dari 64 logit teratas (topk_logits_64),
# jadi distribusinya tidak pernah persis = kebijakan model; itu salah satu alasan rollout RL di MLX.
ENGINE_FULL_SAMPLING = {"top_p": 1.0, "top_k": 0, "min_p": 0.0}


def engine_backend(client, *, max_tokens: int, temperature: float, cards: dict | None,
                   eos_ids: set[int] = frozenset()) -> Backend:
    """Token EOS tidak dihitung (mlx-lm juga tidak menghitungnya), agar jumlah token setara. Pemotongan sampling
    engine dimatikan agar distribusinya sedekat mungkin dengan mlx (lihat ENGINE_FULL_SAMPLING)."""
    def run(prompts, group, seed):
        n = 0
        for pi, p in enumerate(prompts):
            for g in range(group):
                toks = client.generate(p, max_tokens=max_tokens, seed=seed * 100_003 + pi * 1_009 + g,
                                       temperature=temperature, cards=cards, **ENGINE_FULL_SAMPLING).tokens
                n += sum(1 for t in toks if t not in eos_ids)
        return n
    return run


def mlx_batch_backend(model_dir: str, *, adapter: str | None, max_tokens: int, temperature: float) -> tuple[Backend, str]:
    """Pakai mlx_lm batch_generate bila ada; kalau API-nya tidak cocok, MENOLAK (bukan diam-diam berurutan)."""
    import mlx.core as mx  # noqa: PLC0415
    from mlx_lm import load  # noqa: PLC0415
    from mlx_lm.sample_utils import make_sampler  # noqa: PLC0415
    try:
        from mlx_lm import batch_generate  # noqa: PLC0415
    except ImportError:
        from mlx_lm.generate import batch_generate  # noqa: PLC0415
    model, tok = load(model_dir, adapter_path=adapter)
    sig = inspect.signature(batch_generate)
    sampler = make_sampler(temp=temperature)
    kw = {"max_tokens": max_tokens}
    params = sig.parameters
    takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    # mlx-lm 0.32.2: sampler TIDAK bernama di signatur, diteruskan lewat **kwargs ke BatchGenerator. Versi pertama
    # bench ini hanya mengirim sampler bila namanya tercantum → mlx berjalan greedy (token/ronde identik 3 ronde).
    if "sampler" in params or takes_kwargs:
        kw["sampler"] = sampler
    else:
        raise RuntimeError(f"batch_generate tidak menerima sampler: {sig}")
    if "verbose" in params:
        kw["verbose"] = False
    if "return_token_ids" in params:
        kw["return_token_ids"] = True

    def count(resp) -> int:
        for attr in ("token_ids", "tokens"):
            v = getattr(resp, attr, None)
            if isinstance(v, list):
                return sum(len(x) for x in v)
        texts = getattr(resp, "texts", None)
        if texts is None:
            raise RuntimeError(f"tidak tahu cara menghitung token dari {type(resp).__name__}: {dir(resp)}")
        return sum(len(tok.encode(t, add_special_tokens=False)) for t in texts)

    def run(prompts, group, seed):
        mx.random.seed(seed)
        n = 0
        for p in prompts:
            n += count(batch_generate(model, tok, prompts=[list(p)] * group, **kw))
        return n
    return run, f"batch_generate{sig}"
