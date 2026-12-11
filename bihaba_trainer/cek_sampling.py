"""Cek apakah sampling benar-benar aktif: G sampel per prompt → berapa keluaran BERBEDA (bukan total token).

Diagnosis yang diharapkan:
  - seed sama dua kali → identik (determinisme);
  - temperature 0 → 1 keluaran berbeda per prompt;
  - temperature 2 → hampir semua berbeda, bahkan untuk model yang sangat yakin;
  - model dasar (kurang yakin) pada temperature 1 → banyak yang berbeda.
Kalau engine tetap 1 keluaran per prompt pada temperature 2 sementara mlx bervariasi, sampling engine rusak.
"""
from __future__ import annotations


def distinct(outputs: list[list[int]]) -> int:
    return len({tuple(o) for o in outputs})


def engine_samples(client, prompt: list[int], group: int, *, temperature: float, seed: int, max_tokens: int,
                   cards: dict | None, full: bool = True) -> list[list[int]]:
    extra = {"top_p": 1.0, "top_k": 0, "min_p": 0.0} if full else {}
    return [client.generate(prompt, max_tokens=max_tokens, seed=seed + g, temperature=temperature, cards=cards,
                            **extra).tokens for g in range(group)]


def mlx_samples(model, tok, prompt: list[int], group: int, *, temperature: float, seed: int,
                max_tokens: int) -> list[list[int]]:
    import mlx.core as mx  # noqa: PLC0415
    from mlx_lm.generate import batch_generate  # noqa: PLC0415
    from mlx_lm.sample_utils import make_sampler  # noqa: PLC0415
    mx.random.seed(seed)
    r = batch_generate(model, tok, prompts=[list(prompt)] * group, max_tokens=max_tokens,
                       sampler=make_sampler(temp=temperature), return_token_ids=True)
    ids = getattr(r, "token_ids", None)
    if ids is None:
        raise RuntimeError(f"BatchResponse tanpa token_ids: {dir(r)}")
    return [list(x) for x in ids]
