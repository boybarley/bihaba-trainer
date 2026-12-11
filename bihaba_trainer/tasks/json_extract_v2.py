"""Tugas 2: ekstraksi pesanan yang TIDAK jenuh. Dirancang agar model harus menalar, bukan sekadar menyalin.

v1 jenuh (adapter 300 iterasi = 100% exact), sehingga GRPO tidak punya sinyal hadiah. v2 menambah:
  - 1–3 item per pesanan, urutan sesuai penyebutan;
  - angka pengecoh: nomor pesanan, nomor telepon, harga, pesanan lama ("last time I got 3 ...");
  - koreksi: "actually make the X 7 instead of 5" → qty akhir yang dipakai;
  - item yang disebut tetapi tidak dipesan ("don't send the umbrella");
  - flag `express` (boolean) dari frasa pengiriman.
Ambang kelayakan (bench/ambang.toml [json_extract_v2]) ditulis sebelum diukur.

Baris: {"task":"json-extract-v2", "messages":[system,user,assistant], "answer":{name, city, items, express}}
"""
from __future__ import annotations

import json
import random
from collections import Counter

from .json_extract import CITIES, ITEMS, NAMES, WORDS

TASK = "json-extract-v2"
SYSTEM = ('Extract the order as JSON with exactly these keys: "name" (string), "city" (string), '
          '"items" (list of {"item": string, "qty": integer}, in the order they are first mentioned), '
          '"express" (boolean). Apply any corrections to quantities. Ignore items that are not being ordered '
          'and numbers that are not quantities. Reply with the JSON object only.')
KEYS = ("name", "city", "items", "express")

INTROS = [
    "Hi, this is {name} from {city}.",
    "{name} here, ordering for delivery to {city}.",
    "Customer: {name}. Delivery city: {city}.",
    "Hello! My name is {name} and I live in {city}.",
    "New order for {name} ({city}).",
]
EXPRESS_YES = ["Please use express shipping.", "I need it fast, express please.", "Send it express."]
EXPRESS_NO = ["No rush on this one.", "Standard shipping is fine.", ""]


def _qty(rng: random.Random, n: int) -> str:
    return WORDS[n] if n < len(WORDS) and rng.random() < 0.35 else str(n)


def _row(rng: random.Random) -> tuple[str, dict]:
    name, city = rng.choice(NAMES), rng.choice(CITIES)
    n_items = rng.choice([1, 2, 2, 3, 3])
    chosen = rng.sample(ITEMS, n_items + 2)
    items = [{"item": it, "qty": rng.randint(1, 20)} for it in chosen[:n_items]]
    decoy_item, past_item = chosen[n_items], chosen[n_items + 1]
    express = rng.random() < 0.4

    shown = [dict(x) for x in items]
    correction = None
    if rng.random() < 0.35:                                   # koreksi: teks awal menyebut qty lama
        k = rng.randrange(n_items)
        old = items[k]["qty"]
        new = rng.choice([q for q in range(1, 21) if q != old])
        items[k]["qty"] = new
        correction = f"Actually, make the {items[k]['item']} {_qty(rng, new)} instead of {_qty(rng, old)}."

    listed = ", ".join(f"{_qty(rng, x['qty'])} {x['item']}" for x in shown)
    if n_items > 1:
        head, last = listed.rsplit(", ", 1)
        listed = f"{head} and {last}"
    parts = [rng.choice(INTROS).format(name=name, city=city), f"I'd like {listed}."]
    distractors = [
        f"Order number {rng.randint(10000, 99999)}.",
        f"My phone is 08{rng.randint(10, 99)}-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}.",
        f"Last time I got {_qty(rng, rng.randint(2, 9))} {past_item}, but not this time.",
        f"Please don't send the {decoy_item}, I already have one.",
        f"Total budget is around {rng.randint(20, 400)} dollars.",
    ]
    parts += rng.sample(distractors, rng.randint(1, 3))
    if correction:
        parts.append(correction)
    parts.append(rng.choice(EXPRESS_YES) if express else rng.choice(EXPRESS_NO))
    text = " ".join(p for p in parts if p)
    return text, {"name": name, "city": city, "items": items, "express": express}


def target(ans: dict) -> str:
    return json.dumps({k: ans[k] for k in KEYS}, ensure_ascii=False)


def generate(seed: int, sizes: dict[str, int]) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    seen: set[str] = set()
    out: dict[str, list[dict]] = {}
    for split, n in sizes.items():
        rows, tries = [], 0
        while len(rows) < n:
            tries += 1
            if tries > 50 * n + 1000:
                raise RuntimeError(f"ruang kombinasi habis untuk split {split} (n={n})")
            text, ans = _row(rng)
            if text in seen:
                continue
            seen.add(text)
            rows.append({"task": TASK, "answer": ans, "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": text},
                {"role": "assistant", "content": target(ans)},
            ]})
        out[split] = rows
    return out


def _items_ok(v) -> bool:
    return isinstance(v, list) and all(isinstance(x, dict) and set(x) == {"item", "qty"} and isinstance(x["item"], str)
                                       and type(x["qty"]) is int for x in v)


def _items_f1(pred, gold) -> float:
    """F1 multiset atas pasangan (item, qty): kredit parsial untuk hadiah GRPO."""
    if not _items_ok(pred):
        return 0.0
    p = Counter((x["item"], x["qty"]) for x in pred)
    g = Counter((x["item"], x["qty"]) for x in gold)
    tp = sum((p & g).values())
    if tp == 0:
        return 0.0
    prec, rec = tp / sum(p.values()), tp / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def score(text: str, ans: dict) -> dict:
    """valid = objek JSON; exact = semua kunci benar (items: urutan & tipe persis) tanpa kunci lebih;
    field_acc = rata-rata name, city, express benar + items_f1 (empat komponen)."""
    try:
        obj = json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        obj = None
    if not isinstance(obj, dict):
        return {"valid": False, "exact": False, "field_acc": 0.0, "items_f1": 0.0}
    ok_name = obj.get("name") == ans["name"] and isinstance(obj.get("name"), str)
    ok_city = obj.get("city") == ans["city"] and isinstance(obj.get("city"), str)
    ok_expr = type(obj.get("express")) is bool and obj.get("express") == ans["express"]
    f1 = _items_f1(obj.get("items"), ans["items"])
    ok_items = _items_ok(obj.get("items")) and obj["items"] == ans["items"]
    exact = ok_name and ok_city and ok_expr and ok_items and set(obj) == set(KEYS)
    return {"valid": True, "exact": exact, "field_acc": (ok_name + ok_city + ok_expr + f1) / 4, "items_f1": f1}


def reward(text: str, ans: dict) -> float:
    s = score(text, ans)
    return 0.1 * s["valid"] + 0.6 * s["field_acc"] + 0.3 * s["exact"]
