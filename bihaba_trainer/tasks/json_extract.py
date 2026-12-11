"""Tugas 1: ekstraksi pesanan berbahasa Inggris ke JSON. Data sintetis, bisa diulang persis dari seed.

Dipilih karena hadiahnya bisa dicek tepat (JSON valid + field cocok), cocok untuk SFT lalu GRPO, tidak butuh
perubahan server, dan realistis untuk model 0,3B. Bahasa Inggris karena MNN-Pocket tidak bisa bahasa Indonesia.

Baris: {"task":"json-extract", "messages":[system,user,assistant], "answer":{name,item,qty,city}}
"""
from __future__ import annotations

import json
import random

SYSTEM = ('Extract the order as JSON with exactly these keys: "name" (string), "item" (string), '
          '"qty" (integer), "city" (string). Reply with the JSON object only.')
KEYS = ("name", "item", "qty", "city")

NAMES = ["Alice", "Bob", "Carlos", "Diana", "Ethan", "Fatima", "George", "Hana", "Ivan", "Julia", "Kenji", "Laura",
         "Mohamed", "Nina", "Oscar", "Priya", "Quentin", "Rosa", "Samuel", "Tara", "Umar", "Vera", "William", "Xin",
         "Yusuf", "Zoe", "Ahmad", "Bella", "Chen", "Dewi", "Emil", "Farah", "Gabriel", "Ines", "Jonas", "Kira"]
ITEMS = ["coffee beans", "notebook", "desk lamp", "rice cooker", "phone case", "yoga mat", "water bottle",
         "backpack", "keyboard", "monitor stand", "tea set", "umbrella", "running shoes", "headphones", "candle",
         "frying pan", "blanket", "sunglasses", "wall clock", "plant pot", "chess board", "sketchbook",
         "bike helmet", "toaster", "printer paper", "travel mug", "mouse pad", "socks", "scarf", "power bank"]
CITIES = ["Jakarta", "Melbourne", "Tokyo", "Berlin", "Nairobi", "Lima", "Toronto", "Seoul", "Cairo", "Oslo",
          "Bandung", "Sydney", "Madrid", "Hanoi", "Chicago", "Lagos", "Dublin", "Manila", "Lisbon", "Denver",
          "Surabaya", "Perth", "Istanbul", "Bogota"]
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]

TEMPLATES = [
    "{name} wants {qty} {item} shipped to {city}.",
    "Please send {qty} {item} to {name} in {city}.",
    "Order from {name}: {item} x{qty}, deliver to {city}.",
    "Hi, this is {name}. I'd like to order {qty} {item}. My address is in {city}.",
    "Ship to {city}. Customer: {name}. Item: {item}. Quantity: {qty}.",
    "{name} from {city} just ordered {qty} of the {item}.",
    "Can you get {qty} {item} to {city}? It's for {name}.",
    "New order -> name={name}; city={city}; product={item}; amount={qty}",
    "{qty} {item} for {name} ({city}), thanks!",
    "Customer {name} in {city} needs {item}, quantity {qty}, as soon as possible.",
]
NOISE = ["", "", "", " Payment already done.", " Gift wrap please.", " Call before delivery.",
         " Note: the last order was 3 boxes of tea.", " Use express shipping."]


def _row(rng: random.Random) -> tuple[str, dict]:
    ans = {"name": rng.choice(NAMES), "item": rng.choice(ITEMS), "qty": rng.randint(1, 20), "city": rng.choice(CITIES)}
    qty_txt = WORDS[ans["qty"]] if ans["qty"] < len(WORDS) and rng.random() < 0.35 else str(ans["qty"])
    text = rng.choice(TEMPLATES).format(name=ans["name"], item=ans["item"], qty=qty_txt, city=ans["city"])
    return text + rng.choice(NOISE), ans


def target(ans: dict) -> str:
    return json.dumps({k: ans[k] for k in KEYS}, ensure_ascii=False)


def generate(seed: int, sizes: dict[str, int]) -> dict[str, list[dict]]:
    """Split dibangkitkan berurutan dari SATU aliran acak; teks user unik lintas split (tidak ada kebocoran eval)."""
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
            rows.append({"task": "json-extract", "answer": ans, "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": text},
                {"role": "assistant", "content": target(ans)},
            ]})
        out[split] = rows
    return out


def score(text: str, ans: dict) -> dict:
    """Ketat: keluaran harus objek JSON murni (spasi di tepi boleh). field_acc = proporsi kunci yang benar."""
    try:
        obj = json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        obj = None
    if not isinstance(obj, dict):
        return {"valid": False, "exact": False, "field_acc": 0.0}
    ok = sum(1 for k in KEYS if k in obj and obj[k] == ans[k] and type(obj[k]) is type(ans[k]))
    return {"valid": True, "exact": ok == len(KEYS) and set(obj) == set(KEYS), "field_acc": ok / len(KEYS)}


def reward(text: str, ans: dict) -> float:
    s = score(text, ans)
    return 0.2 * s["valid"] + 0.8 * s["field_acc"]
