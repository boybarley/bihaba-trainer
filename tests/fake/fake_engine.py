#!/usr/bin/env python3
"""Engine palsu yang meniru semantik protokol daemon qwen35 v15 (engines/qwen35/main.mm).

Ditiru: baris ready; request tanpa `cmd` = generate; validasi prompt kosong / di luar vocab / melebihi max_seq
→ {"done":true,"error":...}; satu {"tok":id} per token; stats `tokens` = jumlah token - 1 (seperti n_dec);
EOS menghentikan generasi; field tak dikenal diabaikan diam-diam; baris non-JSON diabaikan tanpa balasan;
`clear_state`; SIGUSR1 = batal. Prompt yang diawali token 7 menghasilkan EOS di token ke-2.

Token deterministik dari (seed, prompt). Tanpa seed, engine asli bisa beda antar request (estimasi spekulatif
dibawa antar request) → di sini ditiru dengan penghitung request.

Mode uji lewat argumen: --gagal-siap, --mati-setelah N (keluar di tengah request ke-N).
Kartu: dengan --kartu, meniru engine transformer 1.8.6 (`--card nama=path[,skala]`, field `cards` per request divalidasi
SEBELUM apa pun; nama tak dimuat → {"done":true,"baked":false,"error":"kartu tidak dimuat di engine ini: …"}),
dan kartu aktif mengubah token (seperti adapter sungguhan). Tanpa --kartu: field `cards` DIABAIKAN diam-diam
(seperti engine qwen35).
"""
import json
import signal
import sys

VOCAB, MAX_SEQ, EOS = 1000, 256, 999
args = sys.argv[1:]
cancel = False


def on_usr1(*_):
    global cancel
    cancel = True


signal.signal(signal.SIGUSR1, on_usr1)


def out(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


if "--gagal-siap" in args:
    print("ERROR: gagal memuat bobot", flush=True)
    sys.exit(3)
mati = int(args[args.index("--mati-setelah") + 1]) if "--mati-setelah" in args else -1
KARTU = "--kartu" in args
loaded = {args[i + 1].split("=", 1)[0] for i, a in enumerate(args) if a == "--card" and i + 1 < len(args)}

out({"ready": True, "cancel": True, "yield": True, "version": "v15-palsu", "arch": "fake", "max_seq": MAX_SEQ})
n_req = 0
for line in sys.stdin:
    if not line.strip():
        continue
    try:
        req = json.loads(line)
    except json.JSONDecodeError:
        continue
    card_mix = 0
    if KARTU and req.get("cards") is not None:
        rc = req["cards"]
        bad = None if isinstance(rc, dict) else "cards harus objek {nama: alpha}"
        for k in (rc if isinstance(rc, dict) else {}):
            if k not in loaded:
                bad = f"kartu tidak dimuat di engine ini: {k}"
                break
        if bad:
            out({"done": True, "baked": False, "error": bad, "tokens": 0})
            continue
        card_mix = sum(len(k) * 7919 + int(float(v) * 1000) for k, v in sorted(rc.items()))
    if req.get("cmd") == "clear_state":
        out({"cleared": True, "mb": 0.0})
        continue
    n_req += 1
    pids = req.get("prompt_ids") or []
    mt = max(1, int(req.get("max_tokens", 512)))
    if not pids or len(pids) + mt + 9 > MAX_SEQ:
        out({"done": True, "error": f"prompt ({len(pids)} token) + max_tokens ({mt}) melebihi max_seq ({MAX_SEQ})", "tokens": 0})
        continue
    if any(t < 0 or t >= VOCAB for t in pids):
        out({"done": True, "error": "token id di luar vocab", "tokens": 0})
        continue
    seed = req.get("seed", 1234 + n_req)
    state = (seed * 1_000_003 + sum((i + 1) * t for i, t in enumerate(pids)) + card_mix) % 2**31
    cancel = False
    toks = []
    for i in range(mt):
        if n_req == mati and i == 2:
            sys.exit(1)
        if cancel:
            break
        state = (state * 1103515245 + 12345) % 2**31
        t = EOS if (pids[0] == 7 and i == 1) else state % (VOCAB - 1)   # prompt diawali 7 → EOS di token ke-2
        toks.append(t)
        out({"tok": t})
        if t == EOS:
            break
    out({"done": True, "tokens": max(0, len(toks) - 1), "ms": 1.0, "prefill_ms": 1.0, "prompt_toks": len(pids),
         "cancelled": cancel})
