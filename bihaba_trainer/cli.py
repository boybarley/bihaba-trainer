"""bihaba-train: perintah trainer.

  bihaba-train cek  --model ~/models/Bihaba-bagus-pakai [--mlx]   # lingkungan, template, pengaman; tanpa GPU
  bihaba-train data --model ~/models/Bihaba-bagus-pakai --data x.jsonl [--max-len N]
  bihaba-train buat-data --tugas json-extract --seed 1234 --out data/json-extract
  bihaba-train sidik --model DIR [--simpan f.json | --cek f.json]          # sha256 semua file model
  bihaba-train eval --model DIR --data eval.jsonl --backend engine|mlx [--adapter runs/x/adapter]
  bihaba-train baseline --model DIR --data data/json-extract [--paksa]      # tahap 0: mlx_lm.lora
  bihaba-train kartu --adapter runs/x/adapter --base DIR --domain json-extract   # → bihaba-card/1
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from . import __version__, guard, model_guard, serve_link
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


def cmd_buat_data(a) -> int:
    from .manifest import sha256_file, write_json_atomic  # noqa: PLC0415
    from .tasks import TASKS  # noqa: PLC0415
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = {"train": a.n_train, "valid": a.n_valid, "eval": a.n_eval}
    splits = TASKS[a.tugas].generate(a.seed, sizes)
    meta = {"task": a.tugas, "seed": a.seed, "sizes": sizes}
    for name, rows in splits.items():
        p = out / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta[f"{name}_sha256"] = sha256_file(p)
    write_json_atomic(out / "meta.json", meta)
    print(json.dumps(meta, indent=1))
    return 0


def cmd_sidik(a) -> int:
    fp = model_guard.fingerprint(a.model)
    total = sum(v["size"] for v in fp["files"].values())
    print(f"{fp['path']}: {len(fp['files'])} file, {total / 1e9:.2f} GB")
    if a.simpan:
        model_guard.assert_outside(a.model, a.simpan)
        Path(a.simpan).write_text(json.dumps(fp, indent=1))
        print("disimpan:", a.simpan)
    if a.cek:
        d = model_guard.diff(json.loads(Path(a.cek).read_text()), fp)
        print("UTUH" if not d else "BERUBAH:\n  " + "\n  ".join(d))
        return 0 if not d else 1
    return 0


def cmd_eval(a) -> int:
    from .eval import engine_backend, evaluate, load_rows, mlx_backend  # noqa: PLC0415
    from .manifest import write_json_atomic  # noqa: PLC0415
    from .rollout import EngineClient  # noqa: PLC0415
    from .tasks import TASKS  # noqa: PLC0415
    adapter_sha = None
    if a.adapter:
        ap = Path(a.adapter)
        af = ap / "adapters.safetensors" if ap.is_dir() else ap        # folder mlx-lm atau file kartu native
        if not af.is_file():
            print(f"GAGAL: adapter tidak ditemukan: {af}")
            return 1
        from .manifest import sha256_file  # noqa: PLC0415
        adapter_sha = sha256_file(af)
    if a.out:
        out = Path(a.out).resolve()
        cwd = Path.cwd().resolve()
        if not (out == cwd or cwd in out.parents):
            print(f"GAGAL: --out {out} berada di luar folder kerja {cwd}")
            return 1
        model_guard.assert_outside(a.model, out)
    tok = _tokenizer(a.model)
    if tok is None:
        return 1
    rows = load_rows(a.data, a.limit)
    scorer = TASKS[rows[0].get("task", "json-extract")].score
    card_info = None
    if a.backend == "engine":
        cards_arg, active = None, None
        if a.adapter:
            serve_link.import_serve()
            from bihaba_serve import cards as C  # noqa: PLC0415
            try:
                card = C.load_card(a.adapter, "uji")
                warns = C.check_card_for_base(card, a.model)
            except C.CardError as e:
                print("GAGAL kartu:", e)
                return 1
            for w in warns:
                print("PERINGATAN kartu:", w)
            # mlx-lm: skala wajib lewat argumen; native: dari metadata kartu.
            cards_arg = [("uji", str(card.path), card.scale if card.kind == "mlx" else None)]
            active = {"uji": a.alpha}
            card_info = {"summary": card.summary(), "kind": card.kind, "alpha": a.alpha}
            print("kartu:", card.summary())
        with EngineClient.for_model(a.model, cards=cards_arg) as client:
            res = evaluate(rows, engine_backend(client, max_tokens=a.max_tokens, seed=a.seed, cards=active), tok, scorer)
    else:
        if a.adapter and not Path(a.adapter).is_dir():
            print("GAGAL: backend mlx butuh folder adapter mlx-lm (kartu native dievaluasi lewat --backend engine)")
            return 1
        res = evaluate(rows, mlx_backend(a.model, max_tokens=a.max_tokens, eos_ids=tok.eos_ids, adapter=a.adapter),
                       tok, scorer)
    peak = None
    if a.backend == "mlx":
        import mlx.core as mx  # noqa: PLC0415
        fn = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
        peak = round(fn() / 1024 ** 3, 3)
    summ = {"backend": a.backend, "model": str(Path(a.model).expanduser()), "adapter": a.adapter,
            "adapter_sha256": adapter_sha, "card": card_info, "data": a.data, "seed": a.seed, "peak_mem_gb": peak, **res.summary()}
    print(json.dumps(summ, indent=1))
    if a.out:
        write_json_atomic(Path(a.out) / "summary.json", summ)
        with open(Path(a.out) / "rows.jsonl", "w", encoding="utf-8") as f:
            for r in res.rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("hasil per baris:", Path(a.out) / "rows.jsonl")
    return 0


def cmd_kartu(a) -> int:
    from .card import CardExportError, export_mlx_adapter  # noqa: PLC0415
    out_dir = a.out or str(Path(a.adapter).parent / "card")
    extra = {}
    man = Path(a.adapter).parent / "manifest.json"
    if man.is_file():
        from .manifest import sha256_file  # noqa: PLC0415
        extra["train_manifest_sha256"] = sha256_file(man)
    try:
        p = export_mlx_adapter(a.adapter, a.base, domain=a.domain, out_dir=out_dir, version=a.version, extra_meta=extra)
    except CardExportError as e:
        print("GAGAL:", e)
        return 1
    serve_link.import_serve()
    from bihaba_serve import cards as C  # noqa: PLC0415
    print("kartu:", C.load_card(p, a.domain).summary())
    print("file:", p)
    return 0


def cmd_bench_rollout(a) -> int:
    from .bench_rollout import engine_backend as eb, mlx_batch_backend, run_rounds  # noqa: PLC0415
    from .eval import load_rows  # noqa: PLC0415
    from .rollout import EngineClient  # noqa: PLC0415
    st = guard.read_status()
    why = guard.check(st, need_gb=4.0)
    for w in why:
        print("PERINGATAN:", w)
    if why and not a.paksa:
        print("Ditolak: angka tidak akan sah. Ulangi saat GPU kosong (atau --paksa untuk uji alur saja).")
        return 2
    tok = _tokenizer(a.model)
    if tok is None:
        return 1
    rows = load_rows(a.data, a.prompts)
    prompts = [tok.format_chat_with_prefix(r["messages"][:-1])[0] for r in rows]
    serve_link.import_serve()
    from bihaba_serve import cards as C  # noqa: PLC0415
    card = C.load_card(a.adapter, "uji")
    C.check_card_for_base(card, a.model)
    mlx_run, api = mlx_batch_backend(str(Path(a.model).expanduser()), adapter=a.adapter, max_tokens=a.max_tokens,
                                     temperature=a.temp)
    print("mlx:", api)
    with EngineClient.for_model(a.model, cards=[("uji", str(card.path), card.scale)]) as client:
        eng_run = eb(client, max_tokens=a.max_tokens, temperature=a.temp, cards={"uji": 1.0}, eos_ids=set(tok.eos_ids))
        eng_run(prompts[:1], 1, 0)                                         # pemanasan (bukan diukur)
        mlx_run(prompts[:1], 1, 0)
        res = run_rounds({"engine": eng_run, "mlx_batch": mlx_run}, prompts, a.group, a.rounds, a.seed, a.jeda)
    for n, r in res.items():
        print(f"{n:10s} median {r['median_tok_per_s']:.1f} tok/s (min {r['min']:.1f}, maks {r['max']:.1f}), "
              f"token/ronde {[x['tokens'] for x in r['rounds']]}")
        if len({x["tokens"] for x in r["rounds"]}) == 1 and a.temp > 0:
            print(f"  CATATAN {n}: token/ronde identik di semua ronde pada temp {a.temp} — cek apakah sampling "
                  f"benar-benar aktif (atau model sangat yakin)")
    ratio = res["engine"]["median_tok_per_s"] / max(res["mlx_batch"]["median_tok_per_s"], 1e-9)
    keputusan = ("BANGUN fitur RL engine" if ratio >= 1.6 else
                 "TUNDA: ukur waktu gradien dulu" if ratio >= 1.0 else "ROLLOUT DI MLX, engine untuk eval/sajian")
    print(f"rasio engine/mlx_batch = {ratio:.2f}x → {keputusan} | sah={not why}")
    if a.out:
        from .manifest import write_json_atomic  # noqa: PLC0415
        write_json_atomic(Path(a.out) / "bench_rollout.json", {"ratio": ratio, "keputusan": keputusan, "sah": not why,
                          "status": vars(st), "args": vars(a) | {"fn": None}, "mlx_api": api, "hasil": res})
    return 0


def cmd_cek_sampling(a) -> int:
    from .cek_sampling import distinct, engine_samples, mlx_samples  # noqa: PLC0415
    from .eval import load_rows  # noqa: PLC0415
    from .rollout import EngineClient  # noqa: PLC0415
    tok = _tokenizer(a.model)
    if tok is None:
        return 1
    rows = load_rows(a.data, a.prompts)
    prompts = [tok.format_chat_with_prefix(r["messages"][:-1])[0] for r in rows]
    cards_arg, active = None, None
    if a.adapter:
        serve_link.import_serve()
        from bihaba_serve import cards as C  # noqa: PLC0415
        card = C.load_card(a.adapter, "uji")
        cards_arg, active = [("uji", str(card.path), card.scale)], {"uji": 1.0}
    temps = [float(t) for t in a.temps.split(",")]
    lab = "kartu" if a.adapter else "dasar"
    with EngineClient.for_model(a.model, cards=cards_arg) as client:
        same = [engine_samples(client, prompts[0], 1, temperature=1.0, seed=777, max_tokens=a.max_tokens,
                               cards=active)[0] for _ in range(2)]
        print(f"engine {lab}: seed sama 2x → {'IDENTIK' if same[0] == same[1] else 'BEDA (tidak deterministik)'}")
        for t in temps:
            for full in (True, False):
                d = [distinct(engine_samples(client, p, a.group, temperature=t, seed=1000 * i, max_tokens=a.max_tokens,
                                             cards=active, full=full)) for i, p in enumerate(prompts)]
                print(f"engine {lab} T={t} {'penuh ' if full else 'bawaan'}: keluaran berbeda per prompt {d} (dari {a.group})")
    if not a.tanpa_mlx:
        from mlx_lm import load  # noqa: PLC0415
        model, mtok = load(str(Path(a.model).expanduser()), adapter_path=a.adapter if a.adapter and Path(a.adapter).is_dir() else None)
        for t in temps:
            d = [distinct(mlx_samples(model, mtok, p, a.group, temperature=t, seed=1000 * i, max_tokens=a.max_tokens))
                 for i, p in enumerate(prompts)]
            print(f"mlx    {lab} T={t}       : keluaran berbeda per prompt {d} (dari {a.group})")
    return 0


def cmd_baseline(a) -> int:
    from .baseline import run  # noqa: PLC0415
    return run(model=a.model, data_dir=a.data, runs_dir=a.runs, iters=a.iters, batch_size=a.batch_size, lr=a.lr,
               num_layers=a.num_layers, seed=a.seed, max_seq=a.max_seq, force=a.paksa)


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
    b = sub.add_parser("buat-data", help="bangkitkan data sintetis (train/valid/eval) dari seed")
    b.add_argument("--tugas", default="json-extract", choices=["json-extract", "json-extract-v2"])
    b.add_argument("--seed", type=int, default=1234)
    b.add_argument("--n-train", type=int, default=2000)
    b.add_argument("--n-valid", type=int, default=100)
    b.add_argument("--n-eval", type=int, default=200)
    b.add_argument("--out", default="data/json-extract")
    b.set_defaults(fn=cmd_buat_data)
    s_ = sub.add_parser("sidik", help="sidik jari sha256 semua file model (simpan / cek)")
    s_.add_argument("--model", required=True)
    g = s_.add_mutually_exclusive_group()
    g.add_argument("--simpan")
    g.add_argument("--cek")
    s_.set_defaults(fn=cmd_sidik)
    e = sub.add_parser("eval", help="eval greedy lewat engine bihaba atau mlx-lm (prompt dari jalur server)")
    e.add_argument("--model", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--backend", choices=["engine", "mlx"], default="engine")
    e.add_argument("--adapter", default=None)
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--max-tokens", type=int, default=96)
    e.add_argument("--seed", type=int, default=1234)
    e.add_argument("--alpha", type=float, default=1.0, help="kekuatan kartu (engine), 1.0 = setara mlx-lm")
    e.add_argument("--out", default=None, help="folder untuk summary.json + rows.jsonl")
    e.set_defaults(fn=cmd_eval)
    bl = sub.add_parser("baseline", help="tahap 0: LoRA mlx_lm.lora pada data yang sama (garis yang harus dikalahkan)")
    bl.add_argument("--model", required=True)
    bl.add_argument("--data", default="data/json-extract")
    bl.add_argument("--runs", default="runs")
    bl.add_argument("--iters", type=int, default=300)
    bl.add_argument("--batch-size", type=int, default=8)
    bl.add_argument("--lr", type=float, default=1e-4)
    bl.add_argument("--num-layers", type=int, default=-1, help="-1 = semua lapis")
    bl.add_argument("--seed", type=int, default=1234)
    bl.add_argument("--max-seq", type=int, default=512)
    bl.add_argument("--paksa", action="store_true", help="jalan meski GPU sibuk (angka kecepatan TIDAK SAH)")
    bl.set_defaults(fn=cmd_baseline)
    r = sub.add_parser("bench-rollout", help="G sampel/prompt: engine+kartu vs mlx-lm batch_generate+adapter")
    r.add_argument("--model", required=True)
    r.add_argument("--adapter", required=True, help="folder adapter mlx-lm (dipakai kedua sisi)")
    r.add_argument("--data", default="data/json-extract/train.jsonl")
    r.add_argument("--prompts", type=int, default=16)
    r.add_argument("--group", type=int, default=8)
    r.add_argument("--max-tokens", type=int, default=64)
    r.add_argument("--temp", type=float, default=1.0)
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--jeda", type=float, default=5.0)
    r.add_argument("--seed", type=int, default=1234)
    r.add_argument("--out", default=None)
    r.add_argument("--paksa", action="store_true")
    r.set_defaults(fn=cmd_bench_rollout)
    cs = sub.add_parser("cek-sampling", help="hitung keluaran berbeda dari G sampel (engine vs mlx), T=1 dan 2")
    cs.add_argument("--model", required=True)
    cs.add_argument("--adapter", default=None, help="folder adapter mlx-lm (opsional; tanpa = model dasar)")
    cs.add_argument("--data", default="data/json-extract/eval.jsonl")
    cs.add_argument("--prompts", type=int, default=4)
    cs.add_argument("--group", type=int, default=16)
    cs.add_argument("--max-tokens", type=int, default=48)
    cs.add_argument("--temps", default="1.0,2.0")
    cs.add_argument("--tanpa-mlx", action="store_true")
    cs.set_defaults(fn=cmd_cek_sampling)
    k = sub.add_parser("kartu", help="ekspor adapter mlx-lm ke kartu bihaba-card/1 (divalidasi pembaca server)")
    k.add_argument("--adapter", required=True, help="folder keluaran mlx_lm.lora")
    k.add_argument("--base", required=True, help="model base yang dipakai SAAT LATIH (base_hash diambil dari sini)")
    k.add_argument("--domain", required=True)
    k.add_argument("--version", default="0.1.0")
    k.add_argument("--out", default=None, help="folder keluaran (bawaan: <run>/card)")
    k.set_defaults(fn=cmd_kartu)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
