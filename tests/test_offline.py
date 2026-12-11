"""Tes offline bihaba-trainer (tanpa GPU, tanpa model, tanpa mlx).

  .venv/bin/python -m unittest discover -s tests -v        (atau: make test)

Template dan tokenizer diambil dari bihaba_serve ASLI (BIHABA_SERVE_DIR, default ~/bihaba-next/python);
hanya tokenizer.json yang dipalsukan. Engine dipalsukan oleh tests/fake/fake_engine.py yang meniru protokol v15.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bihaba_trainer import guard, serve_link  # noqa: E402
from bihaba_trainer.cli import PROBE, template_consistency  # noqa: E402
from bihaba_trainer.data import DataError, load_dataset, render_conversation  # noqa: E402
from bihaba_trainer.manifest import build_manifest, config_hash, sha256_file, write_json_atomic  # noqa: E402
from bihaba_trainer.rollout import EngineClient, EngineError  # noqa: E402

FAKE = [sys.executable, str(ROOT / "tests" / "fake" / "fake_engine.py")]
try:
    serve_link.import_serve()
    HAVE_SERVE = True
except serve_link.ServeLinkError:
    HAVE_SERVE = False

SPECIAL = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>"]
SPLIT = re.compile("(" + "|".join(re.escape(s) for s in SPECIAL) + ")")


class _Enc:
    def __init__(self, ids):
        self.ids = ids


class FakeRawTokenizer:
    """Pengganti `tokenizers.Tokenizer`: token spesial = satu id, sisanya per karakter (BPE nyata menggabung, tapi
    yang diuji di sini adalah KESAMAAN jalur latih vs jalur server, bukan kualitas tokenisasi)."""

    def encode(self, text, add_special_tokens=False):
        ids = []
        for part in SPLIT.split(text):
            if part in SPECIAL:
                ids.append(100_000 + SPECIAL.index(part))
            else:
                ids.extend(ord(c) for c in part)
        return _Enc(ids)

    def token_to_id(self, s):
        return 100_000 + SPECIAL.index(s) if s in SPECIAL else None

    def decode(self, ids, skip_special_tokens=True):
        return "".join("" if t >= 100_000 and skip_special_tokens else
                       (SPECIAL[t - 100_000] if t >= 100_000 else chr(t)) for t in ids)


def fake_tokenizer(template="qwen35"):
    """ResilientTokenizer ASLI dari bihaba_serve, hanya `_tok` yang dipalsukan → format_chat_with_prefix asli teruji."""
    from bihaba_serve.tokenizer import ResilientTokenizer
    tok = ResilientTokenizer.__new__(ResilientTokenizer)
    tok.template, tok._tok, tok._mode = template, FakeRawTokenizer(), "fast_raw"
    tok.eos_ids = {100_001}
    return tok


@unittest.skipUnless(HAVE_SERVE, "bihaba_serve tidak ditemukan (set BIHABA_SERVE_DIR)")
class TestData(unittest.TestCase):
    def setUp(self):
        self.tok = fake_tokenizer()
        self.fmt = serve_link.format_messages()

    def test_identik_dengan_jalur_server(self):
        self.assertEqual(template_consistency(self.tok, self.fmt), [])

    def test_mutasi_template_ketahuan(self):
        # Uji mutasi: kalau trainer memakai template lain (mis. tanpa blok think kosong), cek konsistensi HARUS gagal.
        def fmt_salah(msgs, template, enable_thinking):
            s, full = self.fmt(msgs, template=template, enable_thinking=enable_thinking)
            return s, full.replace("<think>\n\n</think>\n\n", "")
        self.assertEqual(len(template_consistency(self.tok, fmt_salah)), 2)

    def test_bentuk_sampel_sama_dengan_id_sesi_server(self):
        samples = list(render_conversation(PROBE, self.tok, self.fmt, source="x"))
        self.assertEqual(len(samples), 2)
        for s, k in zip(samples, (2, 4)):
            prompt, _ = self.tok.format_chat_with_prefix(PROBE[:k])
            expect = prompt + self.tok.encode_raw(PROBE[k]["content"]) + [self.tok.token_id("<|im_end|>")]
            self.assertEqual(list(s.ids), expect)          # = "ids" sesi di daemon.py: prompt + raw + [im_end]
            self.assertEqual(s.prompt_len, len(prompt))
            self.assertEqual(s.ids[-1], 100_001)

    def test_train_false_dilewati(self):
        msgs = [dict(m) for m in PROBE]
        msgs[2]["train"] = False
        s = list(render_conversation(msgs, self.tok, self.fmt, source="x"))
        self.assertEqual(len(s), 1)
        self.assertEqual(s[0].source, "x#1")

    def test_data_tidak_valid_ditolak(self):
        bad = {
            "role tool": [{"role": "user", "content": "a"}, {"role": "tool", "content": "{}"}],
            "asisten duluan": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}],
            "jawaban kosong": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "  "}],
            "tanpa asisten": [{"role": "user", "content": "a"}],
            "system di tengah": [{"role": "user", "content": "a"}, {"role": "system", "content": "s"},
                                 {"role": "assistant", "content": "b"}],
            "content bukan str": [{"role": "user", "content": None}, {"role": "assistant", "content": "b"}],
            "kosong": [],
        }
        for name, msgs in bad.items():
            with self.subTest(name), self.assertRaises(DataError):
                list(render_conversation(msgs, self.tok, self.fmt, source="x"))

    def test_max_len(self):
        with self.assertRaisesRegex(DataError, "max_len"):
            list(render_conversation(PROBE, self.tok, self.fmt, source="x", max_len=20))

    def _jsonl(self, rows):
        f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
        for r in rows:
            f.write((r if isinstance(r, str) else json.dumps(r)) + "\n")
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def test_dataset_dan_hash(self):
        p = self._jsonl([{"messages": PROBE}, "", {"messages": PROBE[1:3]}])
        ds = load_dataset(p, self.tok, self.fmt)
        self.assertEqual(len(ds.samples), 3)
        self.assertEqual(ds.n_tokens, sum(len(s.ids) for s in ds.samples))
        h = ds.token_hash()
        self.assertEqual(h, load_dataset(p, self.tok, self.fmt).token_hash())          # deterministik
        p2 = self._jsonl([{"messages": PROBE[1:3]}, {"messages": PROBE}])
        self.assertNotEqual(h, load_dataset(p2, self.tok, self.fmt).token_hash())      # urutan berpengaruh
        msgs = [dict(m) for m in PROBE]
        msgs[4]["content"] += "."
        p3 = self._jsonl([{"messages": msgs}, {"messages": PROBE[1:3]}])
        self.assertNotEqual(h, load_dataset(p3, self.tok, self.fmt).token_hash())      # isi berpengaruh

    def test_hash_peka_batas_prompt(self):
        # Token sama, batas loss beda → hash wajib beda (mask adalah bagian dari apa yang dilatih).
        from bihaba_trainer.data import Dataset, Sample
        a = Dataset((Sample((1, 2, 3), 1, "a"),), "qwen35")
        b = Dataset((Sample((1, 2, 3), 2, "a"),), "qwen35")
        c = Dataset((Sample((1, 2, 3), 1, "a"),), "chatml")
        self.assertEqual(len({a.token_hash(), b.token_hash(), c.token_hash()}), 3)

    def test_error_menyebut_baris(self):
        p = self._jsonl([{"messages": PROBE}, "{rusak", {"messages": PROBE}])
        with self.assertRaisesRegex(DataError, r":2: JSON tidak valid"):
            load_dataset(p, self.tok, self.fmt)
        p = self._jsonl([{"messages": PROBE}, {"messages": [{"role": "tool", "content": "x"}]}])
        with self.assertRaisesRegex(DataError, r":2: .*tool"):
            load_dataset(p, self.tok, self.fmt)


class TestServeLink(unittest.TestCase):
    def test_dir_salah_ditolak_jelas(self):
        old = os.environ.get("BIHABA_SERVE_DIR")
        os.environ["BIHABA_SERVE_DIR"] = "/tidak/ada"
        try:
            with self.assertRaisesRegex(serve_link.ServeLinkError, "BIHABA_SERVE_DIR"):
                serve_link.serve_python_dir()
        finally:
            if old is None:
                os.environ.pop("BIHABA_SERVE_DIR")
            else:
                os.environ["BIHABA_SERVE_DIR"] = old

    def test_git_state_bukan_repo(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(serve_link.git_state(d))


class TestManifest(unittest.TestCase):
    def test_config_hash_tidak_peduli_urutan_kunci(self):
        self.assertEqual(config_hash({"a": 1, "b": {"c": 2, "d": 3}}), config_hash({"b": {"d": 3, "c": 2}, "a": 1}))
        self.assertNotEqual(config_hash({"a": 1}), config_hash({"a": 2}))

    def test_tulis_atomik_dan_isi(self):
        with tempfile.TemporaryDirectory() as d:
            m = build_manifest(seed=7, config={"lr": 1e-4}, data_hash="ab", n_samples=3, n_tokens=99,
                               serve_git={"commit": "x", "dirty": False}, trainer_git=None)
            p = Path(d) / "run" / "manifest.json"
            write_json_atomic(p, m)
            back = json.loads(p.read_text())
            self.assertEqual(back["seed"], 7)
            self.assertEqual(back["config_sha256"], config_hash({"lr": 1e-4}))
            self.assertEqual(os.listdir(p.parent), ["manifest.json"])     # tidak ada sisa file .tmp
            self.assertEqual(len(sha256_file(p)), 64)

    def test_tulis_gagal_tidak_merusak_file_lama(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            write_json_atomic(p, {"v": 1})
            with self.assertRaises(TypeError):
                write_json_atomic(p, {"v": object()})                    # tidak bisa diserialisasi
            self.assertEqual(json.loads(p.read_text()), {"v": 1})
            self.assertEqual(os.listdir(d), ["m.json"])


VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100000.
Pages active:                             900000.
Pages inactive:                           200000.
Pages speculative:                         50000.
Pages throttled:                               0.
Pages wired down:                         400000.
Pages purgeable:                           10000.
"""
IOREG = '''+-o AGXAcceleratorG13X  <class AGXAcceleratorG13X>
    | "PerformanceStatistics" = {"In use system memory"=123,"Device Utilization %"=37,"Renderer Utilization %"=35}
'''
PS = """  101 /Users/m/.local/share/bihaba-serve/bihaba-qwen35 /Users/m/models/B --daemon
  202 python3 -m bihaba_serve.cli serve --port 8090
  303 /usr/bin/vim bihaba-qwen35.txt
  404 /Applications/Foo.app/Contents/MacOS/Foo
  505 /Users/m/bihaba-next/build/bihaba-transformer /m --daemon
"""


class TestGuard(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(guard.parse_vm_stat(VM_STAT), (100000 + 200000 + 50000 + 10000) * 16384)
        self.assertEqual(guard.parse_gpu_util(IOREG), 37)
        self.assertIsNone(guard.parse_gpu_util("tidak ada"))
        procs = guard.parse_engine_procs(PS, self_pid=505)
        self.assertEqual([p for p, _ in procs], [101, 202])               # vim & Foo bukan engine; diri sendiri dilewati
        with self.assertRaises(ValueError):
            guard.parse_vm_stat("format lain")

    def test_check(self):
        St = guard.Status
        self.assertEqual(guard.check(St(64, 40.0, 3, []), need_gb=30), [])
        self.assertEqual(len(guard.check(St(64, 20.0, 3, []), need_gb=30)), 1)
        self.assertEqual(len(guard.check(St(64, 40.0, 80, []), need_gb=30)), 1)
        self.assertEqual(len(guard.check(St(64, 40.0, None, [(1, "x")]), need_gb=30)), 1)
        self.assertEqual(len(guard.check(St(None, None, None, []), need_gb=30)), 1)  # tak terbaca = ditolak


class TestEngineClient(unittest.TestCase):
    def test_generate_dan_stats(self):
        with EngineClient(FAKE) as e:
            self.assertEqual(e.meta["version"], "v15-palsu")
            g = e.generate([1, 2, 3], max_tokens=5, seed=42)
            self.assertEqual(len(g.tokens), 5)
            self.assertEqual(g.stats["tokens"], 4)                      # engine melapor n_dec = token - 1
            self.assertEqual(g.stats["prompt_toks"], 3)

    def test_seed_deterministik_antar_proses(self):
        with EngineClient(FAKE) as a, EngineClient(FAKE) as b:
            a.generate([5, 5], max_tokens=3)                            # riwayat berbeda di a
            ta = a.generate([1, 2, 3], max_tokens=8, seed=9).tokens
            tb = b.generate([1, 2, 3], max_tokens=8, seed=9).tokens
            self.assertEqual(ta, tb)
            self.assertNotEqual(ta, b.generate([1, 2, 3], max_tokens=8, seed=10).tokens)

    def test_eos_menghentikan(self):
        with EngineClient(FAKE) as e:
            self.assertEqual(e.generate([7, 1], max_tokens=50, seed=1).tokens[-1], 999)
            self.assertEqual(len(e.generate([7, 1], max_tokens=50, seed=1).tokens), 2)

    def test_error_engine_lalu_lanjut(self):
        with EngineClient(FAKE) as e:
            with self.assertRaisesRegex(EngineError, "vocab"):
                e.generate([1, 5000], max_tokens=3)
            with self.assertRaisesRegex(EngineError, "max_seq"):
                e.generate([1] * 250, max_tokens=10)
            self.assertEqual(len(e.generate([1], max_tokens=2, seed=1).tokens), 2)   # protokol tetap sinkron
            self.assertEqual(e.clear_state()["cleared"], True)

    def test_validasi_sisi_klien(self):
        with EngineClient(FAKE) as e:
            for bad in ([], [1, -1], [1, "2"]):
                with self.subTest(bad), self.assertRaises(ValueError):
                    e.generate(bad, max_tokens=2)
            with self.assertRaises(ValueError):
                e.generate([1], max_tokens=0)
            with self.assertRaisesRegex(ValueError, "require"):
                e.generate([1], max_tokens=2, adapter="persona")       # field baru tanpa kemampuan → ditolak
            with self.assertRaisesRegex(EngineError, "adapter"):
                e.require("adapter")
            e.require("cancel")

    def test_engine_mati_di_tengah_request_tidak_menggantung(self):
        with EngineClient(FAKE + ["--mati-setelah", "2"]) as e:
            e.generate([1], max_tokens=4, seed=1)
            t0 = time.monotonic()
            with self.assertRaisesRegex(EngineError, "berhenti di tengah"):
                e.generate([1], max_tokens=10, seed=1)
            self.assertLess(time.monotonic() - t0, 6)
            with self.assertRaisesRegex(EngineError, "sudah berhenti"):
                e.generate([1], max_tokens=2)

    def test_gagal_siap(self):
        with self.assertRaisesRegex(EngineError, "gagal siap"):
            EngineClient(FAKE + ["--gagal-siap"])

    def test_konkurensi_request_diserialkan(self):
        # Dua thread berbagi satu klien: tanpa kunci, baris tok kedua request bisa tertukar. Diulang 5×.
        for _ in range(5):
            with EngineClient(FAKE) as e:
                expect = {s: e.generate([1, 2], max_tokens=30, seed=s).tokens for s in range(8)}
                got, errs = {}, []

                def kerja(s):
                    try:
                        got[s] = e.generate([1, 2], max_tokens=30, seed=s).tokens
                    except Exception as ex:  # noqa: BLE001
                        errs.append(ex)
                th = [threading.Thread(target=kerja, args=(s,)) for s in range(8)]
                for t in th:
                    t.start()
                for t in th:
                    t.join(10)
                self.assertEqual(errs, [])
                self.assertEqual(got, expect)


from bihaba_trainer import baseline, model_guard  # noqa: E402
from bihaba_trainer.eval import engine_backend, evaluate  # noqa: E402
from bihaba_trainer.tasks import json_extract as je  # noqa: E402


class TestModelGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.m = Path(self.tmp.name) / "model"
        (self.m / "sub").mkdir(parents=True)
        (self.m / "config.json").write_text("{}")
        (self.m / "model.safetensors").write_bytes(bytes(range(256)) * 64)
        (self.m / "sub" / "x.bin").write_bytes(b"abc")

    def test_utuh(self):
        fp = model_guard.fingerprint(self.m)
        self.assertEqual(len(fp["files"]), 3)
        model_guard.verify(self.m, fp)

    def test_satu_byte_berubah_ukuran_sama_ketahuan(self):
        # Mutasi yang ditangkap: implementasi yang hanya membandingkan ukuran/mtime akan lolos di sini.
        fp = model_guard.fingerprint(self.m)
        p = self.m / "model.safetensors"
        b = bytearray(p.read_bytes())
        b[1000] ^= 1
        st = p.stat()
        p.write_bytes(bytes(b))
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
        with self.assertRaisesRegex(model_guard.ModelGuardError, "berubah: model.safetensors"):
            model_guard.verify(self.m, fp)

    def test_file_baru_dan_hilang(self):
        fp = model_guard.fingerprint(self.m)
        (self.m / "adapter.safetensors").write_bytes(b"x")
        (self.m / "sub" / "x.bin").unlink()
        d = model_guard.diff(fp, model_guard.fingerprint(self.m))
        self.assertEqual(d, ["hilang: sub/x.bin", "baru: adapter.safetensors"])

    def test_keluaran_di_dalam_model_ditolak_termasuk_symlink(self):
        model_guard.assert_outside(self.m, Path(self.tmp.name) / "runs" / "a")
        for bad in (self.m, self.m / "adapters", self.m / "sub" / "z"):
            with self.subTest(str(bad)), self.assertRaises(model_guard.ModelGuardError):
                model_guard.assert_outside(self.m, bad)
        link = Path(self.tmp.name) / "tautan"
        link.symlink_to(self.m)
        with self.assertRaises(model_guard.ModelGuardError):
            model_guard.assert_outside(self.m, link / "adapter")

    def test_bukan_folder_model(self):
        with self.assertRaises(model_guard.ModelGuardError):
            model_guard.fingerprint(self.tmp.name)


class TestJsonExtract(unittest.TestCase):
    SIZES = {"train": 300, "valid": 20, "eval": 50}

    def test_deterministik_dan_tanpa_kebocoran(self):
        a, b = je.generate(7, self.SIZES), je.generate(7, self.SIZES)
        self.assertEqual(a, b)
        self.assertNotEqual(a["train"][:5], je.generate(8, self.SIZES)["train"][:5])
        texts = [r["messages"][1]["content"] for sp in a.values() for r in sp]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertEqual({k: len(v) for k, v in a.items()}, self.SIZES)

    def test_target_selalu_skor_penuh(self):
        for r in je.generate(3, self.SIZES)["eval"]:
            self.assertEqual(je.score(r["messages"][2]["content"], r["answer"]),
                             {"valid": True, "exact": True, "field_acc": 1.0})
            self.assertEqual(je.reward(r["messages"][2]["content"], r["answer"]), 1.0)

    def test_skor(self):
        ans = {"name": "Bob", "item": "socks", "qty": 3, "city": "Oslo"}
        cases = {
            '  {"name":"Bob","item":"socks","qty":3,"city":"Oslo"}\n': (True, True, 1.0),
            '{"name":"Bob","item":"socks","qty":"3","city":"Oslo"}': (True, False, 0.75),   # qty string
            '{"name":"Bob","item":"socks","qty":true,"city":"Oslo"}': (True, False, 0.75),  # bool bukan int
            '{"name":"Bob","item":"socks","qty":3,"city":"Oslo","x":1}': (True, False, 1.0),  # kunci lebih
            'Sure! {"name":"Bob"}': (False, False, 0.0),                                    # bukan JSON murni
            '["Bob"]': (False, False, 0.0),
            '': (False, False, 0.0),
        }
        for text, (v, e, f) in cases.items():
            with self.subTest(text):
                self.assertEqual(je.score(text, ans), {"valid": v, "exact": e, "field_acc": f})
        self.assertAlmostEqual(je.reward('{"name":"Bob"}', ans), 0.4)


@unittest.skipUnless(HAVE_SERVE, "bihaba_serve tidak ditemukan (set BIHABA_SERVE_DIR)")
class TestEval(unittest.TestCase):
    def setUp(self):
        self.tok = fake_tokenizer()
        self.rows = je.generate(5, {"eval": 6})["eval"]

    def test_jawaban_benar_skor_penuh_dan_prompt_dari_jalur_server(self):
        seen = []

        def gen(prompt_ids):
            seen.append(prompt_ids)
            r = self.rows[len(seen) - 1]
            return self.tok.encode_raw(r["messages"][2]["content"]) + [self.tok.token_id("<|im_end|>")]
        res = evaluate(self.rows, gen, self.tok, je.score)
        self.assertEqual((res.n, res.valid, res.exact, res.field_acc), (6, 1.0, 1.0, 1.0))
        for r, p in zip(self.rows, seen):
            self.assertEqual(p, self.tok.format_chat_with_prefix(r["messages"][:-1])[0])
            tail = self.tok.encode_raw("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            self.assertEqual(p[-len(tail):], tail)                      # diakhiri pembuka asisten + think kosong

    def test_jawaban_salah(self):
        res = evaluate(self.rows, lambda p: self.tok.encode_raw("Sure, here it is"), self.tok, je.score)
        self.assertEqual((res.valid, res.exact), (0.0, 0.0))

    def test_ujung_ke_ujung_dengan_engine_palsu(self):
        tok = fake_tokenizer()
        with EngineClient(FAKE) as e:
            # engine palsu hanya menerima id < 1000: petakan prompt ke rentang itu
            gen = engine_backend(e, max_tokens=8, seed=1)
            res = evaluate(self.rows, lambda p: gen([t % 999 for t in p][:200]), tok, je.score)
        self.assertEqual(res.n, 6)
        self.assertEqual(res.gen_tokens, 48)
        self.assertEqual(res.exact, 0.0)


LOG = """Loading pretrained model
Iter 1: Val loss 3.210, Val took 0.512s
Iter 10: Train loss 2.900, Learning Rate 1.000e-04, It/sec 4.100, Tokens/sec 900.000, Trained Tokens 2200, Peak mem 1.100 GB
Iter 20: Train loss 1.500, Learning Rate 1.000e-04, It/sec 5.000, Tokens/sec 1100.000, Trained Tokens 4400, Peak mem 1.300 GB
Iter 30: Train loss 0.700, Learning Rate 1.000e-04, It/sec 5.100, Tokens/sec 1200.000, Trained Tokens 6600, Peak mem 1.250 GB
Iter 30: Val loss 0.650, Val took 0.400s
"""


# Potongan log ASLI mlx-lm 0.32.2 dari Mac (2026-12-11), termasuk karakter kotak dan panah.
LOG_TABEL = """Loading pretrained model
Training
╭─ mlx_lm.lora ──────────────────────────────────────╮
│    batch · iters   8 · 300                          │
╰────────────────────────────────────────────────────╯
Trainable parameters: 1.183% (3.584M/302.831M)
  iter   train_loss     tok/s     tokens
     1    val 1.109    2.37s
    10    0.508 ▼      328      2.6k
    20    0.023 ▼      553      5.1k
    30    0.004 ▼      554      7.7k
    40    0.055 ▲      555     10.2k
   290    0.000 ▼      530     74.3k
   300    val 0.000    2.19s
   300    0.000 ▼      533     76.8k
  save  0000300_adapters.safetensors
train ██████████████████████████████ 100% ·   300/300
BIHABA_PEAK_GB=1.234
"""


class TestBaseline(unittest.TestCase):
    def test_parse_log_tabel_032(self):
        m = baseline.parse_log(LOG_TABEL)
        self.assertTrue(m["ok"])
        self.assertEqual(m["reports"], 6)
        self.assertEqual(m["iters_last"], 300)
        self.assertEqual(m["mlxlm_tok_per_s_median"], 553.0)            # median dari 530,533,553,554,555
        self.assertEqual(m["mlxlm_trained_tokens"], 76800.0)
        self.assertEqual((m["train_loss_first"], m["train_loss_last"]), (0.508, 0.0))
        self.assertEqual((m["val_loss_first"], m["val_loss_last"]), (1.109, 0.0))
        self.assertEqual(m["peak_mem_gb"], 1.234)

    def test_peak_wrapper(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "modsasaran.py").write_text("import sys\nprint('argv', sys.argv[1:])\nsys.exit(3)\n")
            env = dict(os.environ, PYTHONPATH=f"{d}{os.pathsep}{ROOT}")
            r = subprocess.run([sys.executable, "-m", "bihaba_trainer._peak", "modsasaran", "--a", "1"],
                               capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 3)                                 # kode keluar modul sasaran diteruskan
        self.assertIn("argv ['--a', '1']", r.stdout)
        self.assertRegex(r.stdout, r"BIHABA_PEAK_GB(_ERROR)?=")          # tanpa mlx: error dilaporkan, bukan crash

    def test_parse_log(self):
        m = baseline.parse_log(LOG)
        self.assertTrue(m["ok"])
        self.assertEqual(m["reports"], 3)
        self.assertEqual(m["mlxlm_tok_per_s_median"], 1150.0)            # laporan pertama (pemanasan) dibuang
        self.assertEqual(m["peak_mem_gb"], 1.3)
        self.assertEqual((m["train_loss_first"], m["train_loss_last"]), (2.9, 0.7))
        self.assertEqual((m["val_loss_first"], m["val_loss_last"]), (3.21, 0.65))
        self.assertEqual(baseline.parse_log("Traceback ..."), {"ok": False})

    def test_prepare_data_hanya_messages(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "src", Path(d) / "dst"
            src.mkdir()
            sp = je.generate(1, {"train": 5, "valid": 2})
            for k, rows in sp.items():
                (src / f"{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(baseline.prepare_data(src, dst), {"train": 5, "valid": 2})
            first = json.loads((dst / "train.jsonl").read_text().splitlines()[0])
            self.assertEqual(list(first), ["messages"])

    def test_perintah(self):
        cmd = baseline.mlx_lm_command(model="/m", data=Path("/r/data"), adapter=Path("/r/adapter"), iters=50,
                                      batch_size=4, lr=1e-4, num_layers=-1, seed=9, max_seq=512)
        self.assertIn("--mask-prompt", cmd)
        self.assertEqual(cmd[cmd.index("--adapter-path") + 1], "/r/adapter")
        self.assertEqual(cmd[cmd.index("--seed") + 1], "9")


@unittest.skipUnless(HAVE_SERVE, "bihaba_serve tidak ditemukan (set BIHABA_SERVE_DIR)")
class TestCliEvalPengaman(unittest.TestCase):
    def _run(self, args):
        from bihaba_trainer.cli import main
        buf = __import__("io").StringIO()
        old, sys.stdout = sys.stdout, buf
        try:
            return main(args), buf.getvalue()
        finally:
            sys.stdout = old

    def test_adapter_tidak_ada_dan_out_di_luar(self):
        with tempfile.TemporaryDirectory() as d:
            rc, out = self._run(["eval", "--model", d, "--data", "x.jsonl", "--backend", "mlx", "--adapter", "/adapter"])
            self.assertEqual(rc, 1)
            self.assertIn("adapter tidak ditemukan", out)
            rc, out = self._run(["eval", "--model", d, "--data", "x.jsonl", "--out", "/eval"])
            self.assertEqual(rc, 1)
            self.assertIn("di luar folder kerja", out)


import struct as _struct  # noqa: E402

from bihaba_trainer import card as card_mod, safetensors_io  # noqa: E402

try:
    from bihaba_serve import cards as SC  # noqa: E402
    HAVE_CARDS = True
except ImportError:
    HAVE_CARDS = False


def _f32(shape, base):
    n = 1
    for d in shape:
        n *= d
    return _struct.pack(f"<{n}f", *[(base + i) * 0.001 for i in range(n)])


def make_base(d: Path, tag: bytes = b"w") -> Path:
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 2,
                                               "quantization": {"bits": 4, "group_size": 64}}))
    safetensors_io.write(d / "model.safetensors", {"x": ("U8", [len(tag)], tag)}, {})
    return d


def make_mlx_adapter(d: Path, scale=20.0, rank=4) -> Path:
    d.mkdir(parents=True)
    t = {}
    for layer in (0, 1):
        for mod, din, dout in (("self_attn.q_proj", 16, 16), ("self_attn.v_proj", 16, 8), ("mlp.down_proj", 32, 16)):
            pfx = f"model.layers.{layer}.{mod}"
            t[pfx + ".lora_a"] = ("F32", [din, rank], _f32([din, rank], layer * 100))
            t[pfx + ".lora_b"] = ("F32", [rank, dout], _f32([rank, dout], layer * 100 + 7))
    safetensors_io.write(d / "adapters.safetensors", t, {})
    (d / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora",
                                                       "lora_parameters": {"rank": rank, "scale": scale, "dropout": 0.0}}))
    return d


@unittest.skipUnless(HAVE_SERVE and HAVE_CARDS, "bihaba_serve dengan cards.py (>= d06119c) tidak ditemukan")
class TestKartu(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name)
        old = os.environ.get("BIHABA_CACHE_DIR")
        os.environ["BIHABA_CACHE_DIR"] = str(self.t / "cache")
        self.addCleanup(lambda: os.environ.__setitem__("BIHABA_CACHE_DIR", old) if old is not None
                        else os.environ.pop("BIHABA_CACHE_DIR", None))
        self.base = make_base(self.t / "base")
        self.adapter = make_mlx_adapter(self.t / "run" / "adapter")

    def test_safetensors_roundtrip_dan_perataan(self):
        p = self.t / "x.safetensors"
        safetensors_io.write(p, {"b": ("F32", [2], _f32([2], 1)), "a": ("U8", [3], b"abc")}, {"k": "v"})
        n = _struct.unpack("<Q", p.read_bytes()[:8])[0]
        self.assertEqual(n % 8, 0)
        meta, t = safetensors_io.read(p)
        self.assertEqual(meta, {"k": "v"})
        self.assertEqual(t["a"], ("U8", [3], b"abc"))
        self.assertEqual(SC.st_header(p)["a"]["data_offsets"], [0, 3])        # dibaca juga oleh pembaca server

    def test_ekspor_diterima_pembaca_server_dan_setara(self):
        out = card_mod.export_mlx_adapter(self.adapter, self.base, domain="json-extract", out_dir=self.t / "run" / "card")
        c = SC.load_card(out, "json-extract")
        src = SC.load_card(self.adapter, "x")
        self.assertEqual((c.kind, c.rank, c.scale, len(c.modules)), ("native", 4, 20.0, 6))
        self.assertEqual(sorted(c.modules), sorted(src.modules))
        self.assertEqual(c.base_hash, SC.base_hash(self.base))
        self.assertEqual(c.meta["format"], "bihaba-card/1")
        self.assertEqual(c.meta["base_bits"], 4)
        _, a = safetensors_io.read(self.adapter / "adapters.safetensors")
        _, b = safetensors_io.read(out)
        for k, v in a.items():                                                # tensor disalin byte-per-byte
            nk = k.replace(".lora_a", ".a").replace(".lora_b", ".b")
            self.assertEqual(b[nk], v)
        warns = SC.check_card_for_base(c, self.base)                          # tidak melempar: base sama
        self.assertTrue(any("4-bit" in w for w in warns))                    # base 4-bit tetap diperingatkan server

    def test_kartu_ditolak_di_base_lain(self):
        out = card_mod.export_mlx_adapter(self.adapter, self.base, domain="j", out_dir=self.t / "card")
        other = make_base(self.t / "base2", tag=b"lain")
        with self.assertRaisesRegex(SC.CardError, "ditolak"):
            SC.check_card_for_base(SC.load_card(out), other)

    def test_keluaran_di_dalam_base_dan_domain_aneh_ditolak(self):
        with self.assertRaises(model_guard.ModelGuardError):
            card_mod.export_mlx_adapter(self.adapter, self.base, domain="j", out_dir=self.base / "kartu")
        with self.assertRaises(card_mod.CardExportError):
            card_mod.export_mlx_adapter(self.adapter, self.base, domain="../x", out_dir=self.t / "card")

    def test_tanpa_scale_ditolak(self):
        cfg = json.loads((self.adapter / "adapter_config.json").read_text())
        del cfg["lora_parameters"]["scale"]
        (self.adapter / "adapter_config.json").write_text(json.dumps(cfg))
        with self.assertRaisesRegex(card_mod.CardExportError, "scale"):
            card_mod.export_mlx_adapter(self.adapter, self.base, domain="j", out_dir=self.t / "card")

    def test_cli_kartu(self):
        from bihaba_trainer.cli import main
        buf = __import__("io").StringIO()
        old, sys.stdout = sys.stdout, buf
        try:
            rc = main(["kartu", "--adapter", str(self.adapter), "--base", str(self.base), "--domain", "json-extract"])
        finally:
            sys.stdout = old
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertTrue((self.t / "run" / "card" / "json-extract.safetensors").is_file())
        self.assertIn("rank 4, scale 20", buf.getvalue())

    def test_engine_command_kartu(self):
        from unittest import mock
        import bihaba_serve.daemon as D
        fake_bin = self.t / "bihaba-transformer"
        with mock.patch.object(D, "find_engine_binary", return_value=fake_bin):
            cmd, env = serve_link.engine_command(self.base, cards=[("uji", "/r/a.safetensors", 20.0),
                                                                    ("kode", "/r/kode.safetensors", None)])
            self.assertEqual(cmd[0], str(fake_bin))
            i = [j for j, x in enumerate(cmd) if x == "--card"]
            self.assertEqual([cmd[j + 1] for j in i], ["uji=/r/a.safetensors,20.0", "kode=/r/kode.safetensors"])
            self.assertEqual(env["BIHABA_SHADER_DIR"], str(self.t.resolve()))   # macOS: /var → /private/var
            for bad in [("a=b", "/r/x", None), ("uji", "/r/a,b.safetensors", None)]:
                with self.subTest(bad), self.assertRaises(serve_link.ServeLinkError):
                    serve_link.engine_command(self.base, cards=[bad])


class TestKartuEngineClient(unittest.TestCase):
    def test_probe_menolak_engine_yang_mengabaikan_kartu(self):
        # Engine palsu TANPA --kartu meniru qwen35: field cards diabaikan diam-diam → probe wajib gagal.
        with EngineClient(FAKE + ["--card", "uji=/x"], cards=["uji"]) as e:
            with self.assertRaisesRegex(EngineError, "MENGABAIKAN"):
                e.probe_cards()
            with self.assertRaisesRegex(EngineError, "belum terbukti"):
                e.generate([1, 2], max_tokens=3, seed=1, cards={"uji": 1.0})

    def test_kartu_mengubah_keluaran_dan_nama_asing_ditolak(self):
        with EngineClient(FAKE + ["--kartu", "--card", "uji=/x"], cards=["uji"]) as e:
            e.probe_cards()
            base = e.generate([1, 2], max_tokens=6, seed=1).tokens
            pakai = e.generate([1, 2], max_tokens=6, seed=1, cards={"uji": 1.0}).tokens
            self.assertNotEqual(base, pakai)
            self.assertEqual(base, e.generate([1, 2], max_tokens=6, seed=1).tokens)   # kartu tidak terbawa
            with self.assertRaisesRegex(ValueError, "tidak dimuat"):
                e.generate([1, 2], max_tokens=3, cards={"lain": 1.0})

    def test_eval_engine_dengan_kartu(self):
        tok = fake_tokenizer() if HAVE_SERVE else None
        if tok is None:
            self.skipTest("bihaba_serve tidak ada")
        rows = je.generate(5, {"eval": 4})["eval"]
        with EngineClient(FAKE + ["--kartu", "--card", "uji=/x"], cards=["uji"]) as e:
            e.probe_cards()
            g0 = engine_backend(e, max_tokens=5, seed=1)
            g1 = engine_backend(e, max_tokens=5, seed=1, cards={"uji": 1.0})
            r0 = evaluate(rows, lambda p: g0([t % 999 for t in p][:200]), tok, je.score)
            r1 = evaluate(rows, lambda p: g1([t % 999 for t in p][:200]), tok, je.score)
        self.assertNotEqual([r["output"] for r in r0.rows], [r["output"] for r in r1.rows])


from bihaba_trainer import bench_rollout as br  # noqa: E402


class TestBenchRollout(unittest.TestCase):
    def test_ronde_berselang_seling_dan_median(self):
        calls, t = [], [0.0]
        def mk(name, dt, ntok):
            def run(prompts, group, seed):
                calls.append((name, seed))
                t[0] += dt
                return ntok
            return run
        res = br.run_rounds({"a": mk("a", 1.0, 100), "b": mk("b", 2.0, 100)}, [[1]], 2, rounds=3, seed=10,
                            pause_s=1.0, sleep=lambda s: None, clock=lambda: t[0])
        self.assertEqual(calls, [("a", 10), ("b", 10), ("b", 11), ("a", 11), ("a", 12), ("b", 12)])  # urutan dibalik
        self.assertEqual(res["a"]["median_tok_per_s"], 100.0)
        self.assertEqual(res["b"]["median_tok_per_s"], 50.0)

    def test_engine_backend_g_sampel_berbeda_dan_deterministik(self):
        with EngineClient(FAKE + ["--kartu", "--card", "uji=/x"], cards=["uji"]) as e:
            e.probe_cards()
            run = br.engine_backend(e, max_tokens=5, temperature=1.0, cards={"uji": 1.0})
            self.assertEqual(run([[1, 2], [3]], 4, 7), 2 * 4 * 5)
            # EOS tidak dihitung: prompt diawali 7 → engine palsu memancarkan EOS (999) di token ke-2
            run_eos = br.engine_backend(e, max_tokens=50, temperature=1.0, cards=None, eos_ids={999})
            self.assertEqual(run_eos([[7, 1]], 3, 7), 3 * 1)
            seen = []
            orig = e.generate
            e.generate = lambda *a, **k: (seen.append(k["seed"]), orig(*a, **k))[1]
            run([[1, 2]], 4, 7)
            self.assertEqual(len(set(seen)), 4)                                 # tiap sampel seed berbeda

    def test_engine_backend_mematikan_pemotongan_sampling(self):
        class Rekam:
            def __init__(self):
                self.kw = None
            def generate(self, p, **kw):
                self.kw = kw
                from bihaba_trainer.rollout import Generation
                return Generation(tokens=[1, 2])
        c = Rekam()
        br.engine_backend(c, max_tokens=4, temperature=1.0, cards=None)([[1]], 1, 0)
        self.assertEqual({k: c.kw[k] for k in ("temperature", "top_p", "top_k", "min_p")},
                         {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0})


class TestCekSampling(unittest.TestCase):
    def test_distinct_dan_engine_palsu(self):
        from bihaba_trainer import cek_sampling as cs
        self.assertEqual(cs.distinct([[1, 2], [1, 2], [1, 3]]), 2)
        with EngineClient(FAKE) as e:
            out = cs.engine_samples(e, [1, 2], 6, temperature=1.0, seed=5, max_tokens=4, cards=None)
            self.assertEqual(cs.distinct(out), 6)                     # engine palsu: seed beda → keluaran beda
            again = cs.engine_samples(e, [1, 2], 6, temperature=1.0, seed=5, max_tokens=4, cards=None)
            self.assertEqual(out, again)                              # seed sama → identik


from bihaba_trainer.tasks import json_extract_v2 as je2  # noqa: E402


class TestJsonExtractV2(unittest.TestCase):
    SIZES = {"train": 400, "valid": 20, "eval": 100}

    def setUp(self):
        self.sp = je2.generate(11, self.SIZES)

    def test_deterministik_tanpa_kebocoran(self):
        self.assertEqual(self.sp, je2.generate(11, self.SIZES))
        texts = [r["messages"][1]["content"] for v in self.sp.values() for r in v]
        self.assertEqual(len(texts), len(set(texts)))

    def test_target_skor_penuh(self):
        for r in self.sp["eval"]:
            self.assertEqual(je2.score(r["messages"][2]["content"], r["answer"]),
                             {"valid": True, "exact": True, "field_acc": 1.0, "items_f1": 1.0})
            self.assertAlmostEqual(je2.reward(r["messages"][2]["content"], r["answer"]), 1.0)

    def test_tantangan_benar_benar_ada(self):
        rows = self.sp["train"]
        kor = [r for r in rows if "instead of" in r["messages"][1]["content"]]
        self.assertGreater(len(kor), 80)                                  # ±35% berisi koreksi
        for r in kor:
            t = r["messages"][1]["content"]
            new_s, old_s = t.split("Actually, make the ")[1].split(" instead of ")
            self.assertNotEqual(new_s.rsplit(" ", 1)[1], old_s.rstrip("."))  # qty baru ≠ qty lama
        multi = sum(len(r["answer"]["items"]) > 1 for r in rows)
        self.assertGreater(multi, 200)
        for r in rows:                                                    # item pengecoh tidak pernah di jawaban
            t = r["messages"][1]["content"]
            if "don't send the " in t:
                decoy = t.split("don't send the ")[1].split(",")[0]
                self.assertNotIn(decoy, [x["item"] for x in r["answer"]["items"]])
        self.assertTrue(0.2 < sum(r["answer"]["express"] for r in rows) / len(rows) < 0.6)

    def test_skor(self):
        ans = {"name": "Bob", "city": "Oslo", "items": [{"item": "socks", "qty": 3}, {"item": "scarf", "qty": 1}],
               "express": True}
        J = lambda **kw: json.dumps({**ans, **kw})
        self.assertEqual(je2.score(J(), ans)["exact"], True)
        swapped = je2.score(J(items=ans["items"][::-1]), ans)              # urutan salah: tidak exact, F1 penuh
        self.assertEqual((swapped["exact"], swapped["items_f1"]), (False, 1.0))
        half = je2.score(J(items=ans["items"][:1]), ans)                    # satu item hilang
        self.assertAlmostEqual(half["items_f1"], 2 / 3)
        self.assertEqual(je2.score(J(items=[{"item": "socks", "qty": "3"}]), ans)["items_f1"], 0.0)  # qty string
        self.assertEqual(je2.score(J(express="true"), ans)["exact"], False)
        self.assertAlmostEqual(je2.score(J(express="true"), ans)["field_acc"], 0.75)
        self.assertEqual(je2.score("Sure: {}", ans)["valid"], False)
        self.assertEqual(je2.score(J(extra=1), ans)["exact"], False)
        self.assertAlmostEqual(je2.reward("x", ans), 0.0)

    def test_eval_memakai_skor_v2(self):
        if not HAVE_SERVE:
            self.skipTest("bihaba_serve tidak ada")
        from bihaba_trainer.tasks import TASKS
        tok = fake_tokenizer()
        rows = self.sp["eval"][:5]
        scorer = TASKS[rows[0]["task"]].score
        res = evaluate(rows, lambda p: tok.encode_raw(rows[0]["messages"][2]["content"]), tok, scorer)
        self.assertEqual(res.n, 5)
        self.assertIn("items_f1", res.rows[0])


class TestCliBuatData(unittest.TestCase):
    def test_deterministik_lintas_run(self):
        from bihaba_trainer.cli import main
        with tempfile.TemporaryDirectory() as d:
            metas = []
            for sub in ("a", "b"):
                out = Path(d) / sub
                with open(os.devnull, "w") as dn:
                    old, sys.stdout = sys.stdout, dn
                    try:
                        self.assertEqual(main(["buat-data", "--seed", "5", "--n-train", "50", "--n-valid", "5",
                                               "--n-eval", "10", "--out", str(out)]), 0)
                    finally:
                        sys.stdout = old
                metas.append(json.loads((out / "meta.json").read_text()))
            self.assertEqual(metas[0], metas[1])
            self.assertEqual(set(metas[0]), {"task", "seed", "sizes", "train_sha256", "valid_sha256", "eval_sha256"})


if __name__ == "__main__":
    unittest.main()
