# bihaba-trainer

Pelatih LoRA/RL lokal di Apple Silicon di atas engine [bihaba-serve](https://github.com/boybarley/bihaba-serve).
Prinsipnya: **yang dilatih = yang dilayani**. Template chat dan tokenizer diambil dari bihaba_serve yang sama dengan
yang menyajikan model. Rollout dan eval berjalan di engine bihaba yang sebenarnya. Unggul berarti angka
(`bench/ambang.toml`), bukan klaim.

Status: **0.1.0.dev4**. Keluaran resmi trainer = **kartu Bihaba Modular `bihaba-card/1`** (kontrak = pembaca
`bihaba_serve/cards.py`, butuh bihaba-serve ≥ `d06119c`). Adapter mlx-lm diekspor apa adanya (y = Wx + scale·α·xAB),
`base_hash` diambil dari base yang dipakai saat latih, dan setiap kartu divalidasi ulang dengan pembaca server.

Riwayat: 0.1.0.dev2. Sudah ada: data → token identik dengan jalur server, manifest run, klien protokol engine,
pengaman memori/GPU, sidik jari model, tugas sintetis `json-extract`, eval (engine/mlx), dan baseline tahap 0
(`mlx_lm.lora`). Belum ada: loop latih sendiri, adapter di engine.

## Tahap 0 (model awal: MNN-Pocket-0.3B)

```zsh
M=$HOME/models/MNN-Pocket-0.3B-MLX-4bit
.venv/bin/bihaba-train buat-data --seed 1234 --out data/json-extract
.venv/bin/bihaba-train eval --model $M --data data/json-extract/eval.jsonl --backend engine --out runs/eval-dasar-engine
.venv/bin/bihaba-train eval --model $M --data data/json-extract/eval.jsonl --backend mlx --out runs/eval-dasar-mlx
.venv/bin/bihaba-train baseline --model $M --data data/json-extract        # menolak kalau GPU sibuk; --paksa = uji kebenaran saja
R=$(ls -td runs/baseline-* | head -1)
.venv/bin/bihaba-train kartu --adapter $R/adapter --base $M --domain json-extract       # → $R/card/json-extract.safetensors
.venv/bin/bihaba-train eval --model $M --data data/json-extract/eval.jsonl --backend engine --adapter $R/card/json-extract.safetensors
```

Eval engine dengan kartu didahului **probe**: request 1 token dengan nama kartu fiktif harus ditolak engine. Engine yang
mengabaikan field `cards` (mis. qwen35 saat ini) membuat eval berhenti, bukan diam-diam memakai model dasar.

## Pasang (Mac)

```zsh
cd ~/bihaba-trainer && make venv && make test && make cek
```

- Venv sendiri (`uv`, Python ≥ 3.12, mlx dipin). Python sistem dan `~/mlx-env` tidak disentuh.
- `BIHABA_SERVE_DIR` menunjuk ke folder `python` bihaba_serve (default `~/bihaba-next/python`).
- `make cek` tidak memakai GPU: model dimuat di mlx-lm secara lazy, bobotnya tidak dimaterialisasi.

## Struktur

| Path | Isi |
|---|---|
| `bihaba_trainer/serve_link.py` | satu-satunya titik impor bihaba_serve (template, tokenizer, binary engine) |
| `bihaba_trainer/data/` | JSONL → sampel `prompt + jawaban + <|im_end|>`, loss hanya di jawaban, hash token |
| `bihaba_trainer/rollout/` | klien daemon NDJSON; field baru wajib diiklankan engine (`require`) |
| `bihaba_trainer/guard.py` | menolak mulai kalau memori kurang, GPU sibuk, atau ada proses bihaba lain |
| `bihaba_trainer/manifest.py` | seed, hash data-token, config, commit kode, versi paket |
| `bihaba_trainer/model_guard.py` | sha256 semua file model sebelum/sesudah run; keluaran di dalam folder model ditolak |
| `bihaba_trainer/tasks/json_extract.py` | data sintetis dari seed + skor ketat (JSON murni, tipe dicek) |
| `bihaba_trainer/eval/` | eval greedy, prompt dari jalur server, backend engine atau mlx-lm (+adapter) |
| `bihaba_trainer/baseline.py` | tahap 0: `mlx_lm.lora`, metrik + manifest + verifikasi model utuh |
| `bihaba_trainer/card.py` | ekspor adapter mlx-lm → `bihaba-card/1`, divalidasi `cards.load_card` + `check_card_for_base` server |
| `bihaba_trainer/safetensors_io.py` | baca/tulis safetensors dengan stdlib (salin tensor byte-per-byte, tulis atomik) |
| `bench/ambang.toml` | ambang "unggul", ditulis sebelum diukur |
| `tests/` | tes offline + engine palsu yang meniru protokol v15 |

## Format data

Satu percakapan per baris: `{"messages":[{"role":"system|user|assistant","content":"..."}]}`.
Setiap giliran asisten menjadi satu sampel. Tambahkan `"train": false` di pesan asisten untuk melewatinya.
