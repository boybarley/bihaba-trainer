# bihaba-trainer

Pelatih LoRA/RL lokal di Apple Silicon di atas engine [bihaba-serve](https://github.com/boybarley/bihaba-serve).
Prinsipnya: **yang dilatih = yang dilayani**. Template chat dan tokenizer diambil dari bihaba_serve yang sama dengan
yang menyajikan model. Rollout dan eval berjalan di engine bihaba yang sebenarnya. Unggul berarti angka
(`bench/ambang.toml`), bukan klaim.

Status: **0.1.0.dev1, kerangka**. Sudah ada: data → token identik dengan jalur server, manifest run, klien protokol
engine, dan pengaman memori/GPU. Belum ada: loop latih, adapter di engine.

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
| `bench/ambang.toml` | ambang "unggul", ditulis sebelum diukur |
| `tests/` | tes offline + engine palsu yang meniru protokol v15 |

## Format data

Satu percakapan per baris: `{"messages":[{"role":"system|user|assistant","content":"..."}]}`.
Setiap giliran asisten menjadi satu sampel. Tambahkan `"train": false` di pesan asisten untuk melewatinya.
