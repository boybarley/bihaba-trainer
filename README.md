<div align="center">

# bihaba-trainer

**Local LoRA training on Apple Silicon, served by bihaba-serve with identical outputs.**

*Server-identical tokenization · `bihaba-card/1` export · base fingerprinting · measured, not claimed*

<p>
  <img src="https://img.shields.io/badge/version-0.1.0.dev9-111111?style=flat-square" alt="Version">
  <img src="https://img.shields.io/badge/platform-Apple_Silicon_(MLX)-111111?style=flat-square&logo=apple" alt="Apple Silicon">
  <a href="https://github.com/boybarley/bihaba-serve"><img src="https://img.shields.io/badge/serves_with-bihaba--serve-111111?style=flat-square" alt="bihaba-serve"></a>
  <a href="https://bihaba.id/"><img src="https://img.shields.io/badge/ecosystem-bihaba.id-111111?style=flat-square" alt="bihaba.id"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-111111?style=flat-square" alt="License"></a>
</p>

</div>

---

**bihaba-trainer** is the training side of the **bihaba** ecosystem by **Boy Barley** from **Bihaba — Team Pasai Aceh**.
It trains LoRA adapters locally with MLX and exports them as **Bihaba Modular cards** (`bihaba-card/1`), which the
native [bihaba-serve](https://github.com/boybarley/bihaba-serve) engine loads at runtime.

The guiding rule is **what you train is what you serve**:

- Training data is tokenized with bihaba-serve's own chat template and tokenizer, not a separate reimplementation.
- Adapters are trained on top of the exact base that is served, including 4-bit bases. The card records that base's
  `base_hash`, and the server rejects the card on any other base.
- Every exported card is re-read with the server's own card reader before it is accepted.
- Every claim about being better comes with a threshold written down **before** the measurement
  ([`bench/ambang.toml`](bench/ambang.toml)).

> **Status: early development (0.1.0.dev9).** The end-to-end path (data → LoRA → card → served) is proven on a
> 0.3B model. The project's own GRPO loop is next. Command names are in Indonesian, like the scripts in bihaba-serve.

## Results (Apple M1 Max, 64 GB)

All runs: `MNN-Pocket-0.3B-MLX-4bit` base, synthetic `json-extract` task (seed 1234; 2,000 train / 100 valid / 200
held-out eval rows), greedy evaluation with a fixed seed. "Valid" runs were taken with the GPU otherwise idle, which
the tools check before running.

### Train once, serve identically

| Path | valid | exact | field accuracy |
|---|---|---|---|
| Base model, bihaba engine | 99.5% | 32.0% | 71.6% |
| Base model, mlx-lm | 99.5% | 32.5% | 71.9% |
| + LoRA (`mlx_lm.lora`, 300 iters), mlx-lm | 100% | 100% | 100% |
| **+ the same LoRA exported as a card, bihaba engine** | **100%** | **100%** | **100%** |

The card served by bihaba produced **200 of 200 outputs identical** to mlx-lm running the original adapter. The
threshold set in advance was a difference of at most 2 points (exact) and 1 point (field accuracy).

### Baseline training speed (`mlx_lm.lora`, rank 8, all 28 layers, batch 8)

| Metric | Value |
|---|---|
| Wall time, 300 iterations | 152.9 s |
| Samples per second (wall clock, measured by the trainer) | **15.7** |
| mlx-lm's own `tok/s` report (median) | ~553 |

mlx-lm's `tok/s` with `--mask-prompt` appears to count only target tokens: 76.8k tokens over 2,400 samples is about 32
per sample, while a sample is about 110 tokens. Training speed is therefore compared in **samples per second**,
measured the same way for every tool.

### Where should RL rollouts run? Measured, then decided

GRPO needs G samples per prompt. We compared bihaba (engine + card, samples generated one after another) with
mlx-lm `batch_generate` (G sequences at once, same adapter). The setup: 16 prompts × G = 8 × 64 tokens, temperature
1, 3 alternating rounds.

| Backend | tok/s (median) |
|---|---|
| bihaba engine + card, sequential | 157.9 |
| **mlx-lm `batch_generate` + adapter** | **359.8** |
| Ratio | **0.44×** |

The decision thresholds were written before the run: at 1.6× or more, build RL features into the engine; below 1.0×,
run rollouts in MLX. **Rollouts therefore run in MLX**, and the engine is used for evaluation and serving.

There is a second reason. The engine samples only from its top-64 logits, so its sampling distribution is never
exactly the model's policy, and that would bias GRPO's policy ratio. This result holds for a 0.3B model. It must be
measured again before training MoE models, where batching experts in MLX is much less efficient.

## Key features

- **Server-identical data.** Each assistant turn becomes one sample shaped exactly like a bihaba-serve session:
  server prompt + answer + `<|im_end|>`, with loss on the answer only. A built-in check compares this against the
  server's `format_chat_with_prefix`. Roles the server template cannot render, such as `tool`, are rejected.
- **Card export.** `mlx_lm.lora` adapters are converted to `bihaba-card/1`. Tensors are copied byte for byte, the
  formula `y = W·x + scale·α·(x·A)·B` is unchanged, and `base_hash` is taken from the training base. The card is then
  validated with `cards.load_card` and `check_card_for_base` from bihaba-serve.
- **Card probe.** Before evaluating with a card, the engine must reject a card name that does not exist. An engine
  that silently ignores the `cards` field would otherwise evaluate the base model without anyone noticing.
- **Base model protection.** The sha256 of every model file is recorded before a run and verified after it. Output
  paths inside the model folder are refused, including paths that reach it through a symlink. Adapters are never
  merged into base weights.
- **GPU and memory guard.** Benchmarks refuse to run while memory is short, the GPU is busy, or another bihaba
  process is active. `--paksa` overrides this, and the numbers are then marked not valid.
- **Reproducibility.** Each run writes a manifest with the seed, the hash of the tokenized data, the config hash,
  the commits of bihaba-serve and the trainer, and package versions. Dependencies are locked in `uv.lock`.

## Quick start

Requirements:
- macOS on Apple Silicon;
- [uv](https://github.com/astral-sh/uv);
- a bihaba-serve checkout at `d06119c` or later, built with `make`. The trainer imports its Python package from
  `~/bihaba-next/python` by default; override this with `BIHABA_SERVE_DIR`.

```zsh
git clone https://github.com/boybarley/bihaba-trainer ~/bihaba-trainer
cd ~/bihaba-trainer && make venv && make test && make cek MODEL=$HOME/models/MNN-Pocket-0.3B-MLX-4bit
```

`make cek` does not use the GPU. It loads the model in mlx-lm lazily and checks that training tokenization matches
the server.

## Usage

The full path, from data to a served card:

```zsh
M=$HOME/models/MNN-Pocket-0.3B-MLX-4bit
.venv/bin/bihaba-train buat-data --seed 1234 --out data/json-extract                      # synthetic data from a seed
.venv/bin/bihaba-train eval --model $M --data data/json-extract/eval.jsonl --backend engine  # base model score
.venv/bin/bihaba-train baseline --model $M --data data/json-extract                       # LoRA with mlx_lm.lora
R=$(ls -td runs/baseline-* | head -1)
.venv/bin/bihaba-train kartu --adapter $R/adapter --base $M --domain json-extract          # → bihaba-card/1
.venv/bin/bihaba-train eval --model $M --data data/json-extract/eval.jsonl \
    --backend engine --adapter $R/card/json-extract.safetensors                           # served by bihaba
```

| Command | Purpose |
|---|---|
| `cek` | environment, template consistency, and guard status (no GPU) |
| `data` | tokenize a JSONL dataset with the server template; print statistics and the token hash |
| `buat-data` | generate train/valid/eval splits for a synthetic task from a seed |
| `sidik` | fingerprint a model folder (`--simpan` to save, `--cek` to verify) |
| `eval` | greedy evaluation through the engine (`--backend engine`, optionally with a card) or mlx-lm (`--backend mlx`) |
| `baseline` | baseline LoRA run with `mlx_lm.lora`, with metrics, manifest, and model integrity check |
| `kartu` | export an mlx-lm adapter as a `bihaba-card/1` card |
| `bench-rollout` | G samples per prompt: engine + card vs mlx-lm `batch_generate` |
| `cek-sampling` | count distinct outputs among G samples (engine vs mlx-lm, several temperatures) |

### Data format

One conversation per line:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

Every assistant turn becomes one sample. Add `"train": false` to an assistant message to skip it.

## Measuring "better"

[`bench/ambang.toml`](bench/ambang.toml) holds every decision threshold, together with the date it was written and
the measured result. Thresholds are never edited after seeing numbers; revisions are added as new entries.
Comparisons follow the method of bihaba-serve's `scripts/banding_mlx.py`:
- both sides run in the same session;
- rounds alternate, with the order reversed each round;
- a cooldown pause separates runs;
- results are medians with the min–max range.

## Layout

| Path | Contents |
|---|---|
| `bihaba_trainer/serve_link.py` | the only import point for bihaba_serve (template, tokenizer, engine binary, `--card`) |
| `bihaba_trainer/data/` | JSONL → server-identical samples, loss mask, token hash |
| `bihaba_trainer/rollout/` | NDJSON engine daemon client, request serialization, card probe |
| `bihaba_trainer/card.py`, `safetensors_io.py` | card export and stdlib safetensors I/O (atomic writes) |
| `bihaba_trainer/eval/`, `tasks/` | evaluation runner (engine or mlx-lm) and synthetic tasks with strict scoring |
| `bihaba_trainer/baseline.py`, `bench_rollout.py`, `cek_sampling.py` | baseline training and measurement tools |
| `bihaba_trainer/guard.py`, `model_guard.py`, `manifest.py` | GPU/memory guard, model fingerprints, run manifests |
| `bench/ambang.toml` | decision thresholds and measured results |
| `tests/` | offline tests with a fake engine that mimics the daemon protocol, including cards |

## Testing

```zsh
make test        # offline: no GPU, no model, no mlx required
```

The tests use bihaba-serve's real template, tokenizer wrapper, and card reader. Only the raw tokenizer file and the
engine process are replaced with fakes. Safety checks are mutation-tested: each test is shown to fail when its
protection is removed.

## Roadmap

1. `json-extract-v2`, a task that does not saturate, so RL has room to show gains.
2. A GRPO loop in MLX (rollouts with `batch_generate`, gradients in MLX), exported as cards and evaluated by the engine.
   It will be compared with `mlx-lm-lora` GRPO on the same data, seed, and time budget.
3. A rerun of the rollout decision on MoE models before training them.

## Credits

Created by **Boy Barley** from **Bihaba — Team Pasai Aceh**. Released under the Apache License 2.0.
