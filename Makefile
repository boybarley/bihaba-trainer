PY := .venv/bin/python
MODEL ?= $(HOME)/models/Bihaba-bagus-pakai

.PHONY: venv test cek

venv:
	uv sync

test:
	$(PY) -m unittest discover -s tests

# Tanpa GPU: versi paket, template latih vs server, pengaman memori/GPU, muat mlx-lm secara lazy.
cek:
	$(PY) -m bihaba_trainer.cli cek --model $(MODEL) --mlx
