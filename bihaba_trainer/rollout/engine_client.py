"""Klien tipis protokol daemon engine bihaba (NDJSON lewat stdin/stdout).

Protokol (engines/qwen35/main.mm, v15):
  engine → {"ready":true, "version":..., "max_seq":..., ...}            sekali saat siap
  klien  → {"prompt_ids":[...], "max_tokens":N, "seed":S, ...}          satu baris per request
  engine → {"tok":id} per token, lalu {"done":true, stats...}           atau {"done":true,"error":...}

Field yang tidak dikenal engine DIABAIKAN tanpa pesan. Karena itu field baru (adapter, logprob, score) hanya boleh
dikirim kalau baris `ready` mengiklankan kemampuannya; kalau tidak, trainer bisa mengevaluasi model dasar sambil
mengira adapter sedang dipakai. Lihat `require()`.

Kartu (`"cards": {nama: alpha}`): engine transformer menolak nama kartu yang tidak dimuat, tetapi baris `ready`-nya
belum mengiklankan dukungan kartu, dan engine lain (qwen35) mengabaikan field itu tanpa pesan. Karena itu klien
MEMBUKTIKAN dukungan dengan probe: request 1 token dengan nama kartu yang pasti tidak ada harus ditolak engine.
Hanya setelah probe lulus, generate() boleh membawa `cards`.

Satu klien = satu proses engine = pemakaian eksklusif. Request diserialkan dengan kunci.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
from dataclasses import dataclass, field

SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "rep_penalty", "max_spec")
PROBE_CARD = "__bihaba_trainer_probe_tidak_ada__"


class EngineError(RuntimeError):
    pass


@dataclass
class Generation:
    tokens: list[int]
    stats: dict = field(default_factory=dict)


class EngineClient:
    def __init__(self, cmd: list[str], env: dict | None = None, cards: list[str] | None = None):
        self._lock = threading.Lock()
        self.cards = list(cards or [])          # nama kartu yang dimuat saat start (--card)
        self.cards_ok = False
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        line = self.proc.stdout.readline()
        try:
            meta = json.loads(line) if line else None
        except json.JSONDecodeError:
            meta = None
        if not isinstance(meta, dict) or meta.get("ready") is not True:
            self.close()
            raise EngineError(f"engine gagal siap: {line.strip()!r} (exit {self.proc.returncode})")
        self.meta = meta

    @classmethod
    def for_model(cls, model_dir, **kwargs) -> "EngineClient":
        from ..serve_link import engine_command  # noqa: PLC0415
        cmd, env = engine_command(model_dir, **kwargs)
        client = cls(cmd, env=env, cards=[c[0] for c in kwargs.get("cards") or []])
        if client.cards:
            try:
                client.probe_cards()
            except BaseException:
                client.close()
                raise
        return client

    def probe_cards(self) -> None:
        """Buktikan engine benar-benar memakai field `cards` (lihat docstring modul)."""
        with self._lock:
            self._send({"prompt_ids": [0], "max_tokens": 1, "seed": 0, "cards": {PROBE_CARD: 1.0}})
            while True:
                msg = self._recv()
                if msg.get("done"):
                    break
        err = str(msg.get("error") or "")
        if PROBE_CARD not in err and "kartu" not in err:
            raise EngineError("engine ini MENGABAIKAN field `cards` (probe kartu fiktif tidak ditolak): "
                              "eval dengan kartu akan diam-diam memakai model dasar")
        self.cards_ok = True

    def require(self, capability: str) -> None:
        if not self.meta.get(capability):
            raise EngineError(f"engine (versi {self.meta.get('version')}) tidak mengiklankan kemampuan `{capability}`")

    def generate(self, prompt_ids: list[int], *, max_tokens: int, seed: int | None = None,
                 cards: dict[str, float] | None = None, **sampling) -> Generation:
        unknown = set(sampling) - set(SAMPLING_FIELDS)
        if unknown:
            raise ValueError(f"field tidak dikenal: {sorted(unknown)} (field baru wajib lewat require())")
        if not prompt_ids or not all(isinstance(t, int) and t >= 0 for t in prompt_ids):
            raise ValueError("prompt_ids harus list int >= 0 yang tidak kosong")
        if max_tokens < 1:
            raise ValueError("max_tokens harus >= 1")
        req: dict = {"prompt_ids": list(prompt_ids), "max_tokens": int(max_tokens)}
        if seed is not None:
            req["seed"] = int(seed)
        req.update({k: v for k, v in sampling.items() if v is not None})
        if cards:
            if not self.cards_ok:
                raise EngineError("dukungan kartu belum terbukti: panggil probe_cards() dulu")
            unknown_c = set(cards) - set(self.cards)
            if unknown_c:
                raise ValueError(f"kartu tidak dimuat di engine ini: {sorted(unknown_c)}")
            req["cards"] = {str(k): float(v) for k, v in cards.items()}
        with self._lock:
            self._send(req)
            toks: list[int] = []
            while True:
                msg = self._recv()
                if "tok" in msg:
                    toks.append(int(msg["tok"]))
                elif msg.get("done"):
                    if msg.get("error"):
                        raise EngineError(str(msg["error"]))
                    return Generation(tokens=toks, stats=msg)

    def clear_state(self) -> dict:
        with self._lock:
            self._send({"cmd": "clear_state"})
            return self._recv()

    def cancel(self) -> None:
        """Batalkan request yang sedang jalan (SIGUSR1). generate() lalu kembali dengan stats cancelled=true."""
        if self.proc.poll() is None:
            os.kill(self.proc.pid, signal.SIGUSR1)

    def _send(self, obj: dict) -> None:
        if self.proc.poll() is not None:
            raise EngineError(f"engine sudah berhenti (exit {self.proc.returncode})")
        try:
            self.proc.stdin.write(json.dumps(obj, separators=(",", ":")) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise EngineError(f"engine tidak menerima request: {e}") from None

    def _recv(self) -> dict:
        line = self.proc.stdout.readline()
        if not line:
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            raise EngineError(f"engine berhenti di tengah request (exit {self.proc.returncode})")
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            raise EngineError(f"baris engine bukan JSON: {line.strip()[:200]!r}") from None

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        for s in (self.proc.stdin, self.proc.stdout):
            try:
                s.close()
            except (OSError, ValueError):
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
