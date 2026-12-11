"""Muat JSONL percakapan dan hitung hash dari TOKEN (bukan teks).

Hash token berubah kalau data, template server, atau tokenizer berubah: ketiganya memengaruhi apa yang
dilatih, jadi ketiganya harus terlihat di manifest run.
"""
from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .chat import DataError, Sample, Tokenizer, render_conversation


@dataclass(frozen=True)
class Dataset:
    samples: tuple[Sample, ...]
    template: str

    @property
    def n_tokens(self) -> int:
        return sum(len(s.ids) for s in self.samples)

    @property
    def n_target(self) -> int:
        return sum(s.n_target for s in self.samples)

    def token_hash(self) -> str:
        h = hashlib.sha256()
        h.update(f"bihaba-trainer/data/v1|{self.template}|{len(self.samples)}|".encode())
        for s in self.samples:
            h.update(struct.pack("<II", len(s.ids), s.prompt_len))
            h.update(struct.pack(f"<{len(s.ids)}I", *s.ids))
        return h.hexdigest()


def load_dataset(path: str | Path, tok: Tokenizer, format_messages: Callable, *, max_len: int | None = None) -> Dataset:
    p = Path(path)
    samples: list[Sample] = []
    with p.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            src = f"{p.name}:{lineno}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise DataError(f"{src}: JSON tidak valid ({e.msg})") from None
            if not isinstance(row, dict) or "messages" not in row:
                raise DataError(f"{src}: baris harus objek dengan kunci `messages`")
            try:
                samples.extend(render_conversation(row["messages"], tok, format_messages, source=src, max_len=max_len))
            except DataError as e:
                msg = str(e)
                raise DataError(msg if msg.startswith(src) else f"{src}: {msg}") from None
    if not samples:
        raise DataError(f"{p}: dataset kosong")
    return Dataset(samples=tuple(samples), template=tok.template)
