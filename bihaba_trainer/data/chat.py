"""Percakapan → sampel latih dengan token yang PERSIS sama seperti saat disajikan.

Server bihaba membangun prompt giliran ke-k sebagai encode(format_messages(messages[:k])) — template selalu
diakhiri pembuka giliran asisten — lalu engine menghasilkan token jawaban sampai <|im_end|>. Sesi server
menyimpan id `prompt + jawaban + [<|im_end|>]` (daemon.py). Sampel latih memakai bentuk yang sama:

    ids = encode(prompt_k) + encode(jawaban_k) + [im_end]      loss hanya di posisi >= len(prompt_k)

Satu sampel per giliran asisten. Prefix percakapan panjang memang berulang antar sampel; itu disengaja:
setiap sampel identik dengan request yang benar-benar dikirim server, tanpa trik penggabungan yang bisa salah.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator, Protocol

ROLES = ("system", "user", "assistant")


class DataError(ValueError):
    pass


class Tokenizer(Protocol):
    template: str

    def encode_raw(self, text: str) -> list[int]: ...

    def token_id(self, text: str) -> int | None: ...


@dataclass(frozen=True)
class Sample:
    ids: tuple[int, ...]
    prompt_len: int          # token [0, prompt_len) = konteks, [prompt_len, len) = target (dihitung loss)
    source: str              # mis. "data.jsonl:12#1" (baris 12, giliran asisten ke-1)

    @property
    def n_target(self) -> int:
        return len(self.ids) - self.prompt_len


def _check_messages(messages: object) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        raise DataError("`messages` harus list yang tidak kosong")
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise DataError(f"messages[{i}] bukan objek")
        role = m.get("role")
        if role not in ROLES:
            # Template server belum merender role `tool` / definisi tools: data seperti itu akan dilatih
            # dengan format yang tidak pernah dilihat model saat disajikan. Tolak, jangan diam-diam diubah.
            raise DataError(f"messages[{i}].role={role!r} tidak didukung template server (hanya {', '.join(ROLES)})")
        if not isinstance(m.get("content"), str):
            raise DataError(f"messages[{i}].content harus string")
        if role == "system" and i != 0:
            raise DataError(f"messages[{i}]: role system hanya boleh di posisi pertama")
    return messages


def render_conversation(messages: object, tok: Tokenizer, format_messages: Callable, *, source: str = "",
                        max_len: int | None = None) -> Iterator[Sample]:
    msgs = _check_messages(messages)
    im_end = tok.token_id("<|im_end|>")
    if im_end is None:
        raise DataError("tokenizer tidak punya <|im_end|>; template ChatML tidak bisa dipakai")
    n_turn = 0
    for k, m in enumerate(msgs):
        if m["role"] != "assistant" or m.get("train", True) is False:
            continue
        if not any(x["role"] == "user" for x in msgs[:k]):
            raise DataError(f"{source}: giliran asisten di messages[{k}] tidak didahului pesan user")
        if not m["content"].strip():
            raise DataError(f"{source}: messages[{k}] jawaban asisten kosong")
        _, prompt_str = format_messages(msgs[:k], template=tok.template, enable_thinking=False)
        prompt = tok.encode_raw(prompt_str)
        target = tok.encode_raw(m["content"]) + [im_end]
        n_turn += 1
        ids = tuple(prompt + target)
        if max_len is not None and len(ids) > max_len:
            raise DataError(f"{source}#{n_turn}: {len(ids)} token melebihi max_len {max_len}")
        yield Sample(ids=ids, prompt_len=len(prompt), source=f"{source}#{n_turn}")
    if n_turn == 0:
        raise DataError(f"{source}: tidak ada giliran asisten untuk dilatih")
