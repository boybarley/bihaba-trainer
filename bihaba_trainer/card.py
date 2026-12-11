"""Ekspor hasil latih ke kartu Bihaba Modular (`bihaba-card/1`), format yang dibaca server dan engine.

Kontrak yang dipegang = pembaca SERVER (bihaba_serve/cards.py), bukan tafsiran kita sendiri:
  - satu file `<domain>.safetensors`; tensor `<modul>.a` (din, rank) dan `<modul>.b` (rank, dout), keduanya F32;
  - metadata string: format, domain, version, scale (wajib), rank, base_hash (sha256 base, definisi server);
  - y = W·x + scale·α·(x·A)·B  — sama dengan LoRALinear mlx-lm (α = 1), jadi tensor disalin byte-per-byte.
Setiap kartu yang ditulis langsung dibaca ulang dengan cards.load_card + check_card_for_base milik server.
base_hash diambil dari base yang BENAR-BENAR dipakai saat latih (mis. 4-bit), jadi kartu tidak bisa terpasang di
base lain tanpa ketahuan.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import __version__, model_guard, safetensors_io, serve_link

FORMAT = "bihaba-card/1"


class CardExportError(RuntimeError):
    pass


def _serve_cards():
    serve_link.import_serve()
    from bihaba_serve import cards  # noqa: PLC0415
    return cards


def export_mlx_adapter(adapter_dir: str | Path, base_dir: str | Path, *, domain: str, out_dir: str | Path,
                       version: str = "0.1.0", extra_meta: dict | None = None) -> Path:
    adir, base = Path(adapter_dir).expanduser(), Path(base_dir).expanduser().resolve()
    if not domain or not domain.replace("-", "").replace("_", "").isalnum():
        raise CardExportError(f"nama domain tidak sah: {domain!r} (huruf, angka, - dan _ saja)")
    src = adir / "adapters.safetensors"
    cfg_p = adir / "adapter_config.json"
    if not src.is_file() or not cfg_p.is_file():
        raise CardExportError(f"{adir}: butuh adapters.safetensors dan adapter_config.json (keluaran mlx_lm.lora)")
    out = Path(out_dir).expanduser() / f"{domain}.safetensors"
    model_guard.assert_outside(base, out)

    cfg = json.loads(cfg_p.read_text())
    lp = cfg.get("lora_parameters") or {}
    scale = lp.get("scale")
    if cfg.get("fine_tune_type", "lora") != "lora" or scale is None:
        raise CardExportError("hanya adapter LoRA mlx-lm dengan lora_parameters.scale yang didukung (bukan DoRA/full)")

    _, tens = safetensors_io.read(src)
    renamed = {}
    for k, v in tens.items():
        if k.endswith(".lora_a"):
            renamed[k[: -len(".lora_a")] + ".a"] = v
        elif k.endswith(".lora_b"):
            renamed[k[: -len(".lora_b")] + ".b"] = v
        else:
            raise CardExportError(f"tensor tak dikenal di adapter: {k}")

    C = _serve_cards()
    meta = {
        "format": FORMAT,
        "domain": domain,
        "version": version,
        "scale": json.dumps(float(scale)),
        "rank": json.dumps(int(lp.get("rank", 0)) or None),
        "base_hash": C.base_hash(base),
        "base_model": base.name,
        "base_bits": json.dumps(C.base_bits(base)),
        "trainer": f"bihaba-trainer {__version__}",
        "source": "mlx_lm.lora",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if meta["rank"] == "null":
        del meta["rank"]
    for k, v in (extra_meta or {}).items():
        meta[k] = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True)
    safetensors_io.write(out, renamed, meta)

    # Validasi dengan pembaca server: kalau server tidak menerima kartu ini, ekspor dianggap gagal.
    try:
        card = C.load_card(out, domain)
        C.check_card_for_base(card, base)
    except C.CardError as e:
        out.unlink(missing_ok=True)
        raise CardExportError(f"kartu ditolak pembaca server: {e}") from None
    src_card = C.load_card(adir, domain)
    if (card.rank, card.scale, sorted(card.modules)) != (src_card.rank, src_card.scale, sorted(src_card.modules)):
        out.unlink(missing_ok=True)
        raise CardExportError("kartu hasil ekspor tidak setara dengan adapter sumber (rank/scale/modul)")
    return out
