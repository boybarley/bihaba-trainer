"""Jalankan modul lain sebagai __main__ lalu cetak puncak memori MLX: `python -m bihaba_trainer._peak MODUL [arg...]`.

Baris penutup `BIHABA_PEAK_GB=x` dibaca oleh baseline. Dicetak lewat atexit agar tetap muncul walau modul
target memanggil sys.exit().
"""
from __future__ import annotations

import atexit
import runpy
import sys


def _report() -> None:
    try:
        import mlx.core as mx  # noqa: PLC0415
        fn = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
        print(f"BIHABA_PEAK_GB={fn() / 1024 ** 3:.3f}", flush=True)
    except Exception as e:  # noqa: BLE001 — pengukuran tidak boleh menggagalkan run
        print(f"BIHABA_PEAK_GB_ERROR={type(e).__name__}: {e}", flush=True)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("pakai: python -m bihaba_trainer._peak MODUL [arg...]")
    mod = sys.argv[1]
    sys.argv = [mod] + sys.argv[2:]
    atexit.register(_report)
    runpy.run_module(mod, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
