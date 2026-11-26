"""Compressor registry and factory."""

from __future__ import annotations

from compressors.base import KVCompressor
from compressors.identity import IdentityCompressor
from compressors.kivi import KIVICompressor
from compressors.palu import PaluCompressor
from compressors.qjl import QJLCompressor
from compressors.rocketkv import RocketKVCompressor
from compressors.snapkv import SnapKVCompressor
from compressors.turboquant import TurboQuantCompressor

COMPRESSORS: dict[str, type[KVCompressor]] = {
    "identity": IdentityCompressor,
    "turboquant": TurboQuantCompressor,
    "kivi": KIVICompressor,
    "qjl": QJLCompressor,
    "rocketkv": RocketKVCompressor,
    "snapkv": SnapKVCompressor,
    "palu": PaluCompressor,
}


# Default compressor RNG seed (TurboQuant rotation / codebook, QJL projection). An
# evaluation seed s maps to compressor seed COMPRESSOR_SEED_BASE + s, so s = 0 keeps the
# historical default of 42.
COMPRESSOR_SEED_BASE = 42


def compressor_accepts_seed(name: str) -> bool:
    """True when the compressor's constructor takes a ``seed`` argument."""
    import inspect

    cls = COMPRESSORS.get(name)
    return cls is not None and "seed" in inspect.signature(cls.__init__).parameters


def seeded_compressor_kwargs(name: str, kwargs: dict, eval_seed: int | None) -> dict:
    """Add ``seed = COMPRESSOR_SEED_BASE + eval_seed`` for randomized compressors unless set."""
    out = dict(kwargs)
    if eval_seed is not None and "seed" not in out and compressor_accepts_seed(name):
        out["seed"] = COMPRESSOR_SEED_BASE + int(eval_seed)
    return out


def get_compressor(name: str, bitwidth: int | None = None, **kwargs) -> KVCompressor:
    if name not in COMPRESSORS:
        available = ", ".join(sorted(COMPRESSORS))
        raise ValueError(f"Unknown compressor '{name}'. Available: {available}")

    cls = COMPRESSORS[name]
    if bitwidth is not None:
        kwargs.setdefault("bitwidth", bitwidth)
    if not kwargs:
        return cls()
    return cls(**kwargs)
