"""Dataset loading utilities."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import PreTrainedTokenizerBase

from framework.config import PROJECT_ROOT, load_eval_config


def load_wikitext2(
    split: str | None = None,
    cache_dir: Path | str | None = None,
):
    from datasets import load_dataset

    config = load_eval_config()
    wikitext_cfg = config["wikitext"]
    cache = Path(cache_dir) if cache_dir else PROJECT_ROOT / ".cache" / "huggingface" / "datasets"
    cache.mkdir(parents=True, exist_ok=True)
    return load_dataset(
        wikitext_cfg["name"],
        wikitext_cfg["config"],
        split=split or wikitext_cfg["split"],
        cache_dir=str(cache),
        revision=wikitext_cfg.get("revision"),
    )


def iter_nonempty_texts(dataset) -> list[str]:
    texts: list[str] = []
    for row in dataset:
        text = row["text"].strip()
        if text:
            texts.append(text)
    return texts


def context_start_index(num_texts: int, seed: int = 0) -> int:
    """First WikiText-2 document of the evaluation context for an evaluation seed.

    Seed 0 keeps the historical behavior (start at the first non-empty document). Any other
    seed picks a deterministic start in the first half of the split, so different seeds
    score different text while every compressor sees the same text for a given seed.
    """
    if seed == 0 or num_texts <= 1:
        return 0
    import random

    return random.Random(seed).randrange(max(1, num_texts // 2))


def build_long_context_ids(
    tokenizer: PreTrainedTokenizerBase,
    dataset,
    target_length: int,
    separator: str = "\n\n",
    seed: int = 0,
) -> torch.LongTensor:
    """Concatenate WikiText-2 samples until reaching target_length tokens.

    ``seed`` selects the starting document (see :func:`context_start_index`); the split is
    read in order from there, wrapping around to the beginning if needed.
    """
    texts = iter_nonempty_texts(dataset)
    start = context_start_index(len(texts), seed)
    texts = texts[start:] + texts[:start]
    pieces: list[str] = []
    for text in texts:
        pieces.append(text)
        candidate = separator.join(pieces)
        token_ids = tokenizer(candidate, return_tensors="pt", add_special_tokens=False).input_ids
        if token_ids.size(1) >= target_length:
            return token_ids[:, :target_length]

    if not pieces:
        raise ValueError("WikiText-2 split contains no non-empty text samples.")

    token_ids = tokenizer(separator.join(pieces), return_tensors="pt", add_special_tokens=False).input_ids
    if token_ids.size(1) < target_length:
        repeats = (target_length // token_ids.size(1)) + 1
        token_ids = token_ids.repeat(1, repeats)
    return token_ids[:, :target_length]


def build_calibration_ids(
    tokenizer: PreTrainedTokenizerBase,
    n_samples: int,
    seq_len: int,
    seed: int = 1234,
    split: str = "train",
    separator: str = "\n\n",
) -> torch.LongTensor:
    """``n_samples`` x ``seq_len`` token windows from WikiText-2 for offline calibration.

    Reads the **train** split, so calibration never sees the test-split contexts that
    BEHAVIOR scores. Windows start at seeded random offsets into the tokenized split.
    """
    texts = iter_nonempty_texts(load_wikitext2(split=split))
    if not texts:
        raise ValueError(f"WikiText-2 {split} split contains no text")
    ids = tokenizer(separator.join(texts), return_tensors="pt", add_special_tokens=False).input_ids[0]
    if ids.numel() <= seq_len:
        raise ValueError(f"WikiText-2 {split} has {ids.numel()} tokens, need > {seq_len}")
    gen = torch.Generator().manual_seed(int(seed))
    starts = torch.randint(0, ids.numel() - seq_len, (int(n_samples),), generator=gen)
    return torch.stack([ids[s : s + seq_len] for s in starts.tolist()])
