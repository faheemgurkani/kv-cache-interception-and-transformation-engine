"""BEHAVIOR / RULER-style long-context retrieval, medium scale (R14, 2026-11-29).

A reduced version of RULER's retrieval family (Hsieh et al., COLM 2024), sized for the
2K grid on one A10 instead of RULER's 4K-128K sweep:

* ``niah_single``: one ``key -> number`` needle; recall the number.
* ``niah_multikey``: the needle plus three distractor needles with other keys; recall the
  number of the queried key (tests whether eviction keeps the *right* needle).
* ``niah_multivalue``: one key with three numbers spread through the haystack; recall all
  three (score = fraction recalled).

Differences from the synthetic ``retrieval`` metric: the haystack is natural text (WikiText-2
**train** split, disjoint from the test split perplexity scores, so it is real prose rather
than one repeated sentence), needles sit at several depths (default 0.1 / 0.5 / 0.9), and
keys are random words. Prompts follow RULER's base-model template (a completion prefix
instead of a chat turn), since the grid models are base models. Every trial runs through
the ``KVCacheEngine``, so the compressed cache drives the answer.

Medium scale: ``KV_RULER_TRIALS`` trials per (task, depth), default 2, i.e. 18 generations
per job at the job's context length. Full RULER (more tasks, 4K+) is future work (R14).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field

import torch

from compressors.base import KVCompressor
from framework.model import ModelLayer

RULER_TASKS = ("niah_single", "niah_multikey", "niah_multivalue")
DEFAULT_DEPTHS = (0.1, 0.5, 0.9)
DEFAULT_RULER_TRIALS = 2
_KEY_WORDS = (
    "amber", "basil", "cedar", "delta", "ember", "falcon", "garnet", "harbor", "indigo", "juniper",
    "kestrel", "lantern", "meadow", "nectar", "onyx", "pepper", "quartz", "raven", "saffron", "thistle",
    "umber", "violet", "willow", "yarrow", "zephyr", "copper", "marble", "orchid", "silver", "tundra",
)
_NUM_DISTRACTORS = 3
_NUM_VALUES = 3


def default_ruler_trials() -> int:
    raw = os.environ.get("KV_RULER_TRIALS", "").strip()
    return int(raw) if raw else DEFAULT_RULER_TRIALS


@dataclass
class RulerMetrics:
    context_length: int
    trials_per_cell: int
    depths: list[float]
    # task -> mean score over depths and trials; task -> depth -> mean score
    task_scores: dict[str, float] = field(default_factory=dict)
    depth_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    mean_score: float = 0.0
    num_generations: int = 0
    haystack: str = "wikitext2_train"

    def to_dict(self) -> dict:
        return dict(self.__dict__)


_HAYSTACK_CACHE: dict[str, list[str]] = {}


def _haystack_texts() -> list[str]:
    if "train" not in _HAYSTACK_CACHE:
        from data.loader import iter_nonempty_texts, load_wikitext2

        texts = [t.strip() for t in iter_nonempty_texts(load_wikitext2(split="train")) if not t.strip().startswith("=")]
        _HAYSTACK_CACHE["train"] = [t for t in texts if len(t) > 200]
    return _HAYSTACK_CACHE["train"]


def _needle(key: str, value: str) -> str:
    return f" One of the special magic numbers for {key} is: {value}. "


def _question(task: str, key: str) -> str:
    if task == "niah_multivalue":
        return (
            f"\nWhat are all the special magic numbers for {key} mentioned in the provided text?"
            f" The special magic numbers for {key} mentioned in the provided text are"
        )
    return (
        f"\nWhat is the special magic number for {key} mentioned in the provided text?"
        f" The special magic number for {key} mentioned in the provided text is"
    )


def build_ruler_prompt(
    tokenizer,
    task: str,
    context_length: int,
    depth: float,
    rng: random.Random,
) -> tuple[str, list[str]]:
    """Return ``(prompt, expected_values)``; the prompt tokenizes to at most ``context_length``."""
    if task not in RULER_TASKS:
        raise ValueError(f"Unknown RULER task {task!r}; expected one of {RULER_TASKS}")
    keys = rng.sample(_KEY_WORDS, 1 + _NUM_DISTRACTORS)
    key = keys[0]

    def number() -> str:
        return str(rng.randint(100000, 999999))

    if task == "niah_multivalue":
        expected = [number() for _ in range(_NUM_VALUES)]
        # Values spread around the requested depth (depth +/- 0.15, clipped).
        offsets = [-0.15, 0.0, 0.15]
        needles = [(min(max(depth + off, 0.02), 0.98), _needle(key, v)) for off, v in zip(offsets, expected)]
    else:
        expected = [number()]
        needles = [(depth, _needle(key, expected[0]))]
        if task == "niah_multikey":
            for other in keys[1:]:
                needles.append((rng.uniform(0.02, 0.98), _needle(other, number())))
    needles.sort(key=lambda item: item[0])

    texts = _haystack_texts()
    start = rng.randrange(len(texts))
    haystack_parts: list[str] = []
    approx_chars = context_length * 6
    i = start
    while sum(len(p) for p in haystack_parts) < approx_chars:
        haystack_parts.append(texts[i % len(texts)])
        i += 1
    haystack = " ".join(haystack_parts)
    header = "Some special magic numbers are hidden within the following text. Make sure to memorize them.\n"
    question = _question(task, key)

    def assemble(n_chars: int) -> str:
        body = haystack[:n_chars]
        pieces, last = [], 0
        for frac, text in needles:
            cut = int(len(body) * frac)
            cut = body.rfind(" ", 0, cut) if body.rfind(" ", 0, cut) > last else cut
            pieces.append(body[last:cut])
            pieces.append(text)
            last = cut
        pieces.append(body[last:])
        return header + "".join(pieces) + question

    def count(text: str) -> int:
        return len(tokenizer(text).input_ids)

    lo, hi = 0, len(haystack)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(assemble(mid)) <= context_length:
            lo = mid
        else:
            hi = mid - 1
    return assemble(lo), expected


def score_completion(completion: str, expected: list[str]) -> float:
    """Fraction of expected values present in the completion (RULER's string-match score)."""
    return sum(1 for value in expected if value in completion) / len(expected) if expected else 0.0


@torch.no_grad()
def evaluate_ruler(
    model_layer: ModelLayer,
    compressor: KVCompressor,
    context_length: int,
    *,
    tasks: tuple[str, ...] = RULER_TASKS,
    depths: tuple[float, ...] = DEFAULT_DEPTHS,
    trials: int | None = None,
    seed: int = 0,
) -> RulerMetrics:
    trials = default_ruler_trials() if trials is None else trials
    rng = random.Random(10_000 + seed)
    task_scores: dict[str, float] = {}
    depth_scores: dict[str, dict[str, float]] = {}
    generations = 0
    for task in tasks:
        per_depth: dict[str, float] = {}
        max_new = 32 if task == "niah_multivalue" else 12
        for depth in depths:
            total = 0.0
            for _ in range(trials):
                prompt, expected = build_ruler_prompt(model_layer.tokenizer, task, context_length, depth, rng)
                ids = model_layer.tokenizer(prompt, return_tensors="pt").input_ids.to(model_layer.device)
                if hasattr(compressor, "reset_state"):
                    compressor.reset_state()
                engine = model_layer.make_kv_engine(compressor)
                out = engine.generate(ids, max_new_tokens=max_new)
                del engine
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                completion = model_layer.tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True)
                total += score_completion(completion, expected)
                generations += 1
            per_depth[f"{depth:g}"] = total / trials if trials else 0.0
        depth_scores[task] = per_depth
        task_scores[task] = sum(per_depth.values()) / len(per_depth) if per_depth else 0.0
    return RulerMetrics(
        context_length=context_length,
        trials_per_cell=trials,
        depths=list(depths),
        task_scores=task_scores,
        depth_scores=depth_scores,
        mean_score=sum(task_scores.values()) / len(task_scores) if task_scores else 0.0,
        num_generations=generations,
    )
