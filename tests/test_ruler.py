"""R14 medium RULER-style retrieval: prompt construction and scoring (2026-11-29)."""

import random
from pathlib import Path

import pytest

from eval.behavior.ruler import RULER_TASKS, build_ruler_prompt, score_completion

QWEN = Path(__file__).resolve().parent.parent / "models" / "qwen3_0.6b"


def test_score_is_fraction_of_values_recalled():
    assert score_completion(" 123456 and 654321", ["123456", "654321", "111111"]) == pytest.approx(2 / 3)
    assert score_completion("nothing", ["123456"]) == 0.0


@pytest.mark.skipif(not (QWEN / "tokenizer.json").exists(), reason="Qwen3 tokenizer not present")
@pytest.mark.parametrize("task", RULER_TASKS)
def test_prompt_fits_context_and_contains_needles(task):
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(QWEN)
        prompt, expected = build_ruler_prompt(tok, task, 512, 0.5, random.Random(1))
    except Exception as exc:  # WikiText-2 not cached / offline
        pytest.skip(f"haystack unavailable: {exc}")
    n = len(tok(prompt).input_ids)
    assert 480 <= n <= 512
    assert all(v in prompt for v in expected)
    assert prompt.rstrip().endswith("provided text is") or prompt.rstrip().endswith("provided text are")
    if task == "niah_multikey":
        assert prompt.count("special magic numbers for") == 4
