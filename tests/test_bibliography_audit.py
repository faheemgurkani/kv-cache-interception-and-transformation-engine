"""Bibliography audit for the R16 manuscript (references.bib vs main.tex).

The manuscript folder is gitignored, so the checks against the real files skip on a fresh clone;
the logic checks run on small synthetic inputs everywhere.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.audit_bibliography import (
    DEFAULT_BIB,
    DEFAULT_TEX,
    R16_REQUIRED_KEYS,
    STALE_KEYS,
    audit_bibliography,
    extract_bib_keys,
    extract_tex_cite_keys,
)

HAVE_PAPER = DEFAULT_BIB.is_file() and DEFAULT_TEX.is_file()


def _entry(key: str, author: str = "Doe, Jane", extra: str = "") -> str:
    booktitle = "Advances in Neural Information Processing Systems" if key == "li2024snapkv" else "Proc. X"
    return f"@inproceedings{{{key},\n  title = {{T}},\n  author = {{{author}}},\n  booktitle = {{{booktitle}}},\n{extra}  year = {{2025}}\n}}\n"


def _write(tmp_path: Path, keys: list[str], cites: list[str], **entry_kwargs) -> tuple[Path, Path]:
    bib = tmp_path / "references.bib"
    tex = tmp_path / "main.tex"
    bib.write_text("".join(_entry(k, **entry_kwargs.get(k, {})) for k in keys), encoding="utf-8")
    tex.write_text("Text \\cite{" + ",".join(cites) + "}.\n% \\cite{commented_out}\n", encoding="utf-8")
    return bib, tex


def test_cite_extraction_ignores_comments_and_splits_keys():
    keys = extract_tex_cite_keys("a \\cite{x, y} b\n% \\cite{z}\n")
    assert keys == {"x", "y"}


def test_clean_synthetic_bibliography_passes(tmp_path):
    required = sorted(R16_REQUIRED_KEYS)
    bib, tex = _write(tmp_path, required, required)
    report = audit_bibliography(bib, tex)
    assert report.ok, report.errors
    assert report.snapkv_neurips_ok


def test_stale_keys_fail(tmp_path):
    required = sorted(R16_REQUIRED_KEYS)
    stale = sorted(STALE_KEYS)[0]
    bib, tex = _write(tmp_path, required + [stale], required + [stale])
    report = audit_bibliography(bib, tex)
    assert not report.ok and report.stale_present == [stale]


def test_missing_required_and_anonymous_fail(tmp_path):
    required = sorted(R16_REQUIRED_KEYS)
    dropped = required[0]
    bib, tex = _write(tmp_path, required[1:] + ["anon2026"], required[1:] + ["anon2026"], anon2026={"author": "{Anonymous}"})
    report = audit_bibliography(bib, tex)
    assert dropped in report.required_missing
    assert report.anonymous_entries == ["anon2026"]
    assert not report.ok


@pytest.mark.skipif(not HAVE_PAPER, reason="R16 manuscript not present (docs/research_paper_writeup is gitignored)")
def test_manuscript_bibliography_passes():
    report = audit_bibliography()
    assert report.errors == []
    assert report.tex_cite_keys <= extract_bib_keys(DEFAULT_BIB.read_text(encoding="utf-8"))
    assert report.uncited_entries == []
