#!/usr/bin/env python3
"""Bibliography audit for the R16 manuscript: references.bib vs main.tex.

Checks (errors fail the audit):
- every key cited in main.tex resolves in references.bib;
- the required keys resolve: the five compressors studied, the six models, the data set, the
  transfer claim the paper tests, and the side-research acknowledgements required for R16
  (Ramp's Speculative Encoding, Plato's Key, the Platonic Representation Hypothesis);
- no stale key from the pre-reframe draft (archived 2026-12-02) is cited or present;
- no entry has an "Anonymous" author;
- SnapKV's venue is NeurIPS 2024.
Warnings: entries in references.bib that main.tex never cites. Verify notes: entries marked as
preprints or not peer reviewed, to re-check right before submission.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "docs/research_paper_writeup"
DEFAULT_BIB = PAPER_DIR / "references.bib"
DEFAULT_TEX = PAPER_DIR / "main.tex"

# Must resolve in references.bib and be cited in main.tex.
R16_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        # compressors studied
        "zandieh2026turboquant",
        "zandieh2025qjl",
        "li2024snapkv",
        "behnam2025rocketkv",
        "chang2025palu",
        # one model per attention class
        "olmo2",
        "qwen3",
        "gemma3",
        "tinydeepseek",
        "falconh1",
        "qwen35",
        # data
        "merity2017wikitext",
        # the published transfer claim under test
        "agrawal2026benchmarking",
        # side-research acknowledgements (docs/misc_research/platos_key/NOTES.md, Verdict)
        "ramp2026speculative",
        "cheng2026platoskey",
        "huh2024platonic",
    }
)

# Keys of the pre-reframe draft (results invalidated by the audit, or mis-keyed / unverified
# entries). None may be cited or kept.
STALE_KEYS: frozenset[str] = frozenset(
    {
        "rocketkv",
        "wikitext",
        "kvbench2026serving",
        "expectedattn2026",
        "qjlcs2025",
        "costoptgqa2025",
        "yuan2026shortrl",
        "compresskv2026",
        "hu2026patternkv",
        "wang2026pagedeviction",
        "wang2026hqekv",
        "su2025outlier",
        "su2025kvsink",
        "tao2025asymkv",
        "yang2025xquant",
        "jin2025mha2gqa",
    }
)

CITE_PATTERN = re.compile(r"\\cite[pt]?\*?\{([^}]+)\}")
ENTRY_PATTERN = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,", re.IGNORECASE)
PREPRINT_MARKERS = ("preprint", "not peer reviewed")


@dataclass
class BibliographyAudit:
    bib_path: Path
    tex_path: Path
    bib_keys: set[str] = field(default_factory=set)
    tex_cite_keys: set[str] = field(default_factory=set)
    missing_from_bib: list[str] = field(default_factory=list)
    required_missing: list[str] = field(default_factory=list)
    required_uncited: list[str] = field(default_factory=list)
    stale_present: list[str] = field(default_factory=list)
    anonymous_entries: list[str] = field(default_factory=list)
    uncited_entries: list[str] = field(default_factory=list)
    preprint_entries: list[str] = field(default_factory=list)
    snapkv_neurips_ok: bool = False
    snapkv_booktitle: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "bib_path": str(self.bib_path),
            "tex_path": str(self.tex_path),
            "bib_key_count": len(self.bib_keys),
            "tex_cite_key_count": len(self.tex_cite_keys),
            "missing_from_bib": self.missing_from_bib,
            "required_missing": self.required_missing,
            "required_uncited": self.required_uncited,
            "stale_present": self.stale_present,
            "anonymous_entries": self.anonymous_entries,
            "uncited_entries": self.uncited_entries,
            "preprint_entries": self.preprint_entries,
            "snapkv_neurips_ok": self.snapkv_neurips_ok,
            "snapkv_booktitle": self.snapkv_booktitle,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def extract_bib_keys(bib_text: str) -> set[str]:
    return set(ENTRY_PATTERN.findall(bib_text))


def extract_tex_cite_keys(tex_text: str) -> set[str]:
    # Ignore commented-out lines so a cite left in a comment does not count.
    text = "\n".join(line for line in tex_text.splitlines() if not line.lstrip().startswith("%"))
    keys: set[str] = set()
    for match in CITE_PATTERN.finditer(text):
        keys.update(part.strip() for part in match.group(1).split(",") if part.strip())
    return keys


def extract_entry_block(bib_text: str, key: str) -> str:
    pattern = re.compile(rf"@\w+\s*\{{{re.escape(key)}\s*,.*?(?=\n@\w+\s*\{{|\Z)", re.IGNORECASE | re.DOTALL)
    match = pattern.search(bib_text)
    return match.group(0) if match else ""


def _author_field(block: str) -> str:
    match = re.search(r"author\s*=\s*\{(.*?)\}\s*,?\s*\n", block, re.IGNORECASE | re.DOTALL)
    return match.group(1) if match else ""


def audit_bibliography(bib_path: Path = DEFAULT_BIB, tex_path: Path = DEFAULT_TEX) -> BibliographyAudit:
    result = BibliographyAudit(bib_path=bib_path, tex_path=tex_path)
    if not bib_path.is_file():
        result.errors.append(f"missing bibliography: {bib_path}")
        return result
    if not tex_path.is_file():
        result.errors.append(f"missing tex file: {tex_path}")
        return result

    bib_text = bib_path.read_text(encoding="utf-8")
    tex_text = tex_path.read_text(encoding="utf-8")
    result.bib_keys = extract_bib_keys(bib_text)
    result.tex_cite_keys = extract_tex_cite_keys(tex_text)

    result.missing_from_bib = sorted(result.tex_cite_keys - result.bib_keys)
    if result.missing_from_bib:
        result.errors.append(f"main.tex cites keys absent from references.bib: {', '.join(result.missing_from_bib)}")

    result.required_missing = sorted(R16_REQUIRED_KEYS - result.bib_keys)
    if result.required_missing:
        result.errors.append(f"required keys missing from references.bib: {', '.join(result.required_missing)}")
    result.required_uncited = sorted((R16_REQUIRED_KEYS & result.bib_keys) - result.tex_cite_keys)
    if result.required_uncited:
        result.errors.append(f"required keys not cited in main.tex: {', '.join(result.required_uncited)}")

    result.stale_present = sorted(STALE_KEYS & (result.bib_keys | result.tex_cite_keys))
    if result.stale_present:
        result.errors.append(f"stale pre-reframe keys present: {', '.join(result.stale_present)}")

    for key in sorted(result.bib_keys):
        block = extract_entry_block(bib_text, key)
        if "anonymous" in _author_field(block).lower():
            result.anonymous_entries.append(key)
        if any(marker in block.lower() for marker in PREPRINT_MARKERS):
            result.preprint_entries.append(key)
    if result.anonymous_entries:
        result.errors.append(f"anonymous author entries: {', '.join(result.anonymous_entries)}")

    result.uncited_entries = sorted(result.bib_keys - result.tex_cite_keys)
    for key in result.uncited_entries:
        result.warnings.append(f"entry never cited in main.tex: {key}")

    snap_block = extract_entry_block(bib_text, "li2024snapkv")
    booktitle = re.search(r"booktitle\s*=\s*\{([^}]+)\}", snap_block, re.IGNORECASE)
    result.snapkv_booktitle = booktitle.group(1) if booktitle else ""
    low = result.snapkv_booktitle.lower()
    result.snapkv_neurips_ok = "neural information processing systems" in low or "neurips" in low
    if not result.snapkv_neurips_ok:
        result.errors.append(f"SnapKV venue should be NeurIPS 2024; got booktitle={result.snapkv_booktitle!r}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit references.bib against main.tex (R16 manuscript)")
    parser.add_argument("--bib", type=Path, default=DEFAULT_BIB)
    parser.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    parser.add_argument("--json", type=Path, help="Write JSON report")
    args = parser.parse_args()

    report = audit_bibliography(args.bib, args.tex)
    if args.json:
        args.json.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    print(f"Bibliography audit: {'OK' if report.ok else 'FAILED'}")
    print(f"  bib keys: {len(report.bib_keys)}  tex cite keys: {len(report.tex_cite_keys)}")
    for title, items in (("Errors", report.errors), ("Warnings", report.warnings)):
        if items:
            print(f"{title}:")
            for item in items:
                print(f"  - {item}")
    if report.preprint_entries:
        print("Re-check before submission (preprint / not peer reviewed):")
        print("  " + ", ".join(report.preprint_entries))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
