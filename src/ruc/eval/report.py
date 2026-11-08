"""Collect runs/*/metrics.json into the README tables: per-model mean ± std over seeds, per-language, class balance."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..labels import LANGS

_SEED = re.compile(r"-s\d+$")


def family(run_name: str) -> str:
    return _SEED.sub("", run_name)


def load_runs(runs_dir: str | Path) -> dict[str, list[dict]]:
    fams: dict[str, list[dict]] = defaultdict(list)
    for p in sorted(Path(runs_dir).glob("*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        fams[family(m.get("model", p.parent.name))].append(m)
    return dict(fams)


def _ms(vals: list[float], digits: int = 3) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f}"
    return f"{np.mean(vals):.{digits}f} ± {np.std(vals, ddof=1):.{digits}f}"


def summary_table(fams: dict[str, list[dict]]) -> str:
    head = ["Model", "Seeds", "Intent acc", "Intent macro-F1", "Mood acc", "Mood macro-F1", "Valid JSON", "CPU ms/msg", "Size MB", "$ / 1k"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, runs in sorted(fams.items()):
        lat = [r["latency"]["median_ms"] for r in runs if r.get("latency") and r["latency"].get("median_ms") is not None]
        size = [r["size_mb"] for r in runs if r.get("size_mb")]
        cost = [r["usd_per_1k"] for r in runs if r.get("usd_per_1k") is not None]
        lines.append("| " + " | ".join([
            name, str(len(runs)), _ms([r["intent"]["accuracy"] for r in runs]), _ms([r["intent"]["macro_f1"] for r in runs]),
            _ms([r["mood"]["accuracy"] for r in runs]), _ms([r["mood"]["macro_f1"] for r in runs]), _ms([r["json_valid_rate"] for r in runs]),
            _ms(lat, 1), _ms(size, 1), _ms(cost, 4)]) + " |")
    return "\n".join(lines)


def language_table(fams: dict[str, list[dict]], task: str = "intent") -> str:
    lines = ["| Model | " + " | ".join(f"{lg} (n)" for lg in LANGS) + " |", "|" + "---|" * (len(LANGS) + 1)]
    for name, runs in sorted(fams.items()):
        cells = []
        for lang in LANGS:
            vals = [r["by_lang"][lang][task]["macro_f1"] for r in runs if lang in r.get("by_lang", {})]
            n = next((r["by_lang"][lang]["n"] for r in runs if lang in r.get("by_lang", {})), 0)
            cells.append(f"{_ms(vals)} ({n})" if vals else "n/a")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def split_warning(fams: dict[str, list[dict]]) -> str:
    splits = {r.get("split", "?") for runs in fams.values() for r in runs}
    if splits == {"TEST (human)"}:
        return ("All numbers are on the 275-message test set: 223 AI-written and 52 human-written messages, all labeled blind by the maintainer. "
                "Read the human-written column for the honest numbers; AI-written text is easier.")
    return ("**WARNING: these numbers are NOT on the human test set** (" + ", ".join(sorted(splits)) +
            "). Validation data is template/LLM-generated and much easier than real messages. Do not quote them as results.")


def source_table(fams: dict[str, list[dict]]) -> str:
    """Macro-F1 for the human-written part vs the AI-written part of the test set (empty string when there is one source only)."""
    srcs = sorted({s for runs in fams.values() for r in runs for s in r.get("by_source", {})})
    if not srcs:
        return ""
    head = ["Model"] + [f"{s} intent F1 / mood F1 (n)" for s in srcs]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, runs in sorted(fams.items()):
        cells = []
        for s in srcs:
            have = [r["by_source"][s] for r in runs if s in r.get("by_source", {})]
            cells.append(f"{_ms([h['intent']['macro_f1'] for h in have])} / {_ms([h['mood']['macro_f1'] for h in have])} ({have[0]['n']})" if have else "n/a")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
