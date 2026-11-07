"""Run scenarios through an LLM client and write labeled synthetic messages. Resumable: finished scenario ids are skipped."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..lang import detect_language, script_ratios
from .llm import LLMClient, RateLimitExhausted
from .scenarios import SYSTEM, Scenario, build_prompt


def parse_message_list(text: str) -> list[str]:
    """Extract a JSON array of strings from model output (tolerates fences and chatter). Returns [] on failure."""
    if not text:
        return []
    cands = [m.group(1) for m in re.finditer(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)]
    a, b = text.find("["), text.rfind("]")
    if a != -1 and b > a:
        cands.append(text[a : b + 1])
    for c in cands:
        try:
            arr = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(arr, list):
            return [x.strip() for x in arr if isinstance(x, str) and x.strip()]
    return _salvage(text)


def _salvage(text: str) -> list[str]:
    """Output cut off mid-array (token limit): keep the complete string items before the cut."""
    a = text.find("[")
    if a == -1:
        return []
    out = []
    for m in re.finditer(r'"((?:[^"\\]|\\.)*)"', text[a + 1 :]):
        try:
            v = json.loads(f'"{m.group(1)}"')
        except json.JSONDecodeError:
            continue
        if v.strip():
            out.append(v.strip())
    return out


def accept_message(text: str, requested_lang: str) -> tuple[bool, str]:
    """Cheap sanity filter for generated messages. Returns (ok, reason)."""
    if not 2 <= len(text) <= 500:
        return False, "length"
    if re.search(r"https?://|\+?\d{10,}", text):
        return False, "url_or_phone"
    ratios = script_ratios(text)
    if requested_lang == "urdu_script" and ratios["arabic"] < 0.3:
        return False, "not_urdu_script"
    if requested_lang in ("english", "roman_urdu") and ratios["arabic"] > 0.3:
        return False, "unexpected_urdu_script"
    return True, ""


def done_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    ids = set()
    for line in out_path.read_text(encoding="utf-8").splitlines():
        try:
            ids.add(json.loads(line)["scenario_id"])
        except (json.JSONDecodeError, KeyError):
            continue
    return ids


def generate(scenarios: list[Scenario], client: LLMClient, out_path: str | Path, n_per_call: int = 15, max_calls: int | None = None,
             source: str = "synthetic") -> dict:
    """Append messages to out_path. Stops cleanly (returns stats) when the provider's quota is exhausted."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(out)
    stats = {"scenarios_done": 0, "messages": 0, "rejected": 0, "empty_calls": 0, "stopped": ""}
    calls = 0
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for s in scenarios:
            if s.scenario_id in finished:
                continue
            if max_calls is not None and calls >= max_calls:
                stats["stopped"] = "max_calls"
                break
            try:
                raw = client.complete(SYSTEM, build_prompt(s, n_per_call))
            except RateLimitExhausted as e:
                stats["stopped"] = f"rate_limit: {e}"
                break
            calls += 1
            msgs = parse_message_list(raw)
            if not msgs:
                stats["empty_calls"] += 1
                continue
            kept = 0
            for m in msgs:
                ok, _why = accept_message(m, s.lang)
                if not ok:
                    stats["rejected"] += 1
                    continue
                rec = {"text": m, "intent": s.intent, "mood": s.mood, "lang_requested": s.lang, "lang": detect_language(m),
                       "style": s.style, "scenario_id": s.scenario_id, "source": source, "model": getattr(client, "model", "")}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
            f.flush()
            stats["messages"] += kept
            stats["scenarios_done"] += 1
    return stats
