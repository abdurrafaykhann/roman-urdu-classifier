"""Parse the JSON an LLM emits: {"intent": ..., "mood": ...}. Never raises."""
from __future__ import annotations

import json
import re

from .labels import FALLBACK_INTENT, FALLBACK_MOOD, Prediction, is_intent, is_mood

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def _candidates(text: str):
    """Yield JSON object substrings: fenced blocks first, then every balanced {...} in order."""
    for m in _FENCE.finditer(text):
        yield m.group(1).strip()
    depth, start = 0, -1
    in_str = esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                yield text[start : i + 1]


def _norm(v: object) -> str:
    return v.strip().lower().replace(" ", "_").replace("-", "_") if isinstance(v, str) else ""


def parse_prediction(text: str | None) -> Prediction:
    """Return a Prediction. On any problem: valid=False with fallback labels and the reason in `error`."""
    if not text or not text.strip():
        return Prediction(FALLBACK_INTENT, FALLBACK_MOOD, False, "empty output")
    last_error = "no JSON object found"
    for cand in _candidates(text):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            last_error = "invalid JSON"
            continue
        if not isinstance(obj, dict):
            last_error = "JSON is not an object"
            continue
        intent, mood = _norm(obj.get("intent")), _norm(obj.get("mood"))
        if not is_intent(intent):
            last_error = f"bad intent: {obj.get('intent')!r}"
            continue
        if not is_mood(mood):
            last_error = f"bad mood: {obj.get('mood')!r}"
            continue
        return Prediction(intent, mood, True)
    return Prediction(FALLBACK_INTENT, FALLBACK_MOOD, False, last_error)


def to_json(intent: str, mood: str) -> str:
    """The exact strict string the LLM is trained to produce."""
    return json.dumps({"intent": intent, "mood": mood}, ensure_ascii=False, separators=(", ", ": "))
