"""Common model interface and data helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol


class Classifier(Protocol):
    name: str

    def predict(self, texts: list[str]) -> list[dict]:
        """One dict per text: {"intent", "mood", "valid"} plus optional "intent_proba"/"mood_proba" dicts."""
        ...


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
