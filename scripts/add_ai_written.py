"""Add the AI-written test candidates to data/human/submissions.jsonl, marked source="ai_written".

They are written by an AI assistant, not by people, and are kept apart from human-written messages so every result can be reported
for the whole set and for the human-written part separately. The intended labels stay in data/human/ai_intended.jsonl and are
never shown in the labeling app: you label blind, and agreement between your labels and the intended ones is reported.

    python scripts/add_ai_written.py
"""
from __future__ import annotations

import json
from pathlib import Path

from ruc.human.store import add_submission

H = Path(__file__).resolve().parents[1] / "data" / "human"


def main() -> None:
    n = skipped = 0
    intended = []
    for i, line in enumerate(x for x in (H / "ai_written_intended.txt").read_text(encoding="utf-8").splitlines() if x.strip()):
        intent, mood, text = line.split("|", 2)
        rec = add_submission(H / "submissions.jsonl", text, "ai_assistant", f"ai-{i:03d}", source="ai_written")
        if rec is None:
            skipped += 1
            continue
        intended.append({"id": rec["id"], "intent": intent, "mood": mood})
        n += 1
    (H / "ai_intended.jsonl").write_text("\n".join(json.dumps(r) for r in intended), encoding="utf-8")
    print({"added": n, "skipped": skipped})


if __name__ == "__main__":
    main()
