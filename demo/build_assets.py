"""Rebuild everything the Vercel demo needs from the main project (run from the repo root):

    python demo/build_assets.py

1. copies the few modules the API imports into demo/api/ruc (so the demo deploys on its own)
2. retrains the TF-IDF + logistic regression model on data/processed/train.jsonl and saves demo/api/model/tfidf.pkl
3. writes the few-shot system prompt (guide + 27 training examples) to demo/api/model/fewshot_system.txt
4. checks the retrained model on the human-labeled test set, so the numbers on the page stay honest
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
sys.path.insert(0, str(ROOT / "src"))

from ruc.eval.metrics import evaluate  # noqa: E402
from ruc.models.base import load_jsonl  # noqa: E402
from ruc.models.prompting import few_shot_system, select_few_shot  # noqa: E402
from ruc.models.tfidf import TfidfClassifier  # noqa: E402

VENDORED = ["labels.py", "parse.py", "normalize.py", "lang.py", "models/tfidf.py"]


def vendor() -> None:
    target = DEMO / "core" / "ruc"
    if target.exists():
        shutil.rmtree(target)
    (target / "models").mkdir(parents=True)
    (target / "__init__.py").write_text('"""Minimal copy of the ruc package used by the demo API (made by demo/build_assets.py)."""\n', encoding="utf-8")
    (target / "models" / "__init__.py").write_text("", encoding="utf-8")
    for rel in VENDORED:
        shutil.copy(ROOT / "src" / "ruc" / rel, target / rel)


def main() -> None:
    vendor()
    train = load_jsonl(ROOT / "data" / "processed" / "train.jsonl")
    model = TfidfClassifier(seed=13, name="tfidf-demo").fit(train)
    out = DEMO / "core" / "model"
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "tfidf.pkl")
    (out / "fewshot_system.txt").write_text(few_shot_system(select_few_shot(train)), encoding="utf-8")

    test = load_jsonl(ROOT / "data" / "human" / "test.jsonl")
    res = evaluate(test, model.predict([r["text"] for r in test]))
    print(f"TF-IDF on the {len(test)}-message test set: intent macro-F1 {res['intent']['macro_f1']:.3f}, mood macro-F1 {res['mood']['macro_f1']:.3f} "
          f"(README says 0.693 / 0.645)")
    print(f"model size {(out / 'tfidf.pkl').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
