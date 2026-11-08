"""Build reports/results.md from runs/*/metrics.json: summary, per-language, error analysis for the best model, ship decision.

    python scripts/make_report.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ruc.eval.errors import analyze, to_markdown
from ruc.eval.report import language_table, load_runs, source_table, split_warning, summary_table
from ruc.eval.ship import choose_ship

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency-budget-ms", type=float, default=100.0)
    args = ap.parse_args()
    fams = load_runs(ROOT / "runs")
    if not fams:
        raise SystemExit("no runs/*/metrics.json yet")
    cands = []
    for name, runs in fams.items():
        lat = [r["latency"]["median_ms"] for r in runs if r.get("latency") and r["latency"].get("median_ms") is not None]
        score = sum(r["intent"]["macro_f1"] + r["mood"]["macro_f1"] for r in runs) / (2 * len(runs))
        cands.append({"name": name, "score": score, "latency_ms": (sum(lat) / len(lat)) if lat else None,
                      "size_mb": next((r["size_mb"] for r in runs if r.get("size_mb")), None), "explainable": name.startswith(("encoder", "tfidf"))})
    decision = choose_ship(cands, args.latency_budget_ms)
    md = ["# Results", "", split_warning(fams), "", "## Summary (mean ± std over seeds)", "", summary_table(fams), "",
          "## Intent macro-F1 by language (n = messages)", "", language_table(fams, "intent"), "",
          "## Mood macro-F1 by language", "", language_table(fams, "mood"), "",
          "## Human-written vs AI-written test messages", "", source_table(fams) or "(only one source in these runs)", "", "## Ship decision", "",
          f"Rule (fixed in PLAN.md): best mean macro-F1 among models under {args.latency_budget_ms:.0f} ms CPU/message; ties go to the smaller model.", "",
          f"**Winner: {decision['winner']}** ({decision['reason']}).", ""]
    md += [f"- excluded {k}: {v}" for k, v in decision["excluded"].items()]
    if not any(n.startswith(("encoder", "lora")) for n in fams):
        md += ["", "**Provisional.** The encoder and LoRA models have not been trained yet, so this winner is only the best of what exists and will change."]
    best = decision["winner"] or max(cands, key=lambda c: c["score"])["name"]
    pred_file = next(iter(sorted((ROOT / "runs").glob(f"{best}-s*/predictions.jsonl"))), None)
    if pred_file:
        data = [json.loads(x) for x in pred_file.read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = [{k: d[k] for k in ("text", "intent", "mood", "lang")} for d in data]
        preds = [{"intent": d["pred_intent"], "mood": d["pred_mood"]} for d in data]
        md += ["", to_markdown(analyze(rows, preds), f"Error analysis: {best}")]
    out = ROOT / "reports" / "results.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:14]))


if __name__ == "__main__":
    main()
