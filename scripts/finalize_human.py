"""Build the human test and dev sets, report class balance, shortfalls and inter-annotator agreement.

    python scripts/make_cards.py                                   # cards for volunteers (csv + used by collect_app)
    python scripts/finalize_human.py --primary me --second friend
    python scripts/finalize_human.py --primary me --pick-second 100   # writes data/human/second_pass_ids.txt
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ruc.data.public import write_jsonl
from ruc.data.split import balance_table
from ruc.human.agreement import agreement_report
from ruc.human.finalize import build_gold, floor_shortfalls, split_test_dev, summary
from ruc.human.store import latest_labels, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "data" / "human"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--second", default=None)
    ap.add_argument("--pick-second", type=int, default=0, help="write ids for a second annotator and exit")
    ap.add_argument("--dev-frac", type=float, default=0.2)
    args = ap.parse_args()
    subs = read_jsonl(H / "submissions.jsonl")
    prim = latest_labels(H / f"labels_{args.primary}.jsonl")
    if args.pick_second:
        ids = random.Random(5).sample(sorted(prim), min(args.pick_second, len(prim)))
        (H / "second_pass_ids.txt").write_text("\n".join(ids), encoding="utf-8")
        print(f"wrote {len(ids)} ids")
        return
    gold = build_gold(subs, prim)
    splits, dd = split_test_dev(gold, 1 - args.dev_frac)
    for name, rows in splits.items():
        write_jsonl(rows, H / f"{name}.jsonl")
    rep = {"submissions": len(subs), "labeled": len(prim), "gold": len(gold), "dedupe": dd, "balance": summary(splits),
           "floor_shortfalls_test": floor_shortfalls(splits["test"])}
    if args.second:
        rep["agreement"] = agreement_report(prim, latest_labels(H / f"labels_{args.second}.jsonl"))
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "human_sets.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    for key in ("intent", "mood", "lang"):
        print(balance_table(splits, key), "\n")
    print(json.dumps({k: rep[k] for k in rep if k != "balance"}, indent=1))


if __name__ == "__main__":
    main()
