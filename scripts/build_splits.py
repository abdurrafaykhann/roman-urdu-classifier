"""Merge synthetic data, dedupe, split by scenario, check leakage, report class balance.

    python scripts/build_splits.py
    python scripts/build_splits.py --sources synthetic_groq synthetic_templates

If data/human/test.jsonl and dev.jsonl exist (M4), any training row that resembles them is removed, and leakage against
them is checked too. Writes data/processed/{train,val}.jsonl and reports/splits.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ruc.data.dedupe import dedupe, drop_matches_of
from ruc.data.public import write_jsonl
from ruc.data.split import (
    assert_no_leakage,
    balance_table,
    class_balance,
    group_split,
    nearest_neighbour_report,
)

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=None, help="file stems in data/interim (default: all synthetic_*.jsonl)")
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    interim = ROOT / "data" / "interim"
    stems = args.sources or sorted(p.stem for p in interim.glob("synthetic_*.jsonl"))
    rows = [r for s in stems for r in read(interim / f"{s}.jsonl")]
    if not rows:
        raise SystemExit("no synthetic data; run scripts/generate.py first")
    kept, dd = dedupe(rows, args.threshold)
    human = {n: read(ROOT / "data" / "human" / f"{n}.jsonl") for n in ("dev", "test")}
    removed_for_human = 0
    for ref in human.values():
        kept, k = drop_matches_of(kept, ref, args.threshold)
        removed_for_human += k
    splits = group_split(kept, {"train": 1 - args.val_frac, "val": args.val_frac}, seed=args.seed)
    check = dict(splits)
    check.update({n: v for n, v in human.items() if v})
    leak = assert_no_leakage(check, args.threshold)
    proc = ROOT / "data" / "processed"
    for name, r in splits.items():
        write_jsonl(r, proc / f"{name}.jsonl")
    lines = ["# Split report", "", f"sources: {stems}", f"dedupe: {json.dumps(dd)}", f"removed because they resemble human dev/test: {removed_for_human}",
             f"leakage check: ok={leak['ok']}", ""]
    for key in ("intent", "mood", "lang", "source"):
        lines += [f"## {key}", "```", balance_table({**splits, **{n: v for n, v in human.items() if v}}, key), "```", ""]
    if human["test"]:
        lines += ["## test messages closest to a training message", "```",
                  *[f"{r['jaccard']:.2f}  {r['query']!r} ~ {r['nearest']!r}" for r in nearest_neighbour_report(
                      [x["text"] for x in human["test"]], [x["text"] for x in splits["train"]])], "```"]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "splits.md").write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "reports" / "splits.json").write_text(json.dumps({n: class_balance(r) for n, r in splits.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines[:6]))
    print(balance_table(splits, "intent"))


if __name__ == "__main__":
    main()
