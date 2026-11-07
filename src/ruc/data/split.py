"""Group-aware stratified splitting, class-balance reports and the train/val/dev/test leakage check."""
from __future__ import annotations

import random
from collections import Counter, defaultdict

from .dedupe import canonical, jaccard, near_duplicate_pairs, shingles


class LeakageError(AssertionError):
    pass


def group_split(rows: list[dict], fractions: dict[str, float], seed: int = 13, group_key: str = "scenario_id") -> dict[str, list[dict]]:
    """Split by group so that no group appears in two splits. Stratified on each group's majority (intent, mood).

    fractions: e.g. {"train": 0.88, "val": 0.12}. Rows without a group key become their own group.
    """
    if abs(sum(fractions.values()) - 1) > 1e-6:
        raise ValueError("fractions must sum to 1")
    groups: dict[str, list[dict]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[str(r.get(group_key) or f"_row{i}")].append(r)
    strata: dict[tuple, list[str]] = defaultdict(list)
    for gid, members in groups.items():
        maj = Counter((m["intent"], m["mood"]) for m in members).most_common(1)[0][0]
        strata[maj].append(gid)
    rng = random.Random(seed)
    names = list(fractions)
    assign: dict[str, str] = {}
    for key in sorted(strata):
        gids = sorted(strata[key])
        rng.shuffle(gids)
        stratum_rows = sum(len(groups[g]) for g in gids)
        got = {n: 0 for n in names}
        for gid in gids:
            # Within each stratum, put the group into the split furthest below its target share (largest split first on ties).
            deficit = {n: fractions[n] * stratum_rows - got[n] for n in names}
            pick = max(names, key=lambda n: (deficit[n], fractions[n]))
            assign[gid] = pick
            got[pick] += len(groups[gid])
    out: dict[str, list[dict]] = {n: [] for n in names}
    for gid in sorted(groups):
        out[assign[gid]].extend(groups[gid])
    return out


def class_balance(rows: list[dict]) -> dict:
    n = len(rows)
    intents, moods, langs = (Counter(r.get(k) for r in rows) for k in ("intent", "mood", "lang"))
    return {"n": n, "intent": dict(intents), "mood": dict(moods), "lang": dict(langs),
            "intent_x_mood": {f"{a}|{b}": c for (a, b), c in Counter((r["intent"], r["mood"]) for r in rows).items()}}


def balance_table(splits: dict[str, list[dict]], key: str) -> str:
    """Plain-text table of counts and percentages of `key` per split."""
    labels = sorted({r.get(key) for rows in splits.values() for r in rows}, key=str)
    head = f"{key:<22}" + "".join(f"{name:>16}" for name in splits)
    lines = [head, "-" * len(head)]
    for lab in labels:
        cells = []
        for rows in splits.values():
            c = sum(r.get(key) == lab for r in rows)
            cells.append(f"{c:>7} ({100 * c / max(len(rows), 1):4.1f}%)")
        lines.append(f"{str(lab):<22}" + "".join(f"{c:>16}" for c in cells))
    lines.append(f"{'TOTAL':<22}" + "".join(f"{len(r):>16}" for r in splits.values()))
    return "\n".join(lines)


def leakage_report(splits: dict[str, list[dict]], threshold: float = 0.8, group_key: str = "scenario_id") -> dict:
    """Compare every pair of splits: shared groups, identical canonical texts, near-duplicate pairs (Jaccard on char 4-grams)."""
    names = list(splits)
    report: dict = {"pairs": {}, "ok": True}
    canon = {n: {canonical(r["text"]) for r in rows} for n, rows in splits.items()}
    groups = {n: {r.get(group_key) for r in rows if r.get(group_key)} for n, rows in splits.items()}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            exact = canon[a] & canon[b]
            shared_groups = groups[a] & groups[b]
            ta, tb = splits[a], splits[b]
            near = []
            if ta and tb:
                # near duplicates across the two splits: run LSH on the union, keep pairs that straddle the split boundary
                texts = [r["text"] for r in ta] + [r["text"] for r in tb]
                for x, y, jac in near_duplicate_pairs(texts, threshold):
                    if (x < len(ta)) != (y < len(ta)):
                        near.append({"a": texts[x], "b": texts[y], "jaccard": round(jac, 3)})
            entry = {"exact": len(exact), "near": len(near), "shared_groups": len(shared_groups),
                     "examples": near[:3] + [{"exact": e} for e in list(exact)[:3]]}
            report["pairs"][f"{a}|{b}"] = entry
            if exact or near or shared_groups:
                report["ok"] = False
    return report


def nearest_neighbour_report(queries: list[str], pool: list[str], top: int = 10) -> list[dict]:
    """For each query, the most similar pool text by char-4-gram Jaccard. Highest-similarity queries first."""
    ps = [shingles(t) for t in pool]
    out = []
    for q in queries:
        qs = shingles(q)
        best = max(range(len(pool)), key=lambda i: jaccard(qs, ps[i])) if pool else None
        if best is not None:
            out.append({"query": q, "nearest": pool[best], "jaccard": round(jaccard(qs, ps[best]), 3)})
    return sorted(out, key=lambda r: -r["jaccard"])[:top]


def assert_no_leakage(splits: dict[str, list[dict]], threshold: float = 0.8) -> dict:
    rep = leakage_report(splits, threshold)
    if not rep["ok"]:
        bad = {k: v for k, v in rep["pairs"].items() if v["exact"] or v["near"] or v["shared_groups"]}
        raise LeakageError(f"leakage between splits: {bad}")
    return rep
