import hashlib

import pytest

from ruc.data.dedupe import canonical, dedupe, drop_matches_of, near_duplicate_pairs, shingles
from ruc.data.split import (
    LeakageError,
    assert_no_leakage,
    balance_table,
    class_balance,
    group_split,
    leakage_report,
    nearest_neighbour_report,
)


def make_rows(n_groups=40, per=5):
    rows = []
    intents = ["order", "payment", "complaint", "other"]
    moods = ["neutral", "angry"]
    for g in range(n_groups):
        for k in range(per):
            rows.append({"text": hashlib.sha1(f"{g}-{k}".encode()).hexdigest(), "intent": intents[g % 4],
                         "mood": moods[(g // 4) % 2], "lang": "english", "scenario_id": f"s{g}"})
    return rows


# ---- dedupe ----
def test_canonical_ignores_case_punctuation_spelling_variants():
    assert canonical("Nhi chahiye!!") == canonical("nahi  chahiye")
    assert canonical("Kyaaa?") == "kya"


def test_exact_and_near_duplicates_removed_keep_first():
    rows = [
        {"text": "mujhe 2 lb chocolate cake chahiye kal"},
        {"text": "Mujhe 2 lb chocolate cake chahiye kal!!"},  # exact after canonicalization
        {"text": "mujhe 2 lb chocolate cake chahiye kal ke liye"},  # near duplicate
        {"text": "where is my order from yesterday evening"},
    ]
    kept, rep = dedupe(rows, 0.7)
    assert [r["text"] for r in kept] == [rows[0]["text"], rows[3]["text"]]
    assert rep["exact_removed"] == 1 and rep["near_removed"] == 1 and rep["kept"] == 2


def test_distinct_messages_are_not_near_duplicates():
    texts = ["cake kitne ka hai", "mera order kahan hai", "delivery to Clifton", "I want to cancel"]
    assert near_duplicate_pairs(texts, 0.8) == []
    assert shingles("ab") and shingles("")


def test_drop_matches_of_reference():
    train = [{"text": "where is my order please"}, {"text": "price of black forest cake"}]
    ref = [{"text": "Where is my order, please?"}]
    kept, n = drop_matches_of(train, ref)
    assert n == 1 and kept == [train[1]]
    assert drop_matches_of(train, []) == (train, 0)


# ---- group split ----
def test_group_split_never_splits_a_group_and_is_reproducible():
    rows = make_rows()
    s1 = group_split(rows, {"train": 0.8, "val": 0.2}, seed=3)
    s2 = group_split(rows, {"train": 0.8, "val": 0.2}, seed=3)
    assert s1 == s2
    assert sum(len(v) for v in s1.values()) == len(rows)
    g = {k: {r["scenario_id"] for r in v} for k, v in s1.items()}
    assert not (g["train"] & g["val"])
    assert abs(len(s1["val"]) / len(rows) - 0.2) < 0.1
    assert group_split(rows, {"train": 0.8, "val": 0.2}, seed=4) != s1


def test_group_split_is_stratified():
    rows = make_rows(80)
    s = group_split(rows, {"train": 0.75, "val": 0.25}, seed=1)
    for intent in {"order", "payment", "complaint", "other"}:
        share = sum(r["intent"] == intent for r in s["val"]) / max(sum(r["intent"] == intent for r in rows), 1)
        assert 0.1 < share < 0.45, (intent, share)


def test_group_split_three_ways_and_bad_fractions():
    s = group_split(make_rows(), {"train": 0.6, "val": 0.2, "dev": 0.2}, seed=1)
    assert all(len(v) > 0 for v in s.values())
    with pytest.raises(ValueError):
        group_split(make_rows(), {"train": 0.5, "val": 0.2})


def test_rows_without_group_become_singletons():
    rows = [{"text": f"t{i}", "intent": "order", "mood": "neutral"} for i in range(20)]
    s = group_split(rows, {"train": 0.5, "val": 0.5}, seed=1)
    assert len(s["train"]) + len(s["val"]) == 20 and s["train"] and s["val"]


# ---- leakage check ----
def test_clean_splits_pass():
    s = group_split(make_rows(), {"train": 0.8, "val": 0.2}, seed=1)
    assert assert_no_leakage(s)["ok"]


def test_leaky_fixture_fails_on_each_kind_of_leak():
    base = [{"text": "mujhe cake chahiye kal ke liye", "scenario_id": "a"}, {"text": "delivery free hai kya", "scenario_id": "b"}]
    exact = {"train": base, "test": [{"text": "Mujhe cake chahiye kal ke liye!", "scenario_id": "z"}]}
    near = {"train": base, "test": [{"text": "mujhe cake chahiye kal ke liye please", "scenario_id": "z"}]}
    grp = {"train": base, "val": [{"text": "something completely different here", "scenario_id": "a"}]}
    for leaky in (exact, near, grp):
        with pytest.raises(LeakageError):
            assert_no_leakage(leaky, 0.7)
        assert leakage_report(leaky, 0.7)["ok"] is False


def test_report_counts_kinds():
    base = [{"text": "mujhe cake chahiye kal ke liye", "scenario_id": "a"}]
    rep = leakage_report({"train": base, "test": [{"text": "mujhe cake chahiye kal ke liye", "scenario_id": "a"}]}, 0.7)
    e = rep["pairs"]["train|test"]
    assert e["exact"] == 1 and e["shared_groups"] == 1


def test_nearest_neighbour_report_orders_by_similarity():
    rep = nearest_neighbour_report(["where is my order", "zzz qqq xxx"], ["where is my order today", "price of cake"], top=2)
    assert rep[0]["query"] == "where is my order" and rep[0]["jaccard"] > rep[1]["jaccard"]


# ---- balance reports ----
def test_class_balance_and_table():
    rows = make_rows(8, 2)
    cb = class_balance(rows)
    assert cb["n"] == 16 and sum(cb["intent"].values()) == 16
    s = group_split(rows, {"train": 0.5, "val": 0.5}, seed=1)
    t = balance_table(s, "intent")
    assert "TOTAL" in t and "order" in t
