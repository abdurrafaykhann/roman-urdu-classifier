import json

import numpy as np
import pytest

from ruc.eval.cost import api_per_1k, approx_tokens, self_hosted_per_1k
from ruc.eval.metrics import (
    accuracy,
    aggregate_seeds,
    bootstrap_ci,
    confusion,
    evaluate,
    macro_f1,
    markdown_table,
    measure_latency,
    per_class,
    summary_row,
)
from ruc.labels import INTENTS, MOODS
from ruc.models.prompting import GUIDE, PromptClassifier, few_shot_system, select_few_shot
from ruc.models.tfidf import TfidfClassifier
from ruc.parse import to_json


# ---------------- metrics ----------------
def test_macro_f1_hand_computed():
    yt = ["a", "a", "b", "b"]
    yp = ["a", "b", "b", "b"]
    # a: P=1 R=.5 F=2/3 ; b: P=2/3 R=1 F=.8 ; macro = (0.6667+0.8)/2
    assert abs(macro_f1(yt, yp, ["a", "b"]) - (2 / 3 + 0.8) / 2) < 1e-9
    assert accuracy(yt, yp) == 0.75


def test_macro_f1_ignores_classes_absent_from_gold():
    assert macro_f1(["a", "a"], ["a", "a"], ["a", "b", "c"]) == 1.0
    # but a wrong prediction into an absent class still hurts the gold class
    assert macro_f1(["a", "a"], ["a", "c"], ["a", "b", "c"]) < 1.0


def test_per_class_and_confusion():
    yt, yp = ["a", "b", "b"], ["a", "a", "b"]
    pc = per_class(yt, yp, ["a", "b"])
    assert pc["a"]["precision"] == 0.5 and pc["b"]["recall"] == 0.5 and pc["b"]["support"] == 2
    assert confusion(yt, yp, ["a", "b"]).tolist() == [[1, 0], [1, 1]]


def test_bootstrap_ci_brackets_point_estimate_and_is_seeded():
    rng = np.random.RandomState(0)
    yt = rng.choice(["a", "b", "c"], 200).tolist()
    yp = [t if rng.rand() < 0.8 else "a" for t in yt]
    lo, hi = bootstrap_ci(yt, yp, ["a", "b", "c"], 300, seed=1)
    pt = macro_f1(yt, yp, ["a", "b", "c"])
    assert lo <= pt <= hi and hi - lo < 0.2
    assert bootstrap_ci(yt, yp, ["a", "b", "c"], 300, seed=1) == (lo, hi)
    assert bootstrap_ci([], [], ["a"]) == (0.0, 0.0)


def _rows_preds():
    rows = [{"text": "t", "intent": i, "mood": m, "lang": lg} for i, m, lg in [
        ("order", "neutral", "english"), ("payment", "angry", "roman_urdu"), ("other", "happy", "urdu_script"), ("order", "unhappy", "mixed")]]
    preds = [{"intent": "order", "mood": "neutral", "valid": True}, {"intent": "payment", "mood": "unhappy", "valid": True},
             {"intent": "order", "mood": "happy", "valid": False}, {"intent": "order", "mood": "unhappy", "valid": True}]
    return rows, preds


def test_evaluate_structure_and_language_split():
    rows, preds = _rows_preds()
    r = evaluate(rows, preds, n_boot=50)
    assert r["n"] == 4 and r["intent"]["accuracy"] == 0.75 and r["mood"]["accuracy"] == 0.75
    assert r["exact_match_both"] == 0.5 and r["json_valid_rate"] == 0.75
    assert set(r["by_lang"]) == {"english", "roman_urdu", "urdu_script", "mixed"}
    assert r["by_lang"]["urdu_script"]["intent"]["accuracy"] == 0.0
    assert len(r["intent"]["confusion"]) == len(INTENTS) and len(r["mood"]["confusion"][0]) == len(MOODS)
    assert json.dumps(r)  # serialisable
    with pytest.raises(ValueError):
        evaluate(rows, preds[:2])


def test_aggregate_seeds_and_table():
    rows, preds = _rows_preds()
    r = evaluate(rows, preds, n_boot=10)
    agg = aggregate_seeds([r, r, r])
    assert agg["runs"] == 3 and agg["intent"]["accuracy"]["std"] == 0.0
    assert aggregate_seeds([r])["intent"]["accuracy"]["std"] == 0.0
    t = markdown_table([summary_row("m", r, {"median_ms": 3.2}, 1.5, 0.01), summary_row("n", r)])
    assert t.count("\n") == 3 and "n/a" in t


def test_measure_latency_counts_and_skips_warmup():
    calls = []
    out = measure_latency(lambda t: calls.append(t), ["a"] * 10, warmup=3)
    assert out["n"] == 10 and len(calls) == 13 and out["p95_ms"] >= out["median_ms"] >= 0


def test_cost_formulas():
    assert abs(self_hosted_per_1k(100, 3.6) - 0.1) < 1e-9  # 0.1 s * $0.001/s * 1000
    assert abs(api_per_1k(1000, 10, {"in": 1.0, "out": 2.0}) - 1.02) < 1e-9
    assert approx_tokens("abcdefgh") == 2 and approx_tokens("") == 1


# ---------------- TF-IDF baseline ----------------
def _train():
    base = {
        "order": ["mujhe cake chahiye", "order karna hai", "I want to order a cake", "confirm my order please", "2 pizza chahiye bhai"],
        "order_status": ["mera order kahan hai", "where is my order", "order kitni der mein ayega", "status of my order", "rider kahan hai"],
        "payment": ["card se payment hoga", "send account number", "jazzcash number do", "can I pay by card", "advance kitna dena hai"],
    }
    rows = []
    for intent, texts in base.items():
        for t in texts:
            for mood, pre in (("neutral", ""), ("angry", "bakwas service!!! ")):
                rows.append({"text": pre + t, "intent": intent, "mood": mood})
    return rows


def test_tfidf_learns_and_is_deterministic(tmp_path):
    rows = _train()
    m1 = TfidfClassifier(seed=1).fit(rows)
    m2 = TfidfClassifier(seed=1).fit(rows)
    texts = ["mera order kahan hai", "bakwas service!!! card se payment hoga"]
    p1, p2 = m1.predict(texts), m2.predict(texts)
    assert [(p["intent"], p["mood"]) for p in p1] == [(p["intent"], p["mood"]) for p in p2]
    assert p1[0]["intent"] == "order_status" and p1[1]["mood"] == "angry"
    assert abs(sum(p1[0]["intent_proba"].values()) - 1) < 1e-6
    assert all(p["valid"] for p in p1)
    m1.save(tmp_path / "m.pkl")
    assert TfidfClassifier.load(tmp_path / "m.pkl").predict(texts)[0]["intent"] == "order_status"
    assert m1.size_mb() > 0


def test_tfidf_normalizer_toggle_changes_features():
    rows = _train()
    a = TfidfClassifier(use_normalizer=True).fit(rows)
    b = TfidfClassifier(use_normalizer=False).fit(rows)
    assert a._prep(["Nhi chahiye"]) == ["nahi chahiye"] and b._prep(["Nhi chahiye"]) == ["nhi chahiye"]


# ---------------- prompting ----------------
class FakeLLM:
    model = "fake"

    def __init__(self, reply):
        self.reply, self.seen = reply, []

    def complete(self, system, prompt):
        self.seen.append((system, prompt))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_select_few_shot_is_train_only_deterministic_and_diverse():
    rows = [{"text": f"{i} {m} {lg}", "intent": i, "mood": m, "lang": lg} for i in INTENTS for m in MOODS for lg in ("english", "roman_urdu")]
    a, b = select_few_shot(rows, 3, seed=1), select_few_shot(rows, 3, seed=1)
    assert a == b and len(a) == 27
    assert {r["intent"] for r in a} == set(INTENTS)
    for i in INTENTS:
        picks = [r for r in a if r["intent"] == i]
        assert len({(r["mood"], r["lang"]) for r in picks}) == len(picks)


def test_prompt_classifier_zero_and_few():
    c = PromptClassifier(FakeLLM('{"intent": "payment", "mood": "angry"}'), "zero")
    out = c.predict(["card se payment?"])
    assert out[0]["intent"] == "payment" and out[0]["mood"] == "angry" and out[0]["valid"]
    assert c.client.seen[0][0] == GUIDE and "card se payment?" in c.client.seen[0][1]
    ex = [{"text": "hi", "intent": "greeting_or_thanks", "mood": "neutral"}]
    f = PromptClassifier(FakeLLM('{"intent": "other", "mood": "neutral"}'), "few", ex)
    assert to_json("greeting_or_thanks", "neutral") in few_shot_system(ex)
    assert f.predict(["x"])[0]["valid"]
    with pytest.raises(ValueError):
        PromptClassifier(FakeLLM(""), "few")
    with pytest.raises(ValueError):
        PromptClassifier(FakeLLM(""), "weird")


def test_prompt_classifier_failures_are_counted_not_raised():
    bad = PromptClassifier(FakeLLM("I think it is an order"), "zero").predict(["x"])[0]
    assert bad["valid"] is False and (bad["intent"], bad["mood"]) == ("other", "neutral")
    boom = PromptClassifier(FakeLLM(RuntimeError("network down")), "zero").predict(["x"])[0]
    assert boom["valid"] is False and "network down" in boom["error"]
