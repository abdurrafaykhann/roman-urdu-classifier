import json

from ruc.eval.errors import analyze, cues, noise_level, tag_error, to_markdown
from ruc.eval.metrics import evaluate
from ruc.eval.report import family, language_table, load_runs, split_warning, summary_table
from ruc.eval.ship import choose_ship


# ---------------- ship rule ----------------
def C(name, score, lat, size=100.0, expl=False):
    return {"name": name, "score": score, "latency_ms": lat, "size_mb": size, "explainable": expl}


def test_winner_is_best_score_within_budget():
    r = choose_ship([C("big", 0.9, 500), C("enc", 0.8, 40), C("tfidf", 0.6, 3)], 100)
    assert r["winner"] == "enc" and "big" in r["excluded"]


def test_ties_go_to_smaller_then_explainable():
    r = choose_ship([C("a", 0.80, 40, 1000), C("b", 0.795, 30, 100)], 100, 0.01)
    assert r["winner"] == "b"
    r = choose_ship([C("a", 0.80, 40, 100, False), C("b", 0.80, 30, 100, True)], 100)
    assert r["winner"] == "b"


def test_unmeasured_latency_and_empty_cases():
    r = choose_ship([C("groq", 0.95, None), C("enc", 0.7, 20)], 100)
    assert r["winner"] == "enc" and "groq" in r["excluded"]
    assert choose_ship([C("x", 0.9, 999)], 100)["winner"] is None
    assert choose_ship([], 100)["winner"] is None


def test_clear_best_beats_smaller_when_gap_exceeds_margin():
    assert choose_ship([C("big", 0.90, 80, 900), C("small", 0.70, 5, 1)], 100, 0.01)["winner"] == "big"


# ---------------- error analysis ----------------
def test_cues_and_noise():
    assert {"order_status", "complaint"} <= cues("mera order kahan hai, bakwas service")
    assert noise_level("Nhi chaiye kyaaa") >= 3 and noise_level("nahi chahiye") == 0


def test_tags():
    row = {"text": "wah kya service hai 3 ghante late", "intent": "complaint", "mood": "angry", "lang": "roman_urdu"}
    assert "sarcasm" in tag_error(row, {"intent": "other", "mood": "neutral"})
    row2 = {"text": "ok", "intent": "greeting_or_thanks", "mood": "happy", "lang": "english"}
    assert tag_error(row2, {"intent": "greeting_or_thanks", "mood": "neutral"}) == ["mood_only", "very_short"]
    row3 = {"text": "میرا آرڈر کہاں ہے", "intent": "order_status", "mood": "neutral", "lang": "urdu_script"}
    assert "urdu_script" in tag_error(row3, {"intent": "other", "mood": "neutral"})
    assert tag_error({"text": "a b c d e f", "intent": "other", "mood": "neutral", "lang": "english"}, {"intent": "order", "mood": "neutral"}) == ["other"]
    assert tag_error({**row2, "ambiguous": True}, {"intent": "order", "mood": "happy"})[0] == "label_ambiguous"


def test_analyze_counts_and_markdown():
    rows = [{"text": "mera order kahan hai", "intent": "order_status", "mood": "neutral", "lang": "roman_urdu"},
            {"text": "ok", "intent": "greeting_or_thanks", "mood": "happy", "lang": "english"},
            {"text": "fine one", "intent": "order", "mood": "neutral", "lang": "english"}]
    preds = [{"intent": "complaint", "mood": "neutral"}, {"intent": "greeting_or_thanks", "mood": "neutral"}, {"intent": "order", "mood": "neutral"}]
    rep = analyze(rows, preds)
    assert rep["errors"] == 2 and abs(rep["error_rate"] - 2 / 3) < 1e-9
    assert sum(rep["by_primary_cause"].values()) == 2 and rep["top_confusions"][0][1] == 1
    md = to_markdown(rep)
    assert "2 of 3" in md and "mera order kahan hai" in md
    assert analyze([], [])["errors"] == 0


# ---------------- report tables ----------------
def _metrics(name, i_f1, split="TEST (human)", lat=5.0):
    rows = [{"text": "t", "intent": "order", "mood": "neutral", "lang": "english"}] * 2
    preds = [{"intent": "order", "mood": "neutral"}, {"intent": "other" if i_f1 < 1 else "order", "mood": "neutral"}]
    m = evaluate(rows, preds, n_boot=5)
    m.update(model=name, split=split, latency={"median_ms": lat}, size_mb=1.0, usd_per_1k=0.001)
    return m


def test_family_and_tables(tmp_path):
    assert family("encoder-aug-s42") == "encoder-aug" and family("tfidf-lr") == "tfidf-lr"
    for s in (1, 2, 3):
        d = tmp_path / f"encoder-s{s}"
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps(_metrics(f"encoder-s{s}", 0.5 + s / 10)), encoding="utf-8")
    fams = load_runs(tmp_path)
    assert list(fams) == ["encoder"] and len(fams["encoder"]) == 3
    t = summary_table(fams)
    assert "| encoder | 3 |" in t and "±" in t
    assert "(2)" in language_table(fams)
    assert split_warning(fams).startswith("All numbers are on the 275-message test set")
    fams["encoder"][0]["split"] = "VAL (not the human test set)"
    assert "WARNING" in split_warning(fams)
