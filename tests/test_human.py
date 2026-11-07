import pytest

from ruc.human.agreement import agreement_report, cohen_kappa
from ruc.human.cards import make_cards, write_cards_csv
from ruc.human.finalize import build_gold, floor_shortfalls, split_test_dev
from ruc.human.pii import find_pii, mask_pii
from ruc.human.store import add_submission, import_csv, latest_labels, next_item, read_jsonl, save_label
from ruc.labels import INTENTS, MOODS


def test_pii_detection():
    assert find_pii("call me on 0300-1234567") == ["phone"]
    assert find_pii("+92 300 1234567") == ["phone"]
    assert "email" in find_pii("mail a.b@x.com")
    assert find_pii("see https://x.com/y") == ["url"]
    assert "cnic" in find_pii("42101-1234567-1")
    assert find_pii("2 lb cake Rs 3200 for 12 people at 7 pm") == []
    assert mask_pii("call 03001234567 now") == "call <phone> now"


def test_kappa_known_values():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert abs(cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])) < 1e-9  # chance level
    assert cohen_kappa(["a", "a"], ["a", "a"]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa(["a"], [])


def test_agreement_report_uses_overlap_only():
    a = {"1": {"intent": "order", "mood": "neutral", "lang": "english"}, "2": {"intent": "other", "mood": "angry", "lang": "english"},
         "3": {"intent": "order", "mood": "happy", "lang": "english"}}
    b = {"1": {"intent": "order", "mood": "neutral", "lang": "english"}, "2": {"intent": "payment", "mood": "angry", "lang": "english"}}
    rep = agreement_report(a, b)
    assert rep["n"] == 2 and rep["mood"]["raw_agreement"] == 1.0 and rep["intent"]["raw_agreement"] == 0.5


def test_cards_cover_every_intent_and_never_contain_example_messages():
    cards = make_cards(180, seed=1)
    assert make_cards(180, seed=1) == cards
    counts = {i: sum(c["target_intent"] == i for c in cards) for i in INTENTS}
    assert set(counts.values()) == {20}
    assert {c["target_mood"] for c in cards} == set(MOODS)
    assert all("Situation:" in c["instruction"] and '"' not in c["instruction"] for c in cards)


def test_cards_csv(tmp_path):
    p = tmp_path / "c.csv"
    write_cards_csv(make_cards(9), p)
    assert p.read_text(encoding="utf-8-sig").splitlines()[0] == "card_id,instruction,message"


def test_submissions_reject_pii_and_dedupe_ids(tmp_path):
    p = tmp_path / "s.jsonl"
    assert add_submission(p, "  ", "ali") is None
    assert add_submission(p, "my number is 03001234567", "ali") is None
    r1 = add_submission(p, "cake kitne ka hai", "ali", "c1")
    r2 = add_submission(p, "cake  kitne ka hai", "ali", "c1")
    assert r1 == r2 and len(read_jsonl(p)) == 1


def test_import_csv(tmp_path):
    c = tmp_path / "f.csv"
    c.write_text("card_id,message,contributor\nc1,where is my order,sara\nc2,mail me x@y.com,sara\nc3,,sara\n", encoding="utf-8")
    out = tmp_path / "s.jsonl"
    assert import_csv(c, out) == {"imported": 1, "skipped_empty_or_pii": 2}


def test_labels_validation_and_resume(tmp_path):
    subs = [{"id": f"i{k}", "text": f"msg {k}", "contributor": "a", "card_id": f"c{k}"} for k in range(5)]
    lp = tmp_path / "l.jsonl"
    with pytest.raises(ValueError):
        save_label(lp, "i0", "me", "nonsense", "angry", "english")
    assert not lp.exists() or read_jsonl(lp) == []
    seen = []
    while (item := next_item(subs, latest_labels(lp), seed=1)) is not None:
        seen.append(item["id"])
        save_label(lp, item["id"], "me", "order", "neutral", "english")
    assert sorted(seen) == [s["id"] for s in subs]  # each once, no repeats, stops when done
    assert next_item(subs, latest_labels(lp), subset_ids={"i1"}) is None  # subset already labeled


def test_next_item_respects_subset(tmp_path):
    subs = [{"id": f"i{k}", "text": "t", "contributor": "a"} for k in range(4)]
    assert next_item(subs, {}, subset_ids={"i2"})["id"] == "i2"


def _gold(n=60):
    subs, labels = [], {}
    for k in range(n):
        sid = f"i{k}"
        subs.append({"id": sid, "text": f"unique text number {k * 7919 % 1000} {'abcdefghij'[k % 10] * 3}", "contributor": "a", "card_id": f"c{k}"})
        labels[sid] = {"id": sid, "intent": INTENTS[k % 9], "mood": MOODS[k % 4], "lang": "english"}
    return subs, labels


def test_build_gold_uses_edited_text_and_drops_pii():
    subs, labels = _gold(3)
    labels["i0"]["text"] = "fixed text"
    labels["i1"]["text"] = "call 03001234567"
    gold = build_gold(subs, labels)
    assert [g["id"] for g in gold] == ["i0", "i2"] and gold[0]["text"] == "fixed text"
    assert gold[0]["source"] == "human"


def test_split_test_dev_disjoint_and_shortfalls():
    subs, labels = _gold(90)
    splits, _ = split_test_dev(build_gold(subs, labels), 0.8, seed=2)
    ids = {n: {r["id"] for r in v} for n, v in splits.items()}
    assert not (ids["test"] & ids["dev"]) and len(ids["test"]) > len(ids["dev"]) > 0
    short = floor_shortfalls(splits["test"])
    assert set(short["intent"]) == set(INTENTS)  # tiny fixture: everything is below the floor
    assert floor_shortfalls([]) == {"intent": {i: 0 for i in INTENTS}, "mood": {m: 0 for m in MOODS}}


def test_source_is_stored_propagated_and_reported_separately(tmp_path):
    p = tmp_path / "s.jsonl"
    a = add_submission(p, "cake kitne ka hai", "sara", "c1")
    b = add_submission(p, "mera order kahan hai", "ai_assistant", "ai-001", source="ai_written")
    assert a["source"] == "human" and b["source"] == "ai_written"
    labels = {x["id"]: {"id": x["id"], "intent": "order", "mood": "neutral", "lang": "english"} for x in (a, b)}
    gold = build_gold(read_jsonl(p), labels)
    assert {g["source"] for g in gold} == {"human", "ai_written"}
    from ruc.eval.metrics import evaluate

    preds = [{"intent": "order", "mood": "neutral"}] * 2
    res = evaluate(gold, preds, n_boot=5)
    assert set(res["by_source"]) == {"human", "ai_written"} and res["by_source"]["human"]["n"] == 1
    assert "by_source" not in evaluate(gold[:1], preds[:1], n_boot=5)  # one source only: no split table
