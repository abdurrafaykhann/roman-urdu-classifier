from ruc.data.public import dedupe_exact, load_uci_roman_urdu, stats, write_jsonl


def _csv(tmp_path, body):
    p = tmp_path / "x.csv"
    p.write_text(body, encoding="utf-8")
    return p


def test_load_maps_sentiment_and_skips_bad_rows(tmp_path):
    p = _csv(
        tmp_path,
        "wah kya baat hai,Positive,\n"
        "theek hai,Neutral,\n"
        "bohat bura,Negative,\n"
        "typo row,Neative,\n"
        ",Positive,\n"
        "unknown label,Mixed,\n"
        "only one column\n",
    )
    rows = load_uci_roman_urdu(p)
    assert [r["mood_weak"] for r in rows] == ["happy", "neutral", "unhappy", "unhappy"]
    assert rows[3]["sentiment"] == "negative"
    assert all(r["source"] == "uci_roman_urdu" for r in rows)
    assert all("angry" != r["mood_weak"] for r in rows)  # sentiment cannot tell us about anger


def test_dedupe_is_case_and_space_insensitive():
    rows = [{"text": "Wah  kya"}, {"text": "wah kya"}, {"text": "other"}]
    assert len(dedupe_exact(rows)) == 2


def test_stats_and_write(tmp_path):
    rows = [
        {"text": "a b", "mood_weak": "happy", "lang": "english"},
        {"text": "c", "mood_weak": "neutral", "lang": "roman_urdu"},
    ]
    s = stats(rows)
    assert s["n"] == 2 and s["mood_weak"] == {"happy": 1, "neutral": 1}
    write_jsonl(rows, tmp_path / "sub" / "o.jsonl")
    assert (tmp_path / "sub" / "o.jsonl").read_text(encoding="utf-8").count("\n") == 2
