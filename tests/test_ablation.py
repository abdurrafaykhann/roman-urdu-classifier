from ruc.eval.ablation import SETTINGS, augment_rows, summarize, to_markdown, verdict


def test_settings_cover_every_augmentation_plus_all():
    from ruc.augment import AUGMENTATIONS

    assert {k for k in SETTINGS if k not in ("base", "all")} == set(AUGMENTATIONS)
    assert set(SETTINGS["all"]) == set(AUGMENTATIONS)


def test_augment_rows_keeps_originals_labels_and_is_deterministic():
    rows = [{"text": "mujhe cake chahiye kal", "intent": "order", "mood": "neutral"}] * 3
    a = augment_rows(rows, ["spelling", "typos"], seed=1)
    assert a == augment_rows(rows, ["spelling", "typos"], seed=1)
    assert a[:3] == rows and len(a) > 3
    assert all(r["intent"] == "order" and r["mood"] == "neutral" for r in a)
    assert all(r.get("augmented") for r in a[3:])
    assert augment_rows(rows, [], seed=1) == rows


def test_verdict_rule():
    assert verdict([0.05, 0.06, 0.05, 0.07]) == "helped"
    assert verdict([0.009, 0.009, 0.009]) == "no clear effect"  # deterministic but tiny: inside test noise
    assert verdict([-0.03, -0.03, -0.031]) == "hurt"
    assert verdict([-0.05, -0.06, -0.05, -0.07]) == "hurt"
    assert verdict([0.05, -0.05, 0.04, -0.06]) == "no clear effect"
    assert verdict([0.1]) == "not enough seeds"
    assert verdict([0.0, 0.0, 0.0]) == "no clear effect"


def test_summarize_and_markdown():
    s = summarize({"base": [0.5, 0.6, 0.55], "x": [0.6, 0.7, 0.65]})
    assert s[0]["verdict"] == "reference" and s[1]["verdict"] == "helped" and abs(s[1]["gain_mean"] - 0.1) < 1e-9
    md = to_markdown("t", {"intent macro-F1": s})
    assert "| x |" in md and "helped" in md
