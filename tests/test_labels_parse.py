import pytest

from ruc import labels
from ruc.parse import parse_prediction, to_json


def test_label_sets_match_spec():
    assert len(labels.INTENTS) == 9 and len(set(labels.INTENTS)) == 9
    assert labels.MOODS == ("happy", "neutral", "unhappy", "angry")
    assert labels.is_intent("order") and not labels.is_intent("Order") and not labels.is_intent(None)
    assert labels.is_mood("angry") and not labels.is_mood("sad")


def test_fallback_labels_are_valid_labels():
    assert labels.is_intent(labels.FALLBACK_INTENT) and labels.is_mood(labels.FALLBACK_MOOD)


@pytest.mark.parametrize("intent", labels.INTENTS)
@pytest.mark.parametrize("mood", labels.MOODS)
def test_roundtrip_every_pair(intent, mood):
    p = parse_prediction(to_json(intent, mood))
    assert (p.intent, p.mood, p.valid) == (intent, mood, True)


def test_to_json_is_strict_and_stable():
    assert to_json("order", "happy") == '{"intent": "order", "mood": "happy"}'


def test_valid_with_extra_text_and_fences():
    p = parse_prediction('Sure! ```json\n{"intent": "payment", "mood": "neutral"}\n``` hope it helps')
    assert (p.intent, p.mood, p.valid) == ("payment", "neutral", True)
    p = parse_prediction('Answer: {"intent": "complaint", "mood": "angry"} done')
    assert p.valid and p.intent == "complaint"


def test_case_and_spacing_normalised():
    p = parse_prediction('{"intent": "Order Status", "mood": " ANGRY "}')
    assert (p.intent, p.mood, p.valid) == ("order_status", "angry", True)


def test_repeated_keys_last_wins():
    p = parse_prediction('{"intent": "other", "intent": "order", "mood": "happy"}')
    assert p.valid and p.intent == "order"


def test_skips_bad_object_and_finds_good_one():
    p = parse_prediction('{"intent": "nonsense", "mood": "happy"} then {"intent": "order", "mood": "happy"}')
    assert p.valid and p.intent == "order"


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "   ",
        "no json here",
        '{"intent": "order", "mood":',
        '{"intent": "order"}',
        '{"intent": "pizza", "mood": "happy"}',
        '{"intent": "order", "mood": "sad"}',
        "[1, 2]",
        '{"intent": 3, "mood": null}',
        '{"intent": "order", "mood": "happy"',
        "}{",
    ],
)
def test_invalid_never_raises_and_falls_back(text):
    p = parse_prediction(text)
    assert p.valid is False and p.error
    assert (p.intent, p.mood) == (labels.FALLBACK_INTENT, labels.FALLBACK_MOOD)


def test_braces_inside_strings_do_not_break_scan():
    p = parse_prediction('x {"note": "a } b", "intent": "order", "mood": "happy"} y')
    assert p.valid and p.intent == "order"
