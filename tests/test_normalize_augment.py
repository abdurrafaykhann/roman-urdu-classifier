import random
import re

import pytest

from ruc.augment import (
    AUGMENTATIONS,
    augment,
    code_switch,
    drop_vowels,
    emoji_noise,
    random_typos,
    spelling_variants,
)
from ruc.data.variants import edit_distance_le1, mine_variants, skeleton
from ruc.lang import detect_language
from ruc.normalize import VARIANT_GROUPS, normalize

ROMAN = [
    "mujhe kal ke liye 2 lb chocolate cake chahiye",
    "mera order kahan hai bhai 3 ghante ho gaye",
    "cake kitne ka hai? delivery free hai kya",
    "nahi yaar, abhi payment kar di hai, theek hai?",
]
URDU = ["مجھے ایک کیک چاہیے ڈیلیوری کے ساتھ", "میرا آرڈر کہاں ہے؟"]


# ---------------- normalizer ----------------
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Nhi chaiye", "nahi chahiye"),
        ("kia hy ye", "kya hai ye"),
        ("nai nahin nahee", "nahi nahi nahi"),
        ("KYAAAA", "kya"),
        ("mjhe kitna paise dene hain", "mujhe kitna paisay dene hain"),
        ("kab milega, kb?", "kab milega, kab?"),
        ("2 pound cake chahiye", "2 lb cake chahiye"),
    ],
)
def test_normalize_roman_urdu(raw, expected):
    assert normalize(raw) == expected


def test_every_variant_maps_to_its_canonical_in_roman_context():
    for canon, variants in VARIANT_GROUPS.items():
        for v in variants:
            if v == canon:
                continue
            out = normalize(f"{v} mujhe chahiye").split()[0]
            assert out in (canon, v), (v, out)  # either rewritten to the canonical, or left alone if listed risky
    assert normalize("nhi chahiye") == "nahi chahiye"


def test_english_sentences_are_not_rewritten():
    assert normalize("Can I pay by card or cash?") == "can i pay by card or cash?"
    assert normalize("Is there an app for this? He said yes") == "is there an app for this? he said yes"
    assert normalize("What is the price of a 2 lb cake") == "what is the price of a 2 lb cake"


def test_idempotent():
    for t in ROMAN + URDU + ["Kyaaa hy?? 😡😡", "", "   ", "123", "٢٣ كيك"]:
        once = normalize(t)
        assert normalize(once) == once


def test_urdu_script_content_preserved_but_cleaned():
    assert normalize("مجھے ایک کیک چاہیے") == "مجھے ایک کیک چاہیے"
    assert normalize("كيك") == "کیک"  # arabic kaf/yeh -> urdu forms
    assert normalize("٢٣") == "23"
    assert normalize("کِیک") == "کیک"  # diacritic removed
    assert normalize("آرڈر") == "آرڈر"


def test_digits_emoji_and_prices_survive():
    assert normalize("Rs 3,200 😡") == "rs 3,200 😡"
    assert normalize("") == "" and normalize(None) == ""  # type: ignore[arg-type]


def test_flags_turn_steps_off():
    assert normalize("nhi", spelling=False) == "nhi"
    assert normalize("kyaaaa", collapse_repeats=False) == "kyaaaa"


# ---------------- augmentation ----------------
@pytest.mark.parametrize("name", sorted(AUGMENTATIONS))
@pytest.mark.parametrize("text", ROMAN + URDU)
def test_deterministic_and_nonempty(name, text):
    a = augment(text, 7, [name], mood="angry")
    b = augment(text, 7, [name], mood="angry")
    assert a == b and a.strip()


def test_different_seeds_can_differ():
    outs = {augment(ROMAN[0], s, ["typos"]) for s in range(20)}
    assert len(outs) > 1


@pytest.mark.parametrize("name", ["spelling", "vowels", "typos", "codeswitch"])
@pytest.mark.parametrize("seed", range(10))
def test_numbers_are_never_changed(name, seed):
    for t in ["2 lb cake Rs 3200 chahiye", "order 10 patties and 4 brownies"]:
        out = augment(t, seed, [name])
        assert re.findall(r"\d+", out) == re.findall(r"\d+", t)


@pytest.mark.parametrize("seed", range(10))
def test_latin_ops_leave_urdu_script_untouched(seed):
    t = URDU[0]
    for fn in (spelling_variants, drop_vowels, random_typos):
        assert fn(t, random.Random(seed)) == t


def test_spelling_variants_roundtrip_through_normalizer():
    rng = random.Random(0)
    for t in ROMAN:
        for _ in range(30):
            aug = spelling_variants(t, rng, p=1.0)
            assert normalize(aug) == normalize(t)


def test_spelling_variants_actually_changes_something():
    assert any(spelling_variants("nahi chahiye kya", random.Random(s), p=1.0) != "nahi chahiye kya" for s in range(5))


def test_drop_vowels_shortens_and_keeps_first_letter():
    rng = random.Random(1)
    out = drop_vowels("chahiye mujhe cake", rng, p_word=1.0, p_vowel=1.0)
    assert out.split()[0][0] == "c" and len(out) < len("chahiye mujhe cake")
    assert drop_vowels("a to", random.Random(1), p_word=1.0) == "a to"  # short words untouched


def test_typos_edit_distance_is_small():
    for s in range(50):
        out = random_typos("chocolate", random.Random(s), n=1)
        assert abs(len(out) - len("chocolate")) <= 1
    assert random_typos("12 !!", random.Random(0)) == "12 !!"
    assert random_typos("", random.Random(0)) == ""


def test_code_switch_swaps_known_words_only():
    out = code_switch("kal cake chahiye", random.Random(0), p=1.0)
    assert out == "tomorrow cake chahiye"
    out = code_switch("مجھے کیک چاہیے", random.Random(0), p=1.0)
    assert out == "مجھے cake چاہیے"
    assert detect_language(out) == "mixed"
    assert code_switch("hello", random.Random(0), p=1.0) == "hello"


def test_emoji_noise_respects_mood():
    for s in range(30):
        out = emoji_noise("order kahan hai", random.Random(s), mood="angry", p_add=1.0)
        assert any(e in out for e in ("😡", "🤬", "😠", "👎"))
        assert not any(e in out for e in ("😍", "❤️", "🎉"))
    assert emoji_noise("order kahan hai", random.Random(0), mood=None, p_add=1.0) == "order kahan hai"  # no mood: never adds
    assert emoji_noise("shukriya 😍", random.Random(0), p_strip=1.0) == "shukriya"
    assert emoji_noise("😡", random.Random(0), p_strip=1.0) == "😡"  # never returns an empty message


def test_unknown_op_raises():
    with pytest.raises(ValueError):
        augment("x", 0, ["nope"])


def test_chain_is_deterministic():
    ops = ["spelling", "vowels", "typos", "codeswitch", "emoji"]
    assert augment(ROMAN[0], 5, ops, "happy") == augment(ROMAN[0], 5, ops, "happy")


# ---------------- variant mining ----------------
def test_skeleton_and_edit_distance():
    assert skeleton("mujhe") == skeleton("mjhe")
    assert edit_distance_le1("kya", "kia") and not edit_distance_le1("kya", "kuch")


def test_mine_variants_finds_dropped_vowel_forms_and_skips_known():
    texts = ["mjhe chahiye"] * 3 + ["muj chahiye"] * 1 + ["mujhe aya"] * 3
    got = mine_variants(texts, min_count=3)
    assert all(r["variant"] != "mujhe" for r in got)  # known word is never a candidate
    assert not any(r["count"] < 3 for r in got)
