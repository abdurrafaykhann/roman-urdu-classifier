import pytest

from ruc.lang import detect_language, script_ratios


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Hi, can you tell me the price of the chocolate cake?", "english"),
        ("Where is my order? It is very late", "english"),
        ("cake kitne ka hai", "roman_urdu"),
        ("Mujhe kal ke liye cake chahiye", "roman_urdu"),
        ("mera order kahan hai bhai", "roman_urdu"),
        ("میرا آرڈر کہاں ہے؟", "urdu_script"),
        ("مجھے ایک کیک چاہیے", "urdu_script"),
        ("مجھے ایک cake چاہیے delivery کے ساتھ", "mixed"),
        ("مجھے 2 lb کیک چاہیے", "urdu_script"),
        ("Mujhe cake chahiye but can you deliver it please", "mixed"),
        ("😡😡", "english"),
        ("", "english"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_script_ratios():
    assert script_ratios("abc") == {"arabic": 0.0, "latin": 1.0}
    assert script_ratios("123 !!") == {"arabic": 0.0, "latin": 0.0}
    r = script_ratios("کیک cake")
    assert 0 < r["arabic"] < 1 and abs(r["arabic"] + r["latin"] - 1) < 1e-9
