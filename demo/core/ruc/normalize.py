"""Roman Urdu spelling normalizer.

Maps common spelling variants to one canonical form so that "nhi", "nai", "nahin" and "nahi" look the same to the model.
Urdu-script text only gets Unicode cleanup (variant letters, diacritics, digits). English words are left alone,
except the unit "lb" and a few variants listed in VARIANT_GROUPS.
"""
from __future__ import annotations

import re
import unicodedata

# canonical -> variants seen in real WhatsApp-style Roman Urdu. Reviewed by hand; extended with mined candidates.
VARIANT_GROUPS: dict[str, tuple[str, ...]] = {
    "nahi": ("nai", "nhi", "nahin", "nahee", "nahe", "nae", "nahii", "nhn", "nhin"),
    "kya": ("kia", "kiya", "kyaa", "kea", "keya"),
    "hai": ("he", "hy", "hay", "hae", "h"),
    "hain": ("hen", "hein", "hn"),
    "chahiye": ("chaiye", "chahye", "chahiyay", "chahyay", "chahie", "chaheye", "chayie", "chye", "chahiay", "chaiyay"),
    "mujhe": ("mujhay", "mjhe", "mje", "mjhy", "mujy", "mujhy", "mjy", "muje", "mujh"),
    "mera": ("meraa", "mra", "mairaa", "maira", "meera"),
    "meri": ("mri", "mairi"),
    "mere": ("meray", "mre", "mairay", "maire"),
    "aap": ("ap", "app"),
    "kitna": ("ketna", "kitnaa", "ktna"),
    "kitne": ("ketne", "ktne", "kitnay"),
    "kitni": ("ketni", "ktni"),
    "kahan": ("kahaan", "kaha", "kidhar"),
    "kab": ("kb",),
    "kyun": ("kyu", "kyon", "q", "kiu"),
    "kaise": ("kese", "kaisay", "kesay", "kaisey"),
    "bohat": ("bahut", "boht", "bohot", "bhot", "buhat", "bht", "bohut", "buht", "bahot"),
    "bhej": ("bhaij", "bhejo", "bhejdo", "bhejein"),
    "kar": ("kr", "ker"),
    "karo": ("kro",),
    "karna": ("krna",),
    "karein": ("karen", "karain", "krein", "kren"),
    "dein": ("den", "dain", "dyn"),
    "theek": ("thik", "theak", "thek", "thikk"),
    "acha": ("achha", "accha", "achaa", "achcha", "ache", "achay", "achy"),
    "shukriya": ("shukria", "shukrya", "shukriyaa", "shukria"),
    "abhi": ("abi", "abhee"),
    "zyada": ("zyadah", "ziada", "zada", "ziyada"),
    "thora": ("thoda", "thorra", "thoraa"),
    "yahan": ("yaha", "yahaan"),
    "wahan": ("waha", "wahaan"),
    "liye": ("liay", "lie", "liyay", "leye", "lye", "liy"),
    "aur": ("or", "awr", "aor"),
    "paisay": ("paise", "paisey", "pese"),
    "milega": ("milegaa", "milaga"),
    "pohanch": ("pohnch", "pahunch", "pohonch", "pounch"),
    "ghante": ("ghantay", "ghanty", "ghanta"),
    "bhai": ("bhaii", "bhaiii", "bhae", "bro"),
    "ji": ("jee", "g"),
    "haan": ("han", "haa", "ha", "hnn", "hanji"),
    "bhi": ("bhe", "bhee", "bhii"),
    "mein": ("mei", "meinn"),
    "lb": ("pound", "pounds", "paund", "lbs", "lbz"),
}
# Words that also mean something in English must not be rewritten when they stand alone in an English sentence.
# "or" (English) -> "aur" and "h"/"q"/"g"/"ha"/"bro" are risky. Only applied when the message already looks Roman Urdu.
RISKY = frozenset({"or", "h", "q", "g", "ha", "bro", "he", "kb", "lie", "kar", "den", "pound", "pounds", "app", "ker"})

VARIANT2CANON: dict[str, str] = {}
for _canon, _vars in VARIANT_GROUPS.items():
    for _v in _vars:
        VARIANT2CANON.setdefault(_v, _canon)
for _canon in VARIANT_GROUPS:
    VARIANT2CANON.pop(_canon, None)  # a canonical form is never rewritten into another one

_TOKEN = re.compile(r"[A-Za-z]+")
_REPEAT = re.compile(r"([A-Za-z])\1{2,}")
_ARABIC_DIACRITICS = re.compile("[ً-ٰٟۖ-ۭـ]")  # harakat, superscript alef, Quranic marks, tatweel
_CHAR_MAP = str.maketrans(
    {
        "ي": "ی",  # arabic yeh -> farsi yeh
        "ى": "ی",  # alef maksura -> farsi yeh
        "ك": "ک",  # arabic kaf -> keheh
        "ه": "ہ",  # arabic heh -> heh goal
        "ە": "ہ",
        "ۃ": "ہ",
        "أ": "ا",  # alef with hamza -> alef
        "إ": "ا",
    }
)
_DIGITS = str.maketrans(
    {**{0x0660 + i: ord("0") + i for i in range(10)}, **{0x06F0 + i: ord("0") + i for i in range(10)}}
)


def _looks_roman_urdu(tokens: list[str]) -> bool:
    from .lang import ROMAN_URDU_MARKERS

    return any((t in ROMAN_URDU_MARKERS or t in VARIANT2CANON) and t not in RISKY for t in tokens)


def normalize(text: str, *, spelling: bool = True, collapse_repeats: bool = True) -> str:
    """Normalize one message. Idempotent. Never raises on odd input."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = t.translate(_CHAR_MAP).translate(_DIGITS)
    t = _ARABIC_DIACRITICS.sub("", t)
    t = t.lower()
    if collapse_repeats:
        t = _REPEAT.sub(r"\1", t)
    if spelling:
        tokens = _TOKEN.findall(t)
        allow_risky = _looks_roman_urdu(tokens)

        def sub(m: re.Match) -> str:
            w = m.group(0)
            c = VARIANT2CANON.get(w)
            if c is None or (w in RISKY and not allow_risky):
                return w
            return c

        t = _TOKEN.sub(sub, t)
    return re.sub(r"\s+", " ", t).strip()
