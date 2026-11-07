"""Text augmentations for training data. All functions are pure and seeded: same (text, seed) -> same output.

Each takes a `random.Random`. They only touch Latin letters (or, for code switching, known words), never digits,
so quantities and prices ("2 lb", "Rs 3200") survive. Applied to the training split only.
"""
from __future__ import annotations

import random
import re
from collections.abc import Callable

from .lang import detect_language
from .normalize import RISKY, VARIANT2CANON, VARIANT_GROUPS

_LATIN = re.compile(r"[A-Za-z]+")
_ARABIC_WORD = re.compile(r"[؀-ۿ]+")
_VOWELS = set("aeiou")

# Spelling variant substitution: canonical -> all spellings, including the canonical form itself.
_SPELLINGS: dict[str, list[str]] = {}
for _c, _vs in VARIANT_GROUPS.items():
    _SPELLINGS[_c] = sorted({_c, *_vs})
_WORD2GROUP: dict[str, str] = {w: c for c, vs in _SPELLINGS.items() for w in vs}


def _match_case(src: str, dst: str) -> str:
    if src.isupper() and len(src) > 1:
        return dst.upper()
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def spelling_variants(text: str, rng: random.Random, p: float = 0.5) -> str:
    """Replace known Roman Urdu words with another common spelling of the same word."""

    def sub(m: re.Match) -> str:
        w = m.group(0)
        lw = w.lower()
        group = _WORD2GROUP.get(lw)
        if group is None or (lw in RISKY and lw not in VARIANT_GROUPS) or rng.random() >= p:
            return w
        choices = [v for v in _SPELLINGS[group] if v != lw and v not in RISKY]
        return _match_case(w, rng.choice(choices)) if choices else w

    return _LATIN.sub(sub, text)


def drop_vowels(text: str, rng: random.Random, p_word: float = 0.35, p_vowel: float = 0.7) -> str:
    """Drop non-initial vowels from some longer words ("chahiye" -> "chhy", "mujhe" -> "mjh")."""

    def sub(m: re.Match) -> str:
        w = m.group(0)
        if len(w) < 4 or rng.random() >= p_word:
            return w
        out = [w[0]]
        for ch in w[1:]:
            out.append("" if ch.lower() in _VOWELS and rng.random() < p_vowel else ch)
        res = "".join(out)
        return res if len(res) >= 2 else w

    return _LATIN.sub(sub, text)


_QWERTY = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok", "o": "ipl", "p": "ol",
    "a": "qsz", "s": "awdz", "d": "serf", "f": "drgc", "g": "fthv", "h": "gyjb", "j": "huk", "k": "jil", "l": "kop",
    "z": "asx", "x": "zsc", "c": "xdv", "v": "cfb", "b": "vgn", "n": "bhm", "m": "nj",
}


def random_typos(text: str, rng: random.Random, n: int = 1) -> str:
    """Apply up to n character-level typos (swap, delete, insert, neighbour key) inside Latin words of length >= 3."""
    for _ in range(n):
        spans = [m for m in _LATIN.finditer(text) if len(m.group(0)) >= 3]
        if not spans:
            return text
        m = rng.choice(spans)
        w = list(m.group(0))
        i = rng.randrange(len(w))
        op = rng.choice(("swap", "delete", "insert", "neighbour"))
        if op == "swap" and i < len(w) - 1:
            w[i], w[i + 1] = w[i + 1], w[i]
        elif op == "delete":
            del w[i]
        elif op == "insert":
            w.insert(i, w[i])  # doubled letter, the most common slip
        else:
            ch = w[i].lower()
            if ch in _QWERTY:
                r = rng.choice(_QWERTY[ch])
                w[i] = r.upper() if w[i].isupper() else r
        text = text[: m.start()] + "".join(w) + text[m.end() :]
    return text


# (english, roman urdu, urdu script). Content words that real speakers swap mid-sentence.
CODE_SWITCH = (
    ("tomorrow", "kal", "کل"),
    ("today", "aaj", "آج"),
    ("price", "rate", "قیمت"),
    ("where", "kahan", "کہاں"),
    ("when", "kab", "کب"),
    ("thanks", "shukriya", "شکریہ"),
    ("cake", "cake", "کیک"),
    ("order", "order", "آرڈر"),
    ("delivery", "delivery", "ڈیلیوری"),
    ("payment", "payment", "ادائیگی"),
    ("address", "address", "پتہ"),
    ("late", "late", "دیر"),
    ("birthday", "birthday", "سالگرہ"),
    ("money", "paisay", "پیسے"),
    ("please", "please", "براہ مہربانی"),
    ("how much", "kitna", "کتنا"),
    ("bread", "bread", "ڈبل روٹی"),
    ("refund", "refund", "ریفنڈ"),
    ("cancel", "cancel", "منسوخ"),
    ("time", "waqt", "وقت"),
)
_EN2RU = {en: ru for en, ru, _ in CODE_SWITCH if en != ru}
_RU2EN = {ru: en for en, ru, _ in CODE_SWITCH if en != ru and " " not in en}
_UR2EN = {ur: en for en, _, ur in CODE_SWITCH}


def code_switch(text: str, rng: random.Random, p: float = 0.5) -> str:
    """Swap known words across languages: English <-> Roman Urdu in Latin text, Urdu -> English in Urdu script."""
    lang = detect_language(text)
    if lang in ("urdu_script", "mixed") and _ARABIC_WORD.search(text):

        def sub_ur(m: re.Match) -> str:
            en = _UR2EN.get(m.group(0))
            return en if en and rng.random() < p else m.group(0)

        return _ARABIC_WORD.sub(sub_ur, text)

    def sub(m: re.Match) -> str:
        w = m.group(0)
        lw = w.lower()
        alt = _EN2RU.get(lw) or _RU2EN.get(lw)
        return _match_case(w, alt) if alt and rng.random() < p else w

    return _LATIN.sub(sub, text)


_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿❤]+")
EMOJI_BY_MOOD = {
    "happy": ["😍", "🙏", "😊", "❤️", "🎉", "👍", "🥰"],
    "neutral": ["🙂", "👍", "🙏"],
    "unhappy": ["😞", "😕", "🙁", "😔"],
    "angry": ["😡", "🤬", "😠", "👎"],
}


def emoji_noise(text: str, rng: random.Random, mood: str | None = None, p_add: float = 0.35, p_strip: float = 0.3) -> str:
    """Add a mood-consistent emoji (and for angry, emphasis), or strip the emoji that are there.

    With no mood the function only strips, because adding an emoji without knowing the mood could flip the meaning.
    """
    if _EMOJI.search(text):
        return re.sub(r"\s+", " ", _EMOJI.sub("", text)).strip() or text if rng.random() < p_strip else text
    if mood in EMOJI_BY_MOOD and rng.random() < p_add:
        out = text.rstrip()
        if mood == "angry" and rng.random() < 0.5:
            out = re.sub(r"[.!?]*$", "", out) + "!!!"
        return f"{out} {rng.choice(EMOJI_BY_MOOD[mood])}"
    return text


AUGMENTATIONS: dict[str, Callable[..., str]] = {
    "spelling": lambda t, r, mood=None: spelling_variants(t, r),
    "vowels": lambda t, r, mood=None: drop_vowels(t, r),
    "typos": lambda t, r, mood=None: random_typos(t, r, n=1 + int(r.random() < 0.3)),
    "codeswitch": lambda t, r, mood=None: code_switch(t, r),
    "emoji": lambda t, r, mood=None: emoji_noise(t, r, mood),
}


def augment(text: str, seed: int, ops: list[str] | tuple[str, ...], mood: str | None = None) -> str:
    """Apply the named ops in order with one seeded RNG. Unknown op names raise ValueError."""
    rng = random.Random(seed)
    for name in ops:
        if name not in AUGMENTATIONS:
            raise ValueError(f"unknown augmentation {name!r}; choose from {sorted(AUGMENTATIONS)}")
        text = AUGMENTATIONS[name](text, rng, mood)
    return text


# Mapping kept so callers can check that a variant really normalizes back to its group's canonical spelling.
VARIANT_TO_CANON = VARIANT2CANON
