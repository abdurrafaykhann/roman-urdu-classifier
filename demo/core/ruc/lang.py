"""Script detection and a heuristic language bucket: english / roman_urdu / urdu_script / mixed.

The heuristic is used only to tag training data. The TEST set's language tag is set by a human in the labeling app.
Function words only: nouns like "cake" or "order" are used in every bucket and say nothing about the language.
"""
from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"[A-Za-z]+|[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]+")

# Common Roman Urdu function words and verbs, including frequent spelling variants.
ROMAN_URDU_MARKERS = frozenset(
    """
hai he hy hay hain hen hein hoga hogi hoon hun hu tha thi thay
kya kia kiya ka ke ki ko kab kahan kahaan kidhar kyun kyu kyon kaise kese kaisay kitna kitne kitni ketna kon kaun konsa konsi
mujhe mujhay mjhe mje mera meri mere meray hum hamara hamare ham tum aap ap aapka aapki aapke apka apki
nahi nahin nai nhi nahee na
chahiye chahye chaiye chahiyay chahyay chahie chaheye
bhi bhai bhaii yaar yar jee ji jani
aur ya lekin magar par se mein mai tak sath saath liye liay lie
abhi ab aaj kal parso phir pehle pahle bohat bahut boht bohot zyada kam thora thoda
karo karna karein karen kar kro krdo kardo karde dena dein den dijiye bhej bhejo bhejna bhejein
mil milega milegi milta milti mila milay lena lein le lo liya
aya aaya aye aaye ayega aayega aaega pohanch pohncha pahunch
wali wala wale walay walon
acha achha accha theek thik sahi bilkul zaroor zarur shukriya shukria jazakallah mashallah inshallah
kharab bekar bakwas ghatiya zabardast lajawab
kuch koi sab sabse isko usko ise yeh ye woh wo yahan wahan
ghanta ghante ghantay der baje bje
paisay paise paisa rupay
""".split()
)

# Common English function words (never nouns), minus anything that is also a Roman Urdu word.
ENGLISH_MARKERS = (
    frozenset(
        """
the an is are was were be been do does did can could would will shall should
i my you your we our they them it its this that these those there here
and or but if because for to of in on at with from by about as
what where when how why which who whom
please thanks thank hello hi hey want need like have has had get got
not yes any some much many more very too also just still already
""".split()
    )
    - ROMAN_URDU_MARKERS
)


def is_arabic_char(ch: str) -> bool:
    cp = ord(ch)
    return 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFF


def script_ratios(text: str) -> dict[str, float]:
    """Share of letters that are Arabic-script vs Latin (0 when there are no letters)."""
    ar = la = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if is_arabic_char(ch):
            ar += 1
        elif unicodedata.name(ch, "").startswith("LATIN"):
            la += 1
    total = ar + la
    if total == 0:
        return {"arabic": 0.0, "latin": 0.0}
    return {"arabic": ar / total, "latin": la / total}


def detect_language(text: str) -> str:
    """Heuristic bucket. Letter-free text (emoji, digits) is 'english' by convention."""
    words = _WORD.findall(text or "")
    ar = [w for w in words if is_arabic_char(w[0])]
    la = [w.lower() for w in words if not is_arabic_char(w[0])]
    if ar and not la:
        return "urdu_script"
    if ar and la:
        # Urdu script with an English word embedded is code-mixed. A short Latin token
        # such as "lb" or "rs" is a unit, not a language switch.
        real = [w for w in la if len(w) > 2]
        return "mixed" if real else "urdu_script"
    ru = sum(w in ROMAN_URDU_MARKERS for w in la)
    en = sum(w in ENGLISH_MARKERS for w in la)
    if ru == 0:
        return "english"
    if en == 0:
        return "roman_urdu"
    return "mixed"
