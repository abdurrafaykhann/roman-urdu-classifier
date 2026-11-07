"""PII scrub check for human-written messages: phones, emails, URLs, CNIC numbers, long digit runs."""
from __future__ import annotations

import re

PATTERNS = {
    "phone": re.compile(r"(?<!\d)(?:\+?92|0)[\s-]?3\d{2}[\s-]?\d{7}(?!\d)|(?<!\d)(?:\+?92|0)[\s-]?21[\s-]?\d{7,8}(?!\d)"),
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "url": re.compile(r"https?://\S+|www\.\S+"),
    "cnic": re.compile(r"(?<!\d)\d{5}-?\d{7}-?\d(?!\d)"),
    "long_digits": re.compile(r"(?<!\d)\d{9,}(?!\d)"),
}


def find_pii(text: str) -> list[str]:
    return sorted({name for name, rx in PATTERNS.items() if rx.search(text)})


def mask_pii(text: str) -> str:
    for name, rx in PATTERNS.items():
        text = rx.sub(f"<{name}>", text)
    return text
