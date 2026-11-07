"""Label sets and the one place that knows what a valid label is."""
from __future__ import annotations

from dataclasses import dataclass

INTENTS: tuple[str, ...] = (
    "order",
    "price_or_menu",
    "delivery_or_area",
    "order_status",
    "complaint",
    "custom_cake",
    "payment",
    "greeting_or_thanks",
    "other",
)
MOODS: tuple[str, ...] = ("happy", "neutral", "unhappy", "angry")
LANGS: tuple[str, ...] = ("english", "roman_urdu", "urdu_script", "mixed")

# What we fall back to when a model output cannot be parsed. Counted as a failure in metrics.
FALLBACK_INTENT = "other"
FALLBACK_MOOD = "neutral"

INTENT2ID = {n: i for i, n in enumerate(INTENTS)}
MOOD2ID = {n: i for i, n in enumerate(MOODS)}


def is_intent(x: object) -> bool:
    return isinstance(x, str) and x in INTENT2ID


def is_mood(x: object) -> bool:
    return isinstance(x, str) and x in MOOD2ID


@dataclass(frozen=True)
class Prediction:
    intent: str
    mood: str
    valid: bool = True  # False when parsing failed and the fallback labels were used
    error: str = ""
