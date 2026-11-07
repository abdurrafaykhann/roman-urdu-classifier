"""Scenario cards for volunteers. A card describes a SITUATION, tone and language; it never contains a message to copy,
so the collected text is written by people. Cards are balanced to give every class a floor in the test set."""
from __future__ import annotations

import csv
import random
from pathlib import Path

from ..gen.scenarios import HOOKS, MOOD_DESC
from ..labels import INTENTS

LANG_CARD = {
    "english": "in English",
    "roman_urdu": "in Roman Urdu (Urdu typed in English letters, the way you really text)",
    "urdu_script": "in Urdu script",
    "mixed": "mixing Urdu and English the way you naturally do",
}
# Plausible (intent -> moods) so volunteers are not asked for nonsense; angry and happy are over-sampled on purpose.
CARD_MOODS = {
    "order": ["neutral", "happy", "unhappy", "angry"],
    "price_or_menu": ["neutral", "happy", "unhappy"],
    "delivery_or_area": ["neutral", "unhappy", "angry"],
    "order_status": ["neutral", "unhappy", "angry"],
    "complaint": ["unhappy", "angry", "neutral"],
    "custom_cake": ["neutral", "happy", "unhappy"],
    "payment": ["neutral", "unhappy", "angry"],
    "greeting_or_thanks": ["happy", "neutral", "angry"],
    "other": ["neutral", "angry", "happy"],
}


def make_cards(n: int = 700, seed: int = 7) -> list[dict]:
    """n cards, intents round-robin so each gets about n/9, languages and moods rotating inside each intent."""
    rng = random.Random(seed)
    langs = ["roman_urdu", "english", "urdu_script", "mixed", "roman_urdu", "mixed"]
    cards = []
    for i in range(n):
        intent = INTENTS[i % len(INTENTS)]
        j = i // len(INTENTS)
        mood = CARD_MOODS[intent][j % len(CARD_MOODS[intent])]
        lang = langs[(j + rng.randrange(len(langs))) % len(langs)]
        hook = HOOKS[intent][(j + rng.randrange(len(HOOKS[intent]))) % len(HOOKS[intent])]
        cards.append(
            {
                "card_id": f"c{i:04d}",
                "target_intent": intent,
                "target_mood": mood,
                "target_lang": lang,
                "instruction": (
                    f"You are a customer of a bakery in Karachi. Situation: {hook}. Your mood: {MOOD_DESC[mood]}. "
                    f"Write the WhatsApp message you would really send, {LANG_CARD[lang]}. "
                    "Do not include real names, phone numbers or addresses."
                ),
            }
        )
    rng.shuffle(cards)
    return cards


def write_cards_csv(cards: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["card_id", "instruction", "message"])
        w.writeheader()
        for c in cards:
            w.writerow({"card_id": c["card_id"], "instruction": c["instruction"], "message": ""})
