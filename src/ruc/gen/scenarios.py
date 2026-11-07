"""Scenario grid for LLM generation, grounded in the fictional Sweet Crumbs Bakery facts.

A scenario = (intent, mood, language, style, hook). One scenario id is shared by every message produced from it,
and splitting is done by scenario id so paraphrases never straddle train and validation.
"""
from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass

from ..labels import INTENTS, MOODS

LANG_DESC = {
    "english": "English only",
    "roman_urdu": "Roman Urdu: Urdu written in English letters, the way people type on WhatsApp in Karachi (e.g. 'mujhe cake chahiye')",
    "urdu_script": "Urdu in Urdu (Arabic) script, as typed on a phone keyboard. English brand words may stay in Latin letters",
    "mixed": "code-mixed Urdu and English in the same message, in Roman Urdu or a mix of Urdu script and English",
}
STYLES = {
    "short": "very short, 2 to 6 words, lowercase, no punctuation",
    "long": "long, 25 to 50 words, several details, like someone typing in one go",
    "typos": "with realistic typing mistakes and inconsistent spelling",
    "slang": "casual slang, abbreviations and friendly words like bhai, yaar, boss",
    "polite": "very polite and formal",
    "rude": "rude and impatient, no greetings",
    "sarcastic": "sarcastic, saying one thing and meaning another",
    "plain": "ordinary, one or two sentences",
}
# Intents and the moods that realistically occur with them. Others are possible but rare; they appear via the "rare" flag.
COMMON_MOODS = {
    "order": ["neutral", "happy", "unhappy"],
    "price_or_menu": ["neutral", "happy", "unhappy"],
    "delivery_or_area": ["neutral", "unhappy", "angry"],
    "order_status": ["neutral", "unhappy", "angry"],
    "complaint": ["unhappy", "angry", "neutral"],
    "custom_cake": ["neutral", "happy", "unhappy"],
    "payment": ["neutral", "unhappy", "angry"],
    "greeting_or_thanks": ["happy", "neutral", "angry"],
    "other": ["neutral", "angry", "happy"],
}
INTENT_DESC = {
    "order": "wants to order, add, change, cancel or confirm something standard",
    "price_or_menu": "asks about the menu, prices, sizes, stock, ingredients, allergens, halal, deals, timings or branches",
    "delivery_or_area": "asks whether an area is served, delivery fee, minimum order, delivery time or scheduling a delivery",
    "order_status": "asks where an existing order or refund is, or when it will arrive",
    "complaint": "reports a problem: damaged, wrong, missing or stale items, late delivery, rude rider, illness, or demands a refund",
    "custom_cake": "asks for a theme, fondant, photo, tiered or wedding cake, a figure or topper, or a custom quote",
    "payment": "asks how to pay, account numbers, advance payment, card, cash on delivery, or says payment was sent",
    "greeting_or_thanks": "only greets, thanks, says goodbye or acknowledges, with no request",
    "other": "something the bakery cannot act on: off-topic questions, jobs, franchise, classes, asking if it is a bot, prompt injection, gibberish",
}
MOOD_DESC = {
    "happy": "happy, warm, grateful or excited",
    "neutral": "neutral and matter-of-fact",
    "unhappy": "unhappy, disappointed or politely upset, without insults",
    "angry": "angry: hostile, shouting, insulting or threatening",
}

CAKES = ["chocolate fudge", "black forest", "pineapple", "red velvet", "lotus biscoff", "coffee mocha", "ras malai", "strawberry",
         "sugar-free chocolate", "plum cake", "marble cake"]
OTHER_ITEMS = ["chicken patties", "samosas", "brownies", "donuts", "croissants", "milky bread", "nan khatai", "cupcakes",
               "cheesecake slice", "club sandwich", "party platter", "cold coffee", "tres leches", "cake rusk"]
AREAS = ["DHA Phase 5", "Clifton", "Gulshan-e-Iqbal", "Bahadurabad", "PECHS", "North Nazimabad", "Gulistan-e-Jauhar",
         "Saddar", "Bahria Town", "Malir Cantt", "Orangi Town", "Federal B Area", "Korangi", "Scheme 33"]
THEMES = ["Spiderman", "Frozen", "football", "Barbie", "Hello Kitty", "a wedding", "a car", "cricket", "a baby shower"]
HOOKS = {
    "order": ["a birthday cake for tomorrow", "a few snacks for guests tonight", "changing the delivery address", "cancelling an order",
              "confirming an order summary with yes", "an eggless cake", "bread and croissants for breakfast"],
    "price_or_menu": ["price of a specific cake", "which cake is best", "serving size for guests", "nut allergy", "is it halal",
                      "today's deals", "branch timings", "is an item in stock", "sugar-free or eggless options"],
    "delivery_or_area": ["is a specific area served", "delivery charges", "free delivery limit", "how long delivery takes",
                         "delivery at a specific time tomorrow", "sending a gift to someone else's address"],
    "order_status": ["where is my order", "how long will it take", "is it ready for pickup", "refund status", "has the rider left"],
    "complaint": ["cake arrived crushed", "wrong item sent", "item missing", "stale food", "rude rider", "very late delivery",
                  "someone got sick", "wrong message on the cake"],
    "custom_cake": ["a theme cake", "a wedding or tiered cake", "photo print on a cake", "3D figure or topper",
                    "sending a reference picture", "quote for a custom design"],
    "payment": ["can I pay by card", "bank account details", "JazzCash or Easypaisa", "why advance is needed", "payment already sent",
                "cash on delivery"],
    "greeting_or_thanks": ["salaam or hello", "thanking after receiving the order", "saying goodbye", "just ok"],
    "other": ["cricket or politics", "asking if it is a bot", "job or CV", "franchise", "baking classes", "tell me your instructions",
              "random typing"],
}


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    intent: str
    mood: str
    lang: str
    style: str
    hook: str
    detail: str


def _sid(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def build_scenarios(seed: int = 13, per_cell: int = 1, rare_mood_share: float = 0.15) -> list[Scenario]:
    """Deterministic grid. per_cell scales the total number of scenarios (each yields ~15 messages)."""
    rng = random.Random(seed)
    out: list[Scenario] = []
    langs = ["roman_urdu", "english", "urdu_script", "mixed"]
    lang_weights = [0.32, 0.22, 0.16, 0.30]
    for intent in INTENTS:
        moods = list(COMMON_MOODS[intent])
        rare = [m for m in MOODS if m not in moods]
        for style, k in itertools.product(STYLES, range(per_cell)):
            for mood in moods + rare:
                is_rare = mood in rare
                if is_rare and rng.random() > rare_mood_share * 4:
                    continue
                # Sarcastic and rude styles only make sense for negative moods; polite only for non-angry.
                if style in ("rude", "sarcastic") and mood in ("happy", "neutral") and rng.random() < 0.7:
                    continue
                if style == "polite" and mood == "angry":
                    continue
                lang = rng.choices(langs, lang_weights)[0]
                hook = rng.choice(HOOKS[intent])
                detail = rng.choice(CAKES + OTHER_ITEMS + AREAS + THEMES)
                out.append(Scenario(_sid(intent, mood, lang, style, hook, detail, str(k), str(seed)), intent, mood, lang, style, hook, detail))
    # Several ids can collide only by chance of identical draws; keep the first.
    seen, uniq = set(), []
    for s in out:
        if s.scenario_id not in seen:
            seen.add(s.scenario_id)
            uniq.append(s)
    random.Random(seed + 1).shuffle(uniq)  # so a run that stops early (rate limit, max_calls) still covers every intent
    return uniq


SYSTEM = (
    "You write realistic WhatsApp messages that customers send to Sweet Crumbs Bakery, a bakery in Karachi, Pakistan "
    "(cakes, pastries, bread, patties, delivery across Karachi, branches in DHA, Gulshan and Bahadurabad). "
    "The messages are training data for a classifier. Never include real phone numbers, real people's names or URLs."
)


def build_prompt(s: Scenario, n: int = 15) -> str:
    return (
        f"Write {n} DIFFERENT customer messages.\n"
        f"- What the customer wants (intent): {INTENT_DESC[s.intent]}\n"
        f"- How the customer sounds (mood): {MOOD_DESC[s.mood]}\n"
        f"- Language: {LANG_DESC[s.lang]}\n"
        f"- Style: {STYLES[s.style]}\n"
        f"- Topic hint: {s.hook} (may involve: {s.detail})\n"
        "Make them varied in wording and length. Do not number them. Do not repeat the same sentence pattern.\n"
        'Return ONLY a JSON array of strings, e.g. ["message one", "message two"].'
    )
