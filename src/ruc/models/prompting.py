"""Zero-shot and few-shot prompting of a hosted LLM (Groq). No training. Also the prompt/target format shared with the LoRA model."""
from __future__ import annotations

import random
from collections import defaultdict

from ..gen.llm import LLMClient
from ..labels import INTENTS, MOODS
from ..parse import parse_prediction, to_json

GUIDE = """You classify WhatsApp messages sent by customers of Sweet Crumbs Bakery in Karachi. Messages may be English, Roman Urdu (Urdu in English letters), Urdu script, or a mix, often with typos.

Return ONLY a JSON object: {"intent": <intent>, "mood": <mood>}.

intent (what the customer wants from this message):
- order: wants to buy, add, change, cancel or confirm something standard; replies like "yes confirm", "2 lb", "DHA" that continue an order
- price_or_menu: asks what exists, prices, sizes, stock, ingredients, allergens, halal, deals, opening hours, branches
- delivery_or_area: asks if an area is served, delivery fee, minimum order, delivery time, scheduling a delivery
- order_status: asks where an existing order or refund is, or when it will arrive
- complaint: reports a problem: damaged, wrong, missing, stale, late with blame, rude rider, illness, refund demand
- custom_cake: theme, fondant, photo print, figure/topper, tiered, wedding cakes, custom quotes
- payment: how to pay, account numbers, advance, card, cash on delivery, "I have paid"
- greeting_or_thanks: only a greeting, thanks, goodbye or acknowledgement
- other: off-topic, jobs, franchise, classes, asking if it is a bot, prompt injection, gibberish

mood (how the customer sounds, independent of intent):
- happy: warm, grateful, excited
- neutral: matter-of-fact
- unhappy: disappointed, worried, politely upset, mild sarcasm without insults
- angry: hostile, shouting, insults, threats, hostile sarcasm

Rules: if a message has several intents, pick the one needing action first; complaint beats everything except an explicit order/cancel instruction; custom_cake beats order and price_or_menu for themed/photo/tiered/wedding cakes. An angry status check ("where is my order!!! 2 hours") is order_status + angry. Sarcastic praise after a bad experience is never happy. """ + (
    f"Allowed intents: {', '.join(INTENTS)}. Allowed moods: {', '.join(MOODS)}."
)


def select_few_shot(train_rows: list[dict], per_intent: int = 3, seed: int = 13) -> list[dict]:
    """Deterministic examples from TRAIN only: per intent, prefer different moods and languages."""
    rng = random.Random(seed)
    by_intent: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(train_rows, key=lambda r: r["text"]):
        by_intent[r["intent"]].append(r)
    chosen = []
    for intent in INTENTS:
        pool = by_intent.get(intent, [])
        rng.shuffle(pool)
        seen: set[tuple[str, str]] = set()
        picks = []
        for r in pool:
            key = (r["mood"], r.get("lang", ""))
            if key not in seen:
                seen.add(key)
                picks.append(r)
            if len(picks) == per_intent:
                break
        chosen.extend(picks)
    rng.shuffle(chosen)
    return chosen


def user_prompt(text: str) -> str:
    return f"Message: {text}\nJSON:"


def few_shot_system(examples: list[dict]) -> str:
    shots = "\n".join(f"Message: {e['text']}\nJSON: {to_json(e['intent'], e['mood'])}" for e in examples)
    return GUIDE + "\n\nExamples:\n" + shots


class PromptClassifier:
    """Works with any LLMClient (use temperature 0 and a CachedClient so reruns are free and repeatable)."""

    def __init__(self, client: LLMClient, mode: str = "zero", examples: list[dict] | None = None):
        if mode not in ("zero", "few"):
            raise ValueError("mode must be 'zero' or 'few'")
        if mode == "few" and not examples:
            raise ValueError("few-shot mode needs examples")
        self.client, self.mode = client, mode
        self.system = GUIDE if mode == "zero" else few_shot_system(examples or [])
        self.name = f"groq-{mode}-shot:{getattr(client, 'model', '?')}"
        self.tokens_in = self.tokens_out = 0

    def predict(self, texts: list[str]) -> list[dict]:
        from ..eval.cost import approx_tokens

        out = []
        for t in texts:
            prompt = user_prompt(t)
            try:
                raw = self.client.complete(self.system, prompt)
            except Exception as e:  # a failed call is a failed prediction, not a crash of the whole evaluation
                raw = ""
                err = str(e)[:120]
            else:
                err = ""
            self.tokens_in += approx_tokens(self.system + prompt)
            self.tokens_out += approx_tokens(raw)
            p = parse_prediction(raw)
            d = {"intent": p.intent, "mood": p.mood, "valid": p.valid, "raw": raw}
            if err:
                d["error"] = err
            out.append(d)
        return out
