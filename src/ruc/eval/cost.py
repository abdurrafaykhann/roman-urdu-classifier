"""Cost per 1,000 messages. Every number here is an assumption, stated in the README next to the table.

Self-hosted: CPU-seconds per message x a price per CPU-second (a small cloud VM). Hosted API: tokens x list price.
Prices change; edit the constants and re-run the report. A free tier makes the cash cost $0 but not the rate limit.
"""
from __future__ import annotations

ASSUMED_CPU_USD_PER_HOUR = 0.04  # ~2 vCPU general-purpose cloud VM, on-demand
GROQ_LLAMA_70B_USD_PER_M_TOKENS = {"in": 0.59, "out": 0.79}  # list price at time of writing; check console.groq.com/docs/pricing


def self_hosted_per_1k(cpu_ms_per_message: float, usd_per_hour: float = ASSUMED_CPU_USD_PER_HOUR) -> float:
    return cpu_ms_per_message / 1000 * (usd_per_hour / 3600) * 1000


def api_per_1k(tokens_in_per_message: float, tokens_out_per_message: float, price: dict | None = None) -> float:
    p = price or GROQ_LLAMA_70B_USD_PER_M_TOKENS
    return (tokens_in_per_message * p["in"] + tokens_out_per_message * p["out"]) / 1_000_000 * 1000


def approx_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for Latin text, 2 for Urdu script). Used only for cost estimates."""
    ar = sum(1 for ch in text if "؀" <= ch <= "ۿ")
    return max(1, int((len(text) - ar) / 4 + ar / 2))
