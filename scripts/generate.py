"""Generate labeled bakery messages.

    python scripts/generate.py --provider templates                      # offline, no keys
    python scripts/generate.py --provider groq --per-cell 2 --max-calls 200
    python scripts/generate.py --provider gemini --max-calls 200

Resumable: finished scenario ids are skipped and LLM answers are cached in data/cache/. Keys come from the environment
(GROQ_API_KEY / GEMINI_API_KEY) or a local .env file.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ruc.data.public import write_jsonl
from ruc.gen.generate import generate
from ruc.gen.llm import Cache, CachedClient, GeminiClient, GroqClient
from ruc.gen.scenarios import build_scenarios
from ruc.gen.templates import generate_templates

ROOT = Path(__file__).resolve().parents[1]


def load_env() -> None:
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["templates", "groq", "gemini"], required=True)
    ap.add_argument("--per-cell", type=int, default=1)
    ap.add_argument("--per-call", type=int, default=15)
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--min-interval", type=float, default=2.5, help="seconds between real API calls")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--model", default=None, help="model id (default: GROQ_MODEL / GEMINI_MODEL or the built-in default)")
    ap.add_argument("--tag", default=None, help="name for the output and cache files (default: the provider); use one per model so parallel runs never share a file")
    args = ap.parse_args()
    out_dir = ROOT / "data" / "interim"
    if args.provider == "templates":
        rows = generate_templates(seed=args.seed)
        write_jsonl(rows, out_dir / "synthetic_templates.jsonl")
        print(json.dumps({"provider": "templates", "messages": len(rows)}))
        return
    load_env()
    tag = args.tag or args.provider
    inner = GroqClient(args.model, json_mode=False) if args.provider == "groq" else GeminiClient(args.model)
    client = CachedClient(inner, Cache(ROOT / "data" / "cache" / f"{tag}.jsonl"), min_interval=args.min_interval)
    stats = generate(build_scenarios(args.seed, args.per_cell), client, out_dir / f"synthetic_{tag}.jsonl",
                     n_per_call=args.per_call, max_calls=args.max_calls)
    stats.update(api_calls=client.calls, cache_hits=client.hits)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
