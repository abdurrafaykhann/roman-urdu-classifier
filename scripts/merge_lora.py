"""Merge a LoRA adapter into its base model (fp16) so it can be converted to GGUF.

    python scripts/merge_lora.py --adapter checkpoints/lora-s13 --out merged/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.loads((Path(a.adapter) / "ruc_config.json").read_text(encoding="utf-8"))
    base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.adapter).save_pretrained(a.out)
    print("merged ->", a.out)


if __name__ == "__main__":
    main()
