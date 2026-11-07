"""QLoRA fine-tune of a small instruction LLM to emit {"intent": ..., "mood": ...}, then evaluate it.

    python scripts/train_lora.py --config configs/lora_qwen.yaml --seeds 13 42 2026 --save
Needs a GPU (Kaggle T4: ~7-10 GB in 4-bit). See notebooks/kaggle_train_lora.ipynb.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from ruc.eval.cost import self_hosted_per_1k
from ruc.eval.metrics import aggregate_seeds, evaluate, measure_latency
from ruc.models.base import load_jsonl
from ruc.models.llm_lora import LoraConfig, train_lora
from ruc.tracking import git_hash, make_tracker

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 2026])
    ap.add_argument("--tag", default="")
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(ROOT))
    args = ap.parse_args()
    data, out_root = Path(args.data_dir), Path(args.out_dir)
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if "target_modules" in raw:
        raw["target_modules"] = tuple(raw["target_modules"])
    base = LoraConfig(**raw)
    train, val = load_jsonl(data / "processed" / "train.jsonl"), load_jsonl(data / "processed" / "val.jsonl")
    test_path = data / "human" / "test.jsonl"
    split, eval_rows = ("TEST (human)", load_jsonl(test_path)) if test_path.exists() else ("VAL (not the human test set)", val)
    eval_rows = eval_rows[: args.eval_limit]
    results = []
    for seed in args.seeds:
        cfg = replace(base, seed=seed)
        name = f"lora{'-' + args.tag if args.tag else ''}-s{seed}"
        tracker = make_tracker(out_root / "runs" / name, {**asdict(cfg), "git": git_hash(ROOT), "n_train": len(train), "split": split},
                               use_wandb=not args.no_wandb, name=name)
        clf = train_lora(cfg, train, tracker, run_name=name)
        texts = [r["text"] for r in eval_rows]
        preds = clf.predict(texts)
        res = evaluate(eval_rows, preds)
        lat = measure_latency(lambda t, c=clf: c.predict([t], batch_size=1), texts, warmup=2, limit=50)  # GPU latency; CPU is measured after GGUF export
        res.update(model=name, split=split, seed=seed, latency=lat, usd_per_1k=self_hosted_per_1k(lat["median_ms"]), base_model=cfg.base_model)
        (out_root / "runs" / name).mkdir(parents=True, exist_ok=True)
        (out_root / "runs" / name / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        (out_root / "runs" / name / "raw_outputs.jsonl").write_text(
            "\n".join(json.dumps({"text": t, "raw": p["raw"], "valid": p["valid"]}, ensure_ascii=False) for t, p in zip(texts, preds, strict=True)),
            encoding="utf-8")
        if args.save:
            clf.save_adapter(out_root / "checkpoints" / name)
        tracker.log({"final_intent_f1": res["intent"]["macro_f1"], "final_mood_f1": res["mood"]["macro_f1"], "json_valid": res["json_valid_rate"]})
        tracker.finish()
        results.append(res)
        print(name, split, f"intent F1 {res['intent']['macro_f1']:.3f} mood F1 {res['mood']['macro_f1']:.3f} valid JSON {res['json_valid_rate']:.3f}")
        del clf
    agg = aggregate_seeds(results)
    agg.update(split=split, tag=args.tag, seeds=args.seeds, json_valid_mean=sum(r["json_valid_rate"] for r in results) / len(results))
    (out_root / "runs" / f"lora{'-' + args.tag if args.tag else ''}-agg.json").write_text(json.dumps(agg, indent=1), encoding="utf-8")
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
