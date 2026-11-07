"""Fine-tune the multilingual encoder for one or more seeds and evaluate it.

    python scripts/train_encoder.py --config configs/encoder_xlmr.yaml --seeds 13 42 2026
    python scripts/train_encoder.py --config configs/encoder_xlmr.yaml --seeds 13 --aug spelling typos --tag aug2
    python scripts/train_encoder.py --config configs/encoder_xlmr.yaml --seeds 13 --public-aux 4000

Run on a Kaggle/Colab GPU (see notebooks/kaggle_train.ipynb). Evaluates on data/human/test.jsonl when it exists,
otherwise on validation data, and labels the output so validation numbers are never presented as test numbers.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from ruc.eval.cost import self_hosted_per_1k
from ruc.eval.metrics import aggregate_seeds, evaluate, measure_latency
from ruc.models.base import load_jsonl
from ruc.models.encoder import EncoderConfig, train_encoder
from ruc.tracking import git_hash, make_tracker

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 2026])
    ap.add_argument("--aug", nargs="*", default=None, help="override augmentation ops")
    ap.add_argument("--no-normalizer", action="store_true")
    ap.add_argument("--public-aux", type=int, default=0, help="add N weakly mood-labeled public rows (intent masked)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(ROOT))
    ap.add_argument("--save", action="store_true", help="save the checkpoint (needed for the shipped model)")
    args = ap.parse_args()
    data, out_root = Path(args.data_dir), Path(args.out_dir)
    base = EncoderConfig(**yaml.safe_load(Path(args.config).read_text(encoding="utf-8")))
    if args.aug is not None:
        base = replace(base, aug_ops=args.aug)
    if args.no_normalizer:
        base = replace(base, use_normalizer=False)
    train, val = load_jsonl(data / "processed" / "train.jsonl"), load_jsonl(data / "processed" / "val.jsonl")
    test_path = data / "human" / "test.jsonl"
    split, eval_rows = ("TEST (human)", load_jsonl(test_path)) if test_path.exists() else ("VAL (not the human test set)", val)
    results = []
    for seed in args.seeds:
        cfg = replace(base, seed=seed)
        rows = list(train)
        pub = data / "interim" / "public_uci.jsonl"
        if args.public_aux and pub.exists():
            aux = [{"text": r["text"], "mood_weak": r["mood_weak"], "source": "public"} for r in load_jsonl(pub)]
            random.Random(seed).shuffle(aux)
            rows += aux[: args.public_aux]
        name = f"encoder{'-' + args.tag if args.tag else ''}-s{seed}"
        tracker = make_tracker(out_root / "runs" / name, {**asdict(cfg), "git": git_hash(ROOT), "n_train": len(rows), "split": split},
                               use_wandb=not args.no_wandb, name=name)
        clf, hist = train_encoder(cfg, rows, val, tracker, run_name=name)
        res = evaluate(eval_rows, clf.predict([r["text"] for r in eval_rows]))
        lat = measure_latency(lambda t, c=clf: c.predict([t]), [r["text"] for r in eval_rows])
        res.update(model=name, split=split, seed=seed, history=hist, latency=lat, size_mb=clf.size_mb(),
                   usd_per_1k=self_hosted_per_1k(lat["median_ms"]), device=clf.device)
        (out_root / "runs" / name).mkdir(parents=True, exist_ok=True)
        (out_root / "runs" / name / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        if args.save:
            clf.save(out_root / "checkpoints" / name)
        tracker.log({"final_intent_f1": res["intent"]["macro_f1"], "final_mood_f1": res["mood"]["macro_f1"]})
        tracker.finish()
        results.append(res)
        print(name, split, f"intent F1 {res['intent']['macro_f1']:.3f}  mood F1 {res['mood']['macro_f1']:.3f}")
    agg = aggregate_seeds(results)
    agg.update(split=split, tag=args.tag, seeds=args.seeds)
    (out_root / "runs").mkdir(exist_ok=True)
    (out_root / "runs" / f"encoder{'-' + args.tag if args.tag else ''}-agg.json").write_text(json.dumps(agg, indent=1), encoding="utf-8")
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
