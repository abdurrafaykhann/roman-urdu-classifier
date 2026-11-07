"""Publish the model, dataset and Space to Hugging Face. YOU run this with your own token; it never runs automatically.

    set HF_TOKEN=...   (a write token)
    python scripts/push_to_hub.py --user <hf-username> --model-dir onnx/encoder --checkpoint checkpoints/encoder-s13 --what model dataset space

--dry-run prints what would be uploaded without sending anything.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from ruc.cards import dataset_card, model_card

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--checkpoint", help="encoder checkpoint dir (heads.pt, backbone/, tokenizer/)")
    ap.add_argument("--model-dir", help="ONNX export dir to include")
    ap.add_argument("--what", nargs="+", choices=["model", "dataset", "space"], default=["model", "dataset", "space"])
    ap.add_argument("--github", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    results = ROOT / "reports" / "results.md"
    results_md = results.read_text(encoding="utf-8") if results.exists() else None
    model_id, data_id, space_id = f"{a.user}/roman-urdu-bakery-classifier", f"{a.user}/sweet-crumbs-messages", f"{a.user}/roman-urdu-bakery-demo"
    work = Path(tempfile.mkdtemp())
    plans: list[tuple[str, str, Path]] = []
    if "model" in a.what:
        d = work / "model"
        d.mkdir()
        if a.checkpoint:
            shutil.copytree(a.checkpoint, d / "checkpoint")
        if a.model_dir:
            shutil.copytree(a.model_dir, d / "onnx")
        (d / "README.md").write_text(model_card("Roman Urdu bakery message classifier", "xlm-roberta-base", results_md, github=a.github), encoding="utf-8")
        plans.append(("model", model_id, d))
    if "dataset" in a.what:
        d = work / "dataset"
        d.mkdir()
        for split in ("train", "val"):
            f = ROOT / "data" / "processed" / f"{split}.jsonl"
            if f.exists():
                shutil.copy(f, d / f"{split}.jsonl")
        for split in ("dev", "test"):
            f = ROOT / "data" / "human" / f"{split}.jsonl"
            if f.exists():
                shutil.copy(f, d / f"{split}.jsonl")
        hs = ROOT / "reports" / "human_sets.json"
        agreement = json.loads(hs.read_text(encoding="utf-8")).get("agreement") if hs.exists() else None
        (d / "README.md").write_text(dataset_card(agreement=agreement, github=a.github), encoding="utf-8")
        shutil.copy(ROOT / "LABELS.md", d / "LABELS.md")
        plans.append(("dataset", data_id, d))
    if "space" in a.what:
        d = work / "space"
        shutil.copytree(ROOT / "space", d)
        shutil.copytree(ROOT / "src" / "ruc", d / "ruc", ignore=shutil.ignore_patterns("__pycache__"))
        (d / "model_repo.txt").write_text(model_id, encoding="utf-8")
        plans.append(("space", space_id, d))
    for kind, repo, d in plans:
        files = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
        print(f"[{kind}] {repo}: {len(files)} files, e.g. {files[:5]}")
    if a.dry_run:
        return
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    for kind, repo, d in plans:
        api.create_repo(repo, repo_type="space" if kind == "space" else kind, exist_ok=True, space_sdk="gradio" if kind == "space" else None)
        api.upload_folder(folder_path=str(d), repo_id=repo, repo_type="space" if kind == "space" else kind)
        print("uploaded", kind, f"https://huggingface.co/{'spaces/' if kind == 'space' else 'datasets/' if kind == 'dataset' else ''}{repo}")


if __name__ == "__main__":
    main()
