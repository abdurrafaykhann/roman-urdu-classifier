"""Build the two zips to upload to Kaggle as datasets: ruc-code.zip (repo without data/venv) and ruc-data.zip (splits + human sets).

    python scripts/package_kaggle.py        # writes kaggle_upload/ruc-code.zip and kaggle_upload/ruc-data.zip
Upload each as a Kaggle dataset named `ruc-code` and `ruc-data`, then run the two notebooks.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_upload"
SKIP_DIRS = {".venv", ".git", "data", "runs", "checkpoints", "kaggle_upload", "__pycache__", ".pytest_cache", ".ruff_cache", "wandb", "onnx", "gguf",
             "llama.cpp", "merged", "reports", "docs"}


def add_tree(z: zipfile.ZipFile, base: Path, skip: set[str], arc_prefix: str = "") -> int:
    n = 0
    for p in sorted(base.rglob("*")):
        rel = p.relative_to(base)
        if not p.is_file() or any(part in skip or part.endswith(".egg-info") for part in rel.parts) or p.suffix in {".pyc", ".zip"}:
            continue
        if p.name.startswith(".env") or p.suffix in {".pem", ".key"} or "secret" in p.name.lower():
            continue  # never ship API keys or other secrets inside an upload
        z.write(p, arc_prefix + rel.as_posix())
        n += 1
    return n


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT / "ruc-code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        n_code = add_tree(z, ROOT, SKIP_DIRS)
    with zipfile.ZipFile(OUT / "ruc-data.zip", "w", zipfile.ZIP_DEFLATED) as z:
        n_data = 0
        for sub in ("processed", "human"):
            for p in sorted((ROOT / "data" / sub).glob("*.jsonl")):
                if p.name.startswith("labels_") or p.name.startswith("submissions"):
                    continue  # raw annotation files are not needed for training
                z.write(p, f"{sub}/{p.name}")
                n_data += 1
        pub = ROOT / "data" / "interim" / "public_uci.jsonl"
        if pub.exists():
            z.write(pub, "interim/public_uci.jsonl")
            n_data += 1
    print(f"ruc-code.zip: {n_code} files, {(OUT / 'ruc-code.zip').stat().st_size / 1e6:.1f} MB; "
          f"ruc-data.zip: {n_data} files, {(OUT / 'ruc-data.zip').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
