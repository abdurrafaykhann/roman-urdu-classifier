"""Export a trained encoder checkpoint to ONNX and an int8 dynamically quantised copy (CPU serving).

    python scripts/export_onnx.py --checkpoint checkpoints/encoder-s13 --out onnx/encoder
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from ruc.models.encoder import EncoderClassifier


class _Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids, attention_mask)


def export(clf: EncoderClassifier, out: Path, quantize: bool = True, opset: int = 17) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    clf.model.eval().to("cpu")
    ids = torch.ones((2, 12), dtype=torch.long)
    mask = torch.ones((2, 12), dtype=torch.long)
    torch.onnx.export(_Wrapper(clf.model), (ids, mask), str(out / "model.onnx"), input_names=["input_ids", "attention_mask"],
                      output_names=["intent_logits", "mood_logits"],
                      dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}, "intent_logits": {0: "b"}, "mood_logits": {0: "b"}},
                      opset_version=opset, dynamo=False)
    clf.tok.save_pretrained(out / "tokenizer")
    (out / "config.json").write_text(json.dumps({"max_len": clf.cfg.max_len, "use_normalizer": clf.cfg.use_normalizer}), encoding="utf-8")
    sizes = {"fp32_mb": (out / "model.onnx").stat().st_size / 1e6}
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(out / "model.onnx"), str(out / "model.int8.onnx"), weight_type=QuantType.QInt8)
        sizes["int8_mb"] = (out / "model.int8.onnx").stat().st_size / 1e6
    return sizes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quantize", action="store_true", help="also write an int8 copy (smaller and 3x faster, but about 9 macro-F1 points worse on this model)")
    a = ap.parse_args()
    clf = EncoderClassifier.load(a.checkpoint)
    print(export(clf, Path(a.out), a.quantize))
    shutil.copy(Path(a.checkpoint) / "config.json", Path(a.out) / "train_config.json")


if __name__ == "__main__":
    main()
