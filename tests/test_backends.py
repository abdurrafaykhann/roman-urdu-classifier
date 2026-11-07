import importlib.util
import sys
from pathlib import Path

import pytest

from ruc.models.tfidf import TfidfClassifier
from ruc.serve.backends import TfidfBackend, decide_flag, load_backend


def tfidf_backend():
    rows = []
    for t in ["mera order kahan hai", "order kahan hai abhi", "where is my order"]:
        rows.append({"text": t, "intent": "order_status", "mood": "neutral"})
    for t in ["cake kitne ka hai", "price of cake", "cake ka rate batao"]:
        rows.append({"text": t, "intent": "price_or_menu", "mood": "neutral"})
    for t in ["bakwas service!!!", "worst service!!!", "nikammay log bakwas"]:
        rows.append({"text": t, "intent": "complaint", "mood": "angry"})
    return TfidfBackend(TfidfClassifier(seed=1).fit(rows * 3))


def test_decide_flag_threshold():
    assert decide_flag({"mood": "angry", "mood_proba": {"angry": 0.9}})["flag_for_human"] is True
    assert decide_flag({"mood": "angry", "mood_proba": {"angry": 0.4}})["flag_for_human"] is False
    assert decide_flag({"mood": "neutral", "mood_proba": {"angry": 0.99}})["flag_for_human"] is False
    assert decide_flag({"mood": "angry"})["flag_for_human"] is True  # no probabilities (e.g. LLM output): trust the label
    assert decide_flag({"mood": "angry", "mood_proba": {"angry": 0.7}}, threshold=0.8)["flag_for_human"] is False


def test_load_backend_roundtrip_and_missing(tmp_path):
    b = tfidf_backend()
    b.clf.save(tmp_path / "m.pkl")
    lb = load_backend(tmp_path / "m.pkl")
    assert lb.predict(["mera order kahan hai"])[0]["intent"] == "order_status"
    with pytest.raises(FileNotFoundError):
        load_backend(tmp_path / "nothing")


def test_tfidf_backend_explains_by_occlusion():
    r = tfidf_backend().explain("mera order kahan hai", "intent")
    assert r["words"] == ["mera", "order", "kahan", "hai"] and len(r["scores"]) == 4


@pytest.mark.skipif(importlib.util.find_spec("onnxruntime") is None or importlib.util.find_spec("onnx") is None, reason="onnx not installed")
def test_onnx_export_matches_torch(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BertConfig, BertModel, BertTokenizerFast

    from ruc.models.encoder import EncoderClassifier, EncoderConfig, MultiTaskModel
    from ruc.serve.backends import OnnxBackend

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from export_onnx import export  # type: ignore

    words = ["where", "is", "my", "order", "cake", "price", "bad", "service"]
    (tmp_path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words), encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"), do_lower_case=True)
    torch.manual_seed(0)
    bb = BertModel(BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                              max_position_embeddings=32))
    clf = EncoderClassifier(MultiTaskModel(bb, 32, 0.0), tok, EncoderConfig(max_len=16, use_normalizer=False), "cpu")
    sizes = export(clf, tmp_path / "onnx", quantize=True)
    assert sizes["int8_mb"] < sizes["fp32_mb"]
    texts = ["where is my order", "bad service", "cake price"]
    ref = clf.predict(texts)
    fp32 = OnnxBackend(tmp_path / "onnx", quantized=False).predict(texts)
    for a, b in zip(ref, fp32, strict=True):
        assert a["intent"] == b["intent"]
        assert abs(a["intent_proba"][a["intent"]] - b["intent_proba"][a["intent"]]) < 1e-3
    q = OnnxBackend(tmp_path / "onnx", quantized=True)
    assert q.name.endswith("model.int8.onnx") and len(q.predict(texts)) == 3
    assert load_backend(tmp_path / "onnx").predict(["x"])[0]["valid"]
