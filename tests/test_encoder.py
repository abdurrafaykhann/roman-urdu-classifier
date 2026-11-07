"""CPU tests with a tiny random BERT and a character vocabulary. No downloads, no GPU."""
import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import BertConfig, BertModel, BertTokenizerFast  # noqa: E402

from ruc.labels import INTENT2ID, INTENTS, MOOD2ID, MOODS  # noqa: E402
from ruc.models.encoder import (  # noqa: E402
    IGNORE,
    EncoderClassifier,
    EncoderConfig,
    MultiTaskModel,
    TextDataset,
    class_weights,
    set_seed,
    train_encoder,
)
from ruc.tracking import LocalTracker  # noqa: E402


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    d = tmp_path_factory.mktemp("vocab")
    chars = list("abcdefghijklmnopqrstuvwxyz0123456789 .,!?")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars if c != " "]
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    return BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)


def tiny_backbone(vocab_size):
    return BertModel(BertConfig(vocab_size=vocab_size, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                                max_position_embeddings=80))


def rows():
    base = [("where is my order", "order_status", "neutral"), ("cake price please", "price_or_menu", "neutral"),
            ("bad service!!!", "complaint", "angry"), ("thanks a lot", "greeting_or_thanks", "happy")]
    return [{"text": t, "intent": i, "mood": m} for t, i, m in base for _ in range(6)]


def test_model_shapes_and_masked_labels(tok):
    cfg = EncoderConfig(max_len=16, batch_size=4)
    m = MultiTaskModel(tiny_backbone(len(tok)), 32)
    enc = tok(["abc def", "x"], padding=True, return_tensors="pt")
    li, lm = m(enc["input_ids"], enc["attention_mask"])
    assert li.shape == (2, len(INTENTS)) and lm.shape == (2, len(MOODS))
    ds = TextDataset([{"text": "hi", "mood_weak": "happy"}, {"text": "yo", "intent": "order", "mood": "angry"}], tok, cfg, True)
    assert ds[0]["intent"] == IGNORE and ds[0]["mood"] == MOOD2ID["happy"] and ds[1]["intent"] == INTENT2ID["order"]


def test_dataset_augmentation_is_seeded_and_epoch_dependent(tok):
    cfg = EncoderConfig(aug_ops=["typos"], aug_p=1.0, seed=3, use_normalizer=False)
    r = [{"text": "mujhe chocolate cake chahiye", "intent": "order", "mood": "neutral"}]
    a, b = TextDataset(r, tok, cfg, True), TextDataset(r, tok, cfg, True)
    assert a.text_at(0) == b.text_at(0)
    outs = set()
    for e in range(8):
        a.epoch = e
        outs.add(a.text_at(0))
    assert len(outs) > 1
    ev = TextDataset(r, tok, cfg, train=False)
    assert ev.text_at(0) == r[0]["text"]  # never augment evaluation data


def test_class_weights_favour_rare_classes():
    r = [{"intent": "order", "mood": "neutral"}] * 9 + [{"intent": "other", "mood": "angry"}]
    w = class_weights(r, "intent", INTENT2ID)
    assert w[INTENT2ID["other"]] > w[INTENT2ID["order"]]


def test_tracker_writes_log(tmp_path):
    t = LocalTracker(tmp_path / "r", {"a": 1})
    t.log({"loss": 0.5}, step=1)
    assert json.loads((tmp_path / "r" / "log.jsonl").read_text().splitlines()[0])["loss"] == 0.5
    assert json.loads((tmp_path / "r" / "config.json").read_text())["a"] == 1


def test_training_runs_is_deterministic_and_roundtrips(tok, tmp_path):
    cfg = EncoderConfig(max_len=16, batch_size=8, epochs=3, patience=3, lr=5e-3, head_lr=5e-3, fp16=False, seed=5, use_normalizer=False)
    data = rows()

    def run():
        set_seed(5)
        return train_encoder(cfg, data, data, tracker=LocalTracker(tmp_path / "run"), backbone=tiny_backbone(len(tok)), tokenizer=tok,
                             device="cpu")

    clf1, hist1 = run()
    clf2, hist2 = run()
    assert len(hist1) >= 1 and hist1[0]["train_loss"] == pytest.approx(hist2[0]["train_loss"], rel=1e-4)
    texts = ["where is my order", "bad service!!!"]
    p1, p2 = clf1.predict(texts), clf2.predict(texts)
    assert [x["intent"] for x in p1] == [x["intent"] for x in p2]
    assert abs(sum(p1[0]["intent_proba"].values()) - 1) < 1e-4 and p1[0]["valid"]
    clf1.save(tmp_path / "ckpt")
    back = EncoderClassifier.load(tmp_path / "ckpt")
    for a, b in zip(p1, back.predict(texts), strict=True):
        assert a["intent"] == b["intent"] and a["mood"] == b["mood"]
    assert clf1.size_mb() > 0
    assert (tmp_path / "run" / "log.jsonl").exists()


def test_training_learns_something_on_separable_data(tok):
    cfg = EncoderConfig(max_len=16, batch_size=8, epochs=25, patience=25, lr=3e-3, head_lr=1e-2, fp16=False, seed=1, use_normalizer=False,
                        class_weighting=False)
    data = rows()
    clf, hist = train_encoder(cfg, data, data, backbone=tiny_backbone(len(tok)), tokenizer=tok, device="cpu")
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert max(h["intent_f1"] for h in hist) > 0.5
