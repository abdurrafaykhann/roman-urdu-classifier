"""CPU tests: a tiny random GPT-2 and a character tokenizer. Checks masking, training, generation and JSON validity plumbing."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from transformers import BatchEncoding, GPT2Config, GPT2LMHeadModel  # noqa: E402

from ruc.models.llm_lora import (  # noqa: E402
    IGNORE,
    LoraClassifier,
    LoraConfig,
    build_prompt,
    collate,
    encode_example,
    train_lora,
)
from ruc.parse import to_json  # noqa: E402

CHARS = list('abcdefghijklmnopqrstuvwxyz0123456789 .,!?:{}"_-\n')


class CharTok:
    chat_template = None
    padding_side = "right"

    def __init__(self):
        self.itos = ["<pad>", "<eos>"] + CHARS
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.pad_token_id, self.eos_token_id, self.pad_token = 0, 1, "<pad>"

    def _ids(self, s):
        return [self.stoi.get(c, self.stoi[" "]) for c in s.lower()]

    def __call__(self, text, add_special_tokens=False, return_tensors=None, padding=False):
        if isinstance(text, str):
            return {"input_ids": self._ids(text)}
        seqs = [self._ids(t) for t in text]
        n = max(map(len, seqs))
        ids, att = [], []
        for s in seqs:
            pad = [0] * (n - len(s))
            ids.append(pad + s if self.padding_side == "left" else s + pad)
            att.append([0] * len(pad) + [1] * len(s) if self.padding_side == "left" else [1] * len(s) + [0] * len(pad))
        return BatchEncoding({"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(att)})

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.itos[int(i)] for i in ids if int(i) > 1 or not skip_special_tokens)


def tiny_model(vocab):
    return GPT2LMHeadModel(GPT2Config(vocab_size=vocab, n_embd=64, n_layer=2, n_head=2, n_positions=640, bos_token_id=1, eos_token_id=1))


CFG = LoraConfig(load_in_4bit=False, target_modules=("c_attn",), max_len=500, batch_size=4, grad_accum=1, lr=3e-3, epochs=60, r=8, alpha=16,
                 gradient_checkpointing=False, max_new_tokens=40, seed=1)
ROWS = [{"text": "where is my order", "intent": "order_status", "mood": "neutral"},
        {"text": "bad service!!", "intent": "complaint", "mood": "angry"}]


def test_build_prompt_fallback_and_encode_masks_prompt():
    tok = CharTok()
    assert "where is my order" in build_prompt(tok, "where is my order")
    ex = encode_example(tok, ROWS[0], CFG)
    assert len(ex["input_ids"]) == len(ex["labels"])
    n_comp = sum(l != IGNORE for l in ex["labels"])  # noqa: E741
    comp = tok.decode([t for t, l in zip(ex["input_ids"], ex["labels"], strict=True) if l != IGNORE])  # noqa: E741
    assert comp == to_json("order_status", "neutral") and ex["labels"][-1] == tok.eos_token_id and n_comp == len(comp) + 1
    assert all(l == IGNORE for l in ex["labels"][: len(ex["labels"]) - n_comp])  # noqa: E741


def test_long_prompt_is_truncated_from_the_left_and_completion_kept():
    tok = CharTok()
    cfg = LoraConfig(max_len=60)
    ex = encode_example(tok, {"text": "x" * 500, "intent": "order", "mood": "happy"}, cfg)
    assert len(ex["input_ids"]) == 60
    assert tok.decode([t for t, l in zip(ex["input_ids"], ex["labels"], strict=True) if l != IGNORE]) == to_json("order", "happy")  # noqa: E741


def test_collate_pads_and_masks():
    tok = CharTok()
    b = collate([encode_example(tok, r, CFG) for r in ROWS], 0)
    assert b["input_ids"].shape == b["labels"].shape == b["attention_mask"].shape
    assert (b["labels"][b["attention_mask"] == 0] == IGNORE).all()


class ListTracker:
    def __init__(self):
        self.logs = []

    def log(self, data, step=None):
        self.logs.append(data)


def test_training_reduces_loss_and_restores_tokenizer_state():
    tok = CharTok()
    cfg = LoraConfig(**{**CFG.__dict__, "epochs": 40, "lr": 1e-2, "grad_accum": 1})
    tr = ListTracker()
    clf = train_lora(cfg, ROWS * 4, tracker=tr, model=tiny_model(len(tok.itos)), tok=tok)
    losses = [d["epoch_loss"] for d in tr.logs if "epoch_loss" in d]
    assert isinstance(clf, LoraClassifier) and losses[-1] < losses[0] * 0.97
    clf.predict(["where is my order"])
    assert tok.padding_side == "right"


def test_predict_parses_generated_json_and_counts_invalid():
    tok = CharTok()
    from peft import LoraConfig as PL
    from peft import get_peft_model

    clf = LoraClassifier(get_peft_model(tiny_model(len(tok.itos)), PL(r=4, target_modules=["c_attn"], task_type="CAUSAL_LM")), tok, CFG)
    answers = iter([to_json("payment", "angry"), "i think it is payment"])

    def fake_generate(input_ids, attention_mask, **kw):
        outs = []
        for row in input_ids:
            ans = tok(next(answers))["input_ids"] + [tok.eos_token_id]
            outs.append(torch.cat([row, torch.tensor(ans)]))
        n = max(len(o) for o in outs)
        return torch.stack([torch.nn.functional.pad(o, (0, n - len(o))) for o in outs])

    clf.model.generate = fake_generate
    out = clf.predict(["card se payment", "kya hai ye"], batch_size=2)
    assert (out[0]["intent"], out[0]["mood"], out[0]["valid"]) == ("payment", "angry", True)
    assert out[1]["valid"] is False and out[1]["intent"] == "other"


def test_predict_failure_is_reported_not_raised():
    tok = CharTok()
    model = tiny_model(len(tok.itos))
    from peft import LoraConfig as PL
    from peft import get_peft_model

    clf = LoraClassifier(get_peft_model(model, PL(r=4, target_modules=["c_attn"], task_type="CAUSAL_LM")), tok, CFG)
    out = clf.predict(["hello"])  # an untrained model will not produce the JSON
    assert out[0]["valid"] is False and (out[0]["intent"], out[0]["mood"]) == ("other", "neutral")


def test_save_adapter(tmp_path):
    tok = CharTok()
    tok.save_pretrained = lambda p: None
    cfg = LoraConfig(load_in_4bit=False, target_modules=("c_attn",), epochs=1, batch_size=2, grad_accum=1, gradient_checkpointing=False)
    clf = train_lora(cfg, ROWS, model=tiny_model(len(tok.itos)), tok=tok)
    clf.save_adapter(tmp_path / "ad")
    assert (tmp_path / "ad" / "adapter_config.json").exists() and (tmp_path / "ad" / "ruc_config.json").exists()
