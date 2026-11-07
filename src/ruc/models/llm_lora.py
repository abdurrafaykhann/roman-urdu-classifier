"""Small instruction LLM fine-tuned with LoRA / QLoRA to answer with strict JSON: {"intent": ..., "mood": ...}.

Base model default: Qwen2.5-1.5B-Instruct (Apache-2.0). On a free Kaggle T4 it trains in 4-bit (QLoRA).
Loss is computed on the completion tokens only. Output is parsed with ruc.parse; an invalid output counts as a failure.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..labels import INTENTS, MOODS
from ..normalize import normalize
from ..parse import parse_prediction, to_json

IGNORE = -100

SYSTEM_SHORT = (
    "You classify WhatsApp messages sent to Sweet Crumbs Bakery in Karachi (English, Roman Urdu, Urdu script or mixed). "
    'Reply with only JSON: {"intent": ..., "mood": ...}. '
    f"intent is one of: {', '.join(INTENTS)}. mood is one of: {', '.join(MOODS)}."
)


@dataclass
class LoraConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    load_in_4bit: bool = True
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    max_len: int = 160
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 2e-4
    epochs: int = 2
    warmup_frac: float = 0.05
    weight_decay: float = 0.0
    use_normalizer: bool = False  # the LLM sees raw text by default; the ablation can switch it on
    max_new_tokens: int = 24
    seed: int = 13
    gradient_checkpointing: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_prompt(tok, text: str) -> str:
    """Chat-template prompt ending where the assistant answer starts. Falls back to a plain format for tokenizers with no template."""
    msgs = [{"role": "system", "content": SYSTEM_SHORT}, {"role": "user", "content": text}]
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"{SYSTEM_SHORT}\n\nMessage: {text}\nAnswer: "


def encode_example(tok, row: dict, cfg: LoraConfig) -> dict:
    """input_ids = prompt + completion + eos; labels are IGNORE on the prompt so only the JSON is learned."""
    text = normalize(row["text"]) if cfg.use_normalizer else row["text"]
    p = tok(build_prompt(tok, text), add_special_tokens=False)["input_ids"]
    c = tok(to_json(row["intent"], row["mood"]), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    room = cfg.max_len - len(c)
    p = p[-room:] if len(p) > room else p  # keep the end of the prompt (the message), drop the start if too long
    return {"input_ids": p + c, "labels": [IGNORE] * len(p) + c}


def collate(batch: list[dict], pad_id: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k], lab[i, :k], att[i, :k] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


class LoraClassifier:
    def __init__(self, model, tok, cfg: LoraConfig, name: str = "lora"):
        self.model, self.tok, self.cfg, self.name = model, tok, cfg, name

    @torch.no_grad()
    def predict(self, texts: list[str], batch_size: int = 16) -> list[dict]:
        self.model.eval()
        side = self.tok.padding_side
        self.tok.padding_side = "left"
        out: list[dict] = []
        try:
            prompts = [build_prompt(self.tok, normalize(t) if self.cfg.use_normalizer else t) for t in texts]
            for s in range(0, len(prompts), batch_size):
                enc = self.tok(prompts[s : s + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
                gen = self.model.generate(**enc, max_new_tokens=self.cfg.max_new_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id,
                                          eos_token_id=self.tok.eos_token_id)
                for g in gen[:, enc["input_ids"].shape[1]:]:
                    raw = self.tok.decode(g, skip_special_tokens=True)
                    p = parse_prediction(raw)
                    out.append({"intent": p.intent, "mood": p.mood, "valid": p.valid, "raw": raw})
        finally:
            self.tok.padding_side = side
        return out

    def save_adapter(self, path: str | Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        (Path(path) / "ruc_config.json").write_text(json.dumps(asdict(self.cfg), indent=1), encoding="utf-8")


def load_base(cfg: LoraConfig, device_map="auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw: dict = {"device_map": device_map}
    if cfg.load_in_4bit and torch.cuda.is_available():
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.float16)
    else:
        kw["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
    return AutoModelForCausalLM.from_pretrained(cfg.base_model, **kw), tok


def train_lora(cfg: LoraConfig, train_rows: list[dict], tracker=None, model=None, tok=None, run_name: str = "lora") -> LoraClassifier:
    from peft import LoraConfig as PeftLoraConfig
    from peft import get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup

    set_seed(cfg.seed)
    if model is None:
        model, tok = load_base(cfg)
    if getattr(model, "is_loaded_in_4bit", False):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
    elif cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, PeftLoraConfig(r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout, target_modules=list(cfg.target_modules),
                                                 task_type="CAUSAL_LM"))
    data = [encode_example(tok, r, cfg) for r in train_rows if r.get("intent") and r.get("mood")]
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    dl = DataLoader(data, batch_size=cfg.batch_size, shuffle=True, generator=g, collate_fn=lambda b: collate(b, tok.pad_token_id))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = max((len(dl) // cfg.grad_accum) * cfg.epochs, 1)
    sched = get_linear_schedule_with_warmup(opt, int(total * cfg.warmup_frac), total)
    dev = next(model.parameters()).device
    model.train()
    step = 0
    for epoch in range(cfg.epochs):
        running, n = 0.0, 0
        for i, b in enumerate(dl):
            b = {k: v.to(dev) for k, v in b.items()}
            loss = model(**b).loss / cfg.grad_accum
            loss.backward()
            running += float(loss.detach()) * cfg.grad_accum
            n += 1
            if (i + 1) % cfg.grad_accum == 0 or i + 1 == len(dl):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if tracker and step % 20 == 0:
                    tracker.log({"train_loss": running / n}, step=step)
        if tracker:
            tracker.log({"epoch": epoch, "epoch_loss": running / max(n, 1)}, step=step)
    return LoraClassifier(model, tok, cfg, name=run_name)
