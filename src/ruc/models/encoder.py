"""Multilingual encoder with two classification heads (intent, mood), trained jointly.

Backbone default: xlm-roberta-base. Heads sit on mean-pooled token states. Rows without an intent (public sentiment
data used as weak mood supervision) get label -100 and contribute to the mood loss only.
Training code runs on CPU for tests (tiny random backbone) and on a free Kaggle/Colab GPU for real runs.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..augment import augment
from ..eval.metrics import macro_f1
from ..labels import INTENT2ID, INTENTS, MOOD2ID, MOODS
from ..normalize import normalize

IGNORE = -100


@dataclass
class EncoderConfig:
    backbone: str = "xlm-roberta-base"
    max_len: int = 64
    batch_size: int = 32
    lr: float = 2e-5
    head_lr: float = 1e-3
    epochs: int = 5
    patience: int = 2
    warmup_frac: float = 0.1
    weight_decay: float = 0.01
    dropout: float = 0.1
    use_normalizer: bool = True
    aug_ops: list[str] = field(default_factory=list)  # names from ruc.augment.AUGMENTATIONS
    aug_p: float = 0.5  # chance a training message is augmented in a given epoch
    class_weighting: bool = True
    fp16: bool = True
    seed: int = 13
    num_workers: int = 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultiTaskModel(nn.Module):
    def __init__(self, backbone: nn.Module, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden, len(INTENTS))
        self.mood_head = nn.Linear(hidden, len(MOODS))

    def pooled(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        kw = {"inputs_embeds": inputs_embeds} if inputs_embeds is not None else {"input_ids": input_ids}
        h = self.backbone(attention_mask=attention_mask, **kw).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        x = self.drop(self.pooled(input_ids, attention_mask, inputs_embeds))
        return self.intent_head(x), self.mood_head(x)


class TextDataset(Dataset):
    """Tokenises on the fly so augmentation can differ per epoch (seeded by seed, epoch, index)."""

    def __init__(self, rows: list[dict], tokenizer, cfg: EncoderConfig, train: bool):
        self.rows, self.tok, self.cfg, self.train, self.epoch = rows, tokenizer, cfg, train, 0

    def __len__(self):
        return len(self.rows)

    def text_at(self, i: int) -> str:
        r = self.rows[i]
        t = r["text"]
        if self.train and self.cfg.aug_ops:
            rng = random.Random(self.cfg.seed * 1_000_003 + self.epoch * 10_007 + i)
            if rng.random() < self.cfg.aug_p:
                t = augment(t, rng.randrange(1 << 30), self.cfg.aug_ops, r.get("mood") or r.get("mood_weak"))
        return normalize(t) if self.cfg.use_normalizer else t

    def __getitem__(self, i):
        r = self.rows[i]
        return {"text": self.text_at(i), "intent": INTENT2ID.get(r.get("intent"), IGNORE),
                "mood": MOOD2ID.get(r.get("mood") or r.get("mood_weak"), IGNORE)}


def collate(batch, tok, max_len: int):
    enc = tok([b["text"] for b in batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    enc["intent"] = torch.tensor([b["intent"] for b in batch])
    enc["mood"] = torch.tensor([b["mood"] for b in batch])
    return enc


def class_weights(rows: list[dict], key: str, ids: dict[str, int]) -> torch.Tensor:
    counts = np.zeros(len(ids))
    for r in rows:
        v = r.get(key) or (r.get("mood_weak") if key == "mood" else None)
        if v in ids:
            counts[ids[v]] += 1
    counts = np.maximum(counts, 1)
    w = (counts.sum() / counts) ** 0.5  # inverse sqrt frequency: helps rare classes without wrecking the common ones
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class EncoderClassifier:
    def __init__(self, model: MultiTaskModel, tokenizer, cfg: EncoderConfig, device: str = "cpu", name: str = "encoder"):
        self.model, self.tok, self.cfg, self.device, self.name = model.to(device), tokenizer, cfg, device, name

    @torch.no_grad()
    def predict(self, texts: list[str], batch_size: int = 64) -> list[dict]:
        self.model.eval()
        out: list[dict] = []
        prep = [normalize(t) if self.cfg.use_normalizer else t for t in texts]
        for s in range(0, len(prep), batch_size):
            enc = self.tok(prep[s : s + batch_size], padding=True, truncation=True, max_length=self.cfg.max_len, return_tensors="pt").to(self.device)
            li, lm = self.model(enc["input_ids"], enc["attention_mask"])
            pi, pm = li.float().softmax(-1).cpu().numpy(), lm.float().softmax(-1).cpu().numpy()
            for a, b in zip(pi, pm, strict=True):
                out.append({"intent": INTENTS[int(a.argmax())], "mood": MOODS[int(b.argmax())], "valid": True,
                            "intent_proba": dict(zip(INTENTS, map(float, a), strict=True)),
                            "mood_proba": dict(zip(MOODS, map(float, b), strict=True))})
        return out

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        self.model.backbone.save_pretrained(p / "backbone")
        self.tok.save_pretrained(p / "tokenizer")
        torch.save({"intent_head": self.model.intent_head.state_dict(), "mood_head": self.model.mood_head.state_dict()}, p / "heads.pt")
        (p / "config.json").write_text(json.dumps(asdict(self.cfg), indent=1), encoding="utf-8")

    @staticmethod
    def load(path: str | Path, device: str = "cpu") -> EncoderClassifier:
        from transformers import AutoModel, AutoTokenizer

        p = Path(path)
        cfg = EncoderConfig(**json.loads((p / "config.json").read_text(encoding="utf-8")))
        backbone = AutoModel.from_pretrained(p / "backbone")
        tok = AutoTokenizer.from_pretrained(p / "tokenizer")
        model = MultiTaskModel(backbone, backbone.config.hidden_size, cfg.dropout)
        heads = torch.load(p / "heads.pt", map_location="cpu", weights_only=True)
        model.intent_head.load_state_dict(heads["intent_head"])
        model.mood_head.load_state_dict(heads["mood_head"])
        return EncoderClassifier(model, tok, cfg, device, name=p.name)

    def size_mb(self) -> float:
        return sum(p.numel() * p.element_size() for p in self.model.parameters()) / 1e6


def evaluate_rows(clf: EncoderClassifier, rows: list[dict]) -> dict:
    preds = clf.predict([r["text"] for r in rows])
    lab = [r for r in rows if r.get("intent") in INTENT2ID]
    pr = [p for r, p in zip(rows, preds, strict=True) if r.get("intent") in INTENT2ID]
    return {
        "intent_f1": macro_f1([r["intent"] for r in lab], [p["intent"] for p in pr], INTENTS),
        "mood_f1": macro_f1([r["mood"] for r in lab], [p["mood"] for p in pr], MOODS),
    }


def train_encoder(cfg: EncoderConfig, train_rows: list[dict], val_rows: list[dict], tracker=None, backbone: nn.Module | None = None,
                  tokenizer=None, device: str | None = None, run_name: str = "encoder") -> tuple[EncoderClassifier, list[dict]]:
    """Fine-tune and return the best-on-validation model plus per-epoch history."""
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(cfg.seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = tokenizer or AutoTokenizer.from_pretrained(cfg.backbone)
    bb = backbone or AutoModel.from_pretrained(cfg.backbone)
    model = MultiTaskModel(bb, bb.config.hidden_size, cfg.dropout).to(device)
    ds = TextDataset(train_rows, tok, cfg, train=True)
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, generator=g, num_workers=cfg.num_workers,
                    collate_fn=lambda b: collate(b, tok, cfg.max_len))
    head_params = list(model.intent_head.parameters()) + list(model.mood_head.parameters())
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": cfg.lr}, {"params": head_params, "lr": cfg.head_lr}],
                            weight_decay=cfg.weight_decay)
    total = max(len(dl) * cfg.epochs, 1)
    sched = get_linear_schedule_with_warmup(opt, int(total * cfg.warmup_frac), total)
    wi = class_weights(train_rows, "intent", INTENT2ID).to(device) if cfg.class_weighting else None
    wm = class_weights(train_rows, "mood", MOOD2ID).to(device) if cfg.class_weighting else None
    ce_i, ce_m = nn.CrossEntropyLoss(weight=wi, ignore_index=IGNORE), nn.CrossEntropyLoss(weight=wm, ignore_index=IGNORE)
    use_amp = cfg.fp16 and device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    clf = EncoderClassifier(model, tok, cfg, device, name=run_name)
    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(cfg.epochs):
        ds.epoch = epoch
        model.train()
        running = 0.0
        for step, b in enumerate(dl):
            b = b.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                li, lm = model(b["input_ids"], b["attention_mask"])
            loss = 0.0
            if (b["intent"] != IGNORE).any():
                loss = loss + ce_i(li.float(), b["intent"])
            if (b["mood"] != IGNORE).any():
                loss = loss + ce_m(lm.float(), b["mood"])
            if not torch.is_tensor(loss):
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += float(loss.detach())
            if tracker and step % 50 == 0:
                tracker.log({"train_loss": float(loss.detach())}, step=epoch * len(dl) + step)
        m = evaluate_rows(clf, val_rows)
        score = (m["intent_f1"] + m["mood_f1"]) / 2
        rec = {"epoch": epoch, "train_loss": running / max(len(dl), 1), **m, "val_score": score}
        history.append(rec)
        if tracker:
            tracker.log(rec, step=(epoch + 1) * len(dl))
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return clf, history
