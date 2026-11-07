"""Word-level explanations for the encoder: Integrated Gradients on the input embeddings, plus occlusion as a model-agnostic check.

Why IG: it is tied to the model's own gradients and has a completeness check (attributions sum to the change in the
output), unlike raw attention weights, which are not reliable explanations. Occlusion (drop a word, watch the probability)
is slower but works for any classifier, so it also explains the TF-IDF baseline and validates IG.
"""
from __future__ import annotations

import re

import numpy as np

from ..labels import INTENT2ID, INTENTS, MOOD2ID, MOODS
from ..normalize import normalize

_WORD = re.compile(r"\S+")


def words_of(text: str) -> list[str]:
    return _WORD.findall(text)


def _target_prob(model, emb, mask, task: str, idx: int, torch) -> float:
    with torch.no_grad():
        li, lm = model(attention_mask=mask, inputs_embeds=emb)
        return float((li if task == "intent" else lm).float().softmax(-1)[0, idx])


def integrated_gradients(clf, text: str, task: str = "intent", target: str | None = None, steps: int = 32) -> dict:
    """Attribution of one task's predicted (or given) class to each whitespace word of `text` (after normalisation if the model uses it).

    Returns {"words", "scores" (signed, normalised by max abs), "raw_scores", "target", "prob", "delta"}.
    `delta` is |sum(attributions) - (p(x) - p(baseline))|: small means the integral is well approximated.
    """
    import torch  # imported here so the API and the TF-IDF/ONNX backends work without torch installed

    model, tok, cfg = clf.model, clf.tok, clf.cfg
    model.eval()
    prepared = normalize(text) if cfg.use_normalizer else text
    words = words_of(prepared)
    if not words:
        return {"words": [], "scores": [], "raw_scores": [], "target": target, "prob": 0.0, "delta": 0.0}
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=cfg.max_len, return_tensors="pt")
    word_ids = enc.word_ids(0)
    ids, mask = enc["input_ids"].to(clf.device), enc["attention_mask"].to(clf.device)
    emb_layer = model.backbone.get_input_embeddings()
    with torch.no_grad():
        emb = emb_layer(ids)
        li, lm = model(attention_mask=mask, inputs_embeds=emb)
    logits = li if task == "intent" else lm
    labels, lid = (INTENTS, INTENT2ID) if task == "intent" else (MOODS, MOOD2ID)
    tgt = lid[target] if target else int(logits.argmax(-1))
    # baseline: pad-token embedding at every position, special tokens kept so the sequence structure stays valid
    special = torch.tensor([w is None for w in word_ids], device=clf.device).unsqueeze(0)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    base = torch.where(special.unsqueeze(-1), emb, emb_layer(torch.full_like(ids, pad_id)).detach())
    total = torch.zeros_like(emb)
    for a in torch.linspace(1 / steps, 1.0, steps):
        x = (base + a * (emb - base)).detach().requires_grad_(True)
        l1, l2 = model(attention_mask=mask, inputs_embeds=x)
        p = (l1 if task == "intent" else l2).float().softmax(-1)[0, tgt]
        g, = torch.autograd.grad(p, x)
        total += g
    attr = ((emb - base) * total / steps).sum(-1)[0].detach().cpu().numpy()
    p_x = _target_prob(model, emb, mask, task, tgt, torch)
    p_b = _target_prob(model, base, mask, task, tgt, torch)
    per_word = np.zeros(len(words))
    for pos, w in enumerate(word_ids):
        if w is not None:
            per_word[w] += attr[pos]
    delta = abs(float(attr.sum()) - (p_x - p_b))
    scale = float(np.abs(per_word).max()) or 1.0
    return {"words": words, "scores": (per_word / scale).tolist(), "raw_scores": per_word.tolist(), "target": labels[tgt], "prob": p_x,
            "delta": delta}


def occlusion(predict, text: str, task: str = "intent", target: str | None = None) -> dict:
    """Drop each word in turn and measure the fall in the target class probability. `predict` = Classifier.predict (needs *_proba)."""
    words = words_of(text)
    if not words:
        return {"words": [], "scores": [], "raw_scores": [], "target": target, "prob": 0.0}
    base = predict([text])[0]
    tgt = target or base[task]
    p0 = base[f"{task}_proba"][tgt]
    variants = [" ".join(words[:i] + words[i + 1 :]) or "." for i in range(len(words))]
    out = predict(variants)
    drops = np.array([p0 - o[f"{task}_proba"][tgt] for o in out])
    scale = float(np.abs(drops).max()) or 1.0
    return {"words": words, "scores": (drops / scale).tolist(), "raw_scores": drops.tolist(), "target": tgt, "prob": p0}


def rank_correlation(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation (ties get average ranks). 1.0 for inputs shorter than 2, 0.0 if either input is constant."""
    if len(a) < 2:
        return 1.0
    from scipy.stats import rankdata

    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def to_html(words: list[str], scores: list[float]) -> str:
    """Highlighted words: green = pushes toward the predicted class, red = pushes away. Intensity = |score|."""
    from html import escape

    parts = []
    for w, s in zip(words, scores, strict=True):
        a = min(abs(s), 1.0) * 0.75
        col = f"rgba(46,160,67,{a:.2f})" if s >= 0 else f"rgba(215,58,73,{a:.2f})"
        parts.append(f'<span style="background:{col};padding:1px 3px;border-radius:3px;margin-right:2px">{escape(w)}</span>')
    return " ".join(parts)
