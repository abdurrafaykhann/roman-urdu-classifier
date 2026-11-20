"""Baseline: TF-IDF (character n-grams + word n-grams) and logistic regression, one model per task. CPU only."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ..normalize import normalize


class TfidfClassifier:
    def __init__(self, use_normalizer: bool = True, C: float = 10.0, char_range: tuple[int, int] = (2, 5), seed: int = 13,
                 name: str = "tfidf-lr"):
        self.use_normalizer, self.C, self.char_range, self.seed, self.name = use_normalizer, C, char_range, seed, name
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=char_range, sublinear_tf=True, min_df=2)
        self.word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b", min_df=1)
        self.models: dict[str, LogisticRegression] = {}

    def _prep(self, texts: list[str]) -> list[str]:
        return [normalize(t) if self.use_normalizer else t.lower() for t in texts]

    def _features(self, texts: list[str], fit: bool = False):
        t = self._prep(texts)
        if fit:
            return hstack([self.char.fit_transform(t), self.word.fit_transform(t)]).tocsr()
        return hstack([self.char.transform(t), self.word.transform(t)]).tocsr()

    def fit(self, rows: list[dict], sample_weight: list[float] | None = None) -> TfidfClassifier:
        X = self._features([r["text"] for r in rows], fit=True)
        for task in ("intent", "mood"):
            m = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced", random_state=self.seed)
            m.fit(X, [r[task] for r in rows], sample_weight=sample_weight)
            self.models[task] = m
        return self

    def predict(self, texts: list[str]) -> list[dict]:
        X = self._features(texts)
        out = [{"valid": True} for _ in texts]
        for task in ("intent", "mood"):
            m = self.models[task]
            proba = m.predict_proba(X)
            for i, row in enumerate(proba):
                k = int(np.argmax(row))
                out[i][task] = str(m.classes_[k])
                out[i][f"{task}_proba"] = {str(c): float(p) for c, p in zip(m.classes_, row, strict=True)}
        return out

    def size_mb(self) -> float:
        return len(pickle.dumps((self.char, self.word, self.models))) / 1e6

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> TfidfClassifier:
        with open(path, "rb") as f:
            return pickle.load(f)  # only ever load files this project wrote itself
