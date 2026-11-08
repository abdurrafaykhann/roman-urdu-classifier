"""FastAPI service.

    MODEL_PATH=checkpoints/encoder-s13 uvicorn ruc.serve.api:create_app --factory --port 8100

POST /classify        {"text": "...", "explain": false}  -> intent, mood, confidences, flag_for_human, language
POST /classify/batch  {"texts": ["...", ...]}            -> list of the same (max 50)
GET  /health
Optional CLASSIFIER_API_KEY: when set, requests must send the same value in the `x-api-key` header.
"""
from __future__ import annotations

import hmac
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from ..lang import detect_language
from .backends import Backend, decide_flag, load_backend

MAX_CHARS, MAX_BATCH = 1000, 50


class ClassifyIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)
    explain: bool = False


class BatchIn(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_BATCH)


def _result(text: str, pred: dict, threshold: float) -> dict:
    flag = decide_flag(pred, threshold)
    return {
        "text": text,
        "intent": pred["intent"], "intent_confidence": round(float(pred.get("intent_proba", {}).get(pred["intent"], 1.0)), 4),
        "mood": pred["mood"], "mood_confidence": round(float(pred.get("mood_proba", {}).get(pred["mood"], 1.0)), 4),
        "language": detect_language(text), **flag,
    }


def create_app(backend: Backend | None = None, flag_threshold: float | None = None, api_key: str | None = None) -> FastAPI:
    backend = backend or load_backend(os.environ["MODEL_PATH"])
    threshold = flag_threshold if flag_threshold is not None else float(os.environ.get("ANGRY_FLAG_THRESHOLD", "0.6"))
    key = api_key if api_key is not None else os.environ.get("CLASSIFIER_API_KEY", "")
    app = FastAPI(title="Roman Urdu customer message classifier", version="0.1.0")

    def auth(x_api_key: str | None = Header(default=None)) -> None:
        if key and not hmac.compare_digest(x_api_key or "", key):
            raise HTTPException(status_code=401, detail="invalid or missing x-api-key")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": backend.name}

    @app.post("/classify", dependencies=[Depends(auth)])
    def classify(body: ClassifyIn):
        if not body.text.strip():
            raise HTTPException(status_code=422, detail="text is empty")
        out = _result(body.text, backend.predict([body.text])[0], threshold)
        out["model"] = backend.name
        if body.explain:
            e = backend.explain(body.text, "intent")
            out["explanation"] = {"task": "intent", "target": e["target"], "words": e["words"], "scores": [round(s, 4) for s in e["scores"]],
                                     "completeness_error": round(float(e["delta"]), 4) if "delta" in e else None} if e else None
        return out

    @app.post("/classify/batch", dependencies=[Depends(auth)])
    def classify_batch(body: BatchIn):
        texts = [t for t in body.texts]
        if any(not t.strip() or len(t) > MAX_CHARS for t in texts):
            raise HTTPException(status_code=422, detail=f"each text must be 1-{MAX_CHARS} characters")
        return {"model": backend.name, "results": [_result(t, p, threshold) for t, p in zip(texts, backend.predict(texts), strict=True)]}

    return app
