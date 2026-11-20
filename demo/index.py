"""Vercel entry point (zero-config FastAPI). Serves the page at / and the classifier at POST /api/classify.

The classification logic lives in core/classify.py; this file only does HTTP.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "core"))

import classify as core  # noqa: E402

app = FastAPI(title="Roman Urdu message classifier demo", docs_url=None, redoc_url=None)


@app.get("/")
def page():
    return FileResponse(HERE / "index.html", media_type="text/html; charset=utf-8")


@app.get("/api/classify")
def info():
    return {"ok": True, "models": ["tfidf", "gemini"], "gemini_enabled": bool(os.environ.get("GEMINI_API_KEY"))}


@app.post("/api/classify")
async def classify(request: Request):
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError
    except Exception:
        return JSONResponse({"error": "Send JSON like {\"text\": \"...\"}."}, status_code=400, headers={"cache-control": "no-store"})
    ip = (request.headers.get("x-forwarded-for") or "unknown").split(",")[0].strip()
    code, obj = core.classify(payload, ip)
    return JSONResponse(obj, status_code=code, headers={"cache-control": "no-store"})
