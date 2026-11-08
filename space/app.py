"""Hugging Face Space (Gradio): type a message, see intent, mood, confidence and highlighted words.

The Space repo contains this file, requirements.txt, model_repo.txt and a copy of the `ruc` package (push_to_hub.py puts them there).
Set MODEL_PATH to run against a local checkpoint instead of downloading from the Hub.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import gradio as gr

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "src"):
    if p.exists():
        sys.path.insert(0, str(p))

from ruc.explain.ig import to_html  # noqa: E402
from ruc.labels import INTENTS, MOODS  # noqa: E402
from ruc.serve.backends import decide_flag, load_backend  # noqa: E402

EXAMPLES = {
    "English": ["Where is my order? It has been 2 hours!!", "Do you deliver to Bahria Town?", "Can I get a Spiderman theme cake for Saturday?"],
    "Roman Urdu": ["mera order kahan hai bhai 3 ghante ho gaye", "chocolate cake 2 pound kitne ka hai", "cake bilkul kuchla hua aya, bakwas service"],
    "Urdu script": ["میرا آرڈر کہاں ہے؟", "کیا آپ ڈی ایچ اے میں ڈیلیور کرتے ہیں؟", "بہت شکریہ، کیک زبردست تھا"],
    "Mixed": ["Mujhe kal ke liye cake chahiye, delivery free hai kya?", "payment kar di hai, screenshot bhej raha hun please check", "wah kya service hai, 2 ghante late 👏"],
}


def _load():
    path = os.environ.get("MODEL_PATH")
    if path:
        return load_backend(path)
    from huggingface_hub import snapshot_download

    repo = (HERE / "model_repo.txt").read_text(encoding="utf-8").strip()
    root = Path(snapshot_download(repo))
    return load_backend(root / "checkpoint" if (root / "checkpoint").exists() else root / "onnx")


BACKEND = _load()


def classify(text: str, task: str):
    text = (text or "").strip()
    if not text:
        return {}, {}, "", ""
    pred = BACKEND.predict([text])[0]
    flag = decide_flag(pred)
    expl = BACKEND.explain(text, "intent" if task == "intent" else "mood")
    html = to_html(expl["words"], expl["scores"]) if expl and expl["words"] else ""
    note = f"**Flag for a human: {'YES' if flag['flag_for_human'] else 'no'}** {flag['reason']}"
    if expl and expl.get("delta", 0) > 0.1:  # IG attributions should add up to the change in probability; when they do not, say so
        note += ("\n\n*Caution: the highlighted words are a rough guide for this message (integrated-gradients completeness error "
                 f"{expl['delta']:.2f}; they do not add up to the prediction, which usually happens when the model is almost certain).*")
    return (pred.get("intent_proba") or {pred["intent"]: 1.0}), (pred.get("mood_proba") or {pred["mood"]: 1.0}), html, note


with gr.Blocks(title="Roman Urdu bakery message classifier") as demo:
    gr.Markdown("# Roman Urdu bakery message classifier\nType a customer message in English, Roman Urdu, Urdu script or a mix. "
                f"Intents: {', '.join(INTENTS)}. Moods: {', '.join(MOODS)}.")
    box = gr.Textbox(label="Customer message", lines=2)
    task = gr.Radio(["intent", "mood"], value="intent", label="Highlight words that drive the...")
    btn = gr.Button("Classify", variant="primary")
    with gr.Row():
        intent = gr.Label(label="Intent", num_top_classes=4)
        mood = gr.Label(label="Mood", num_top_classes=4)
    words = gr.HTML(label="Words that drove the prediction (green = toward, red = against)")
    flag = gr.Markdown()
    btn.click(classify, [box, task], [intent, mood, words, flag])
    box.submit(classify, [box, task], [intent, mood, words, flag])
    for lang, msgs in EXAMPLES.items():
        with gr.Row():
            gr.Markdown(f"**{lang}**")
            for m in msgs:
                gr.Button(m[:40] + ("..." if len(m) > 40 else ""), size="sm").click(lambda m=m: m, None, box)
    gr.Markdown("Limits: trained mostly on synthetic bakery messages; check the model card before trusting it on other businesses. "
                "A person should review flagged chats.")

if __name__ == "__main__":
    demo.launch()
