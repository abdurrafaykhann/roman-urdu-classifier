"""Blind labeling app (Gradio): one message at a time, no model suggestion, saved after every click, resumes where you stopped.

    pip install gradio
    python tools/label_app.py --annotator me
    python tools/label_app.py --annotator friend --subset data/human/second_pass_ids.txt     # second annotator, for kappa

Labels go to data/human/labels_<annotator>.jsonl. You may also fix the text (typos in the volunteer's message are fine to
keep; fix only if the message is unreadable or contains private details).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ruc.human.store import latest_labels, next_item, read_jsonl, save_label
from ruc.labels import INTENTS, LANGS, MOODS

ROOT = Path(__file__).resolve().parents[1]
HUMAN = ROOT / "data" / "human"


def main() -> None:
    import gradio as gr

    ap = argparse.ArgumentParser()
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--subset", default=None, help="text file with one submission id per line")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    labels_path = HUMAN / f"labels_{args.annotator}.jsonl"
    subset = set(Path(args.subset).read_text().split()) if args.subset else None

    def load():
        subs = read_jsonl(HUMAN / "submissions.jsonl")
        labels = latest_labels(labels_path)
        item = next_item(subs, labels, subset, seed=sum(map(ord, args.annotator)))
        total = len([s for s in subs if subset is None or s["id"] in subset])
        prog = f"{len(labels)} / {total} labeled"
        if item is None:
            return "", "", None, None, None, "", False, prog + ". All done!"
        return item["id"], item["text"], None, None, None, item["text"], False, prog

    def save(item_id, intent, mood, lang, text, ambiguous):
        if not item_id:
            return load()
        if not (intent and mood and lang):
            out = list(load())
            out[-1] = "Pick intent, mood and language first."
            return tuple(out[:2]) + (intent, mood, lang) + tuple(out[5:])
        orig = next((s["text"] for s in read_jsonl(HUMAN / "submissions.jsonl") if s["id"] == item_id), "")
        save_label(labels_path, item_id, args.annotator, intent, mood, lang, text if text.strip() != orig.strip() else "", ambiguous)
        return load()

    with gr.Blocks(title="Label messages") as demo:
        gr.Markdown("## Label the message (see LABELS.md)")
        item_id = gr.Textbox(visible=False)
        shown = gr.Textbox(label="Message", interactive=False, lines=3)
        intent = gr.Radio(INTENTS, label="Intent")
        mood = gr.Radio(MOODS, label="Mood")
        lang = gr.Radio(LANGS, label="Language")
        text = gr.Textbox(label="Fix text (optional)", lines=2)
        amb = gr.Checkbox(label="Ambiguous (could be two intents)")
        prog = gr.Markdown()
        outs = [item_id, shown, intent, mood, lang, text, amb, prog]
        gr.Button("Save and next", variant="primary").click(save, [item_id, intent, mood, lang, text, amb], outs)
        demo.load(load, None, outs)
    demo.launch(server_port=args.port)


if __name__ == "__main__":
    main()
