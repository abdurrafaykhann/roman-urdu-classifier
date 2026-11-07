"""Volunteer collection page (Gradio). Shows a scenario card; the volunteer types the message they would really send.

    pip install gradio
    python tools/collect_app.py --share        # share=True gives a temporary public link for friends and family

Messages with phone numbers, emails or links are rejected. Output: data/human/submissions.jsonl
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from ruc.human.cards import make_cards
from ruc.human.store import add_submission, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
SUBS = ROOT / "data" / "human" / "submissions.jsonl"
NOTICE = ("Your message will be published as part of a public dataset (Hugging Face). Do not include real names, phone numbers, "
          "addresses or links. Write it the way you would really text the bakery.")


def main() -> None:
    import gradio as gr

    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--lan", action="store_true", help="listen on the local network so phones on the same Wi-Fi can open it")
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()
    cards = make_cards()
    by_id = {c["card_id"]: c for c in cards}

    def pick(contributor: str):
        done = {s["card_id"] for s in read_jsonl(SUBS) if s["contributor"] == contributor}
        left = [c for c in cards if c["card_id"] not in done]
        if not left:
            return "", "All cards done. Thank you!", ""
        c = random.choice(left)
        return c["card_id"], c["instruction"], ""

    def submit(contributor, card_id, text):
        if not contributor.strip():
            return "Enter a nickname first (not your real name).", card_id, by_id.get(card_id, {}).get("instruction", ""), text
        rec = add_submission(SUBS, text, contributor.strip(), card_id)
        if rec is None:
            return "Not saved: empty, or it contains a phone number, email or link.", card_id, by_id.get(card_id, {}).get("instruction", ""), text
        cid, instr, _ = pick(contributor.strip())
        n = sum(s["contributor"] == contributor.strip() for s in read_jsonl(SUBS))
        return f"Saved. You have written {n}. Next card below.", cid, instr, ""

    with gr.Blocks(title="Write a bakery message") as demo:
        gr.Markdown("# Write messages to a bakery\n" + NOTICE)
        who = gr.Textbox(label="Nickname")
        card = gr.Textbox(label="Card id", interactive=False, visible=False)
        instr = gr.Textbox(label="Your card", interactive=False, lines=4)
        msg = gr.Textbox(label="Your message", lines=3)
        status = gr.Markdown()
        start = gr.Button("Get a card")
        send = gr.Button("Submit and next", variant="primary")
        start.click(pick, who, [card, instr, msg])
        send.click(submit, [who, card, msg], [status, card, instr, msg])
    if args.lan:
        import socket

        ip = socket.gethostbyname(socket.gethostname())
        print("Send people on the SAME Wi-Fi this link:  http://" + ip + ":" + str(args.port))
    demo.launch(share=args.share, server_port=args.port, server_name="0.0.0.0" if args.lan else "127.0.0.1")


if __name__ == "__main__":
    main()
