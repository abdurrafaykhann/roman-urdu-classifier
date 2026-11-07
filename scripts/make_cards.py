"""Write scenario cards for volunteers to data/human/cards.csv (columns: card_id, instruction, message)."""
from __future__ import annotations

import argparse
from pathlib import Path

from ruc.human.cards import make_cards, write_cards_csv

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=700)
    n = ap.parse_args().n
    write_cards_csv(make_cards(n), ROOT / "data" / "human" / "cards.csv")
    print(f"wrote {n} cards to data/human/cards.csv")
