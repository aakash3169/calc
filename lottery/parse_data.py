"""
Parse raw Set for Life CSV into clean draws.json.
Uses only post-March 2020 draws (draw 1691+) where the game uses 7 main
numbers from 1–44 plus 2 supplementary numbers.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent

def parse():
    draws = []
    with open(ROOT / "set-for-life-raw.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            draw_num = int(row["Draw number"])
            if draw_num < 1691:
                continue
            nums = []
            for i in range(1, 9):
                v = row.get(f"Winning Number {i}", "").strip()
                if v:
                    nums.append(int(v))
            supps = []
            for i in range(1, 3):
                v = row.get(f"Supplementary Number {i}", "").strip()
                if v:
                    supps.append(int(v))
            if len(nums) != 7:
                continue
            draws.append({
                "draw": draw_num,
                "date": row["Draw date"].strip(),
                "numbers": nums,
                "supps": supps,
            })

    draws.sort(key=lambda d: d["draw"])
    out = ROOT / "lottery" / "draws.json"
    out.write_text(json.dumps(draws, indent=2))
    print(f"Saved {len(draws)} draws to {out}")
    return draws

if __name__ == "__main__":
    parse()
