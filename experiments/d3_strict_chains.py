"""d3_strict_chains.py - the strict chain count (Round 219, notes/results/d3-protocol-v2.md) beside the rule (orch/handbacks/M3D.md, pre-registered 1 January 2027).

    python -m experiments.d3_strict_chains <transport dir> <replies.json> <scores.json> [<split>]

Per arm over the chain items of a split: the passes of the frozen rule, and among them the strict passes, whose named
boxes, the leading start box dropped, are exactly the expected chain. A pass with a box past the chain's end is an
overshoot: the rule forgives it, the strict count does not. An overshoot is "linked" when every extra box is where
the table leads from the box before it, else "unlinked" (pre-registered together, 1 January 2027, before any held
reply existed). Prints counts only. Changes no verdict.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.d3_multistep_screen import chain_boxes, chain_start

transport, replies_path, scores_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
split = sys.argv[4] if len(sys.argv) > 4 else "dev"
rows = {row["item_id"]: row for row in json.loads((transport / "eval.json").read_text())}
correct = set(json.loads(Path(scores_path).read_text())["correct_items"])
replies = {reply["item_id"]: reply for reply in json.loads(Path(replies_path).read_text())}


def leads_of(prompt):
    """The table of an item: box -> the box its card leads to, from the lines "- x leads to y"."""
    return dict(re.findall(r"^- (\w+) leads to (\w+)$", prompt, flags=re.M))
tally = {}
for item_id, row in rows.items():
    if row["domain"] != "chains" or row["split"] != split or item_id not in replies:
        continue
    cell = tally.setdefault(row["arm"], {"items": 0, "rule passes": 0, "strict passes": 0, "overshoots": 0,
                                         "linked": 0, "unlinked": 0})
    cell["items"] += 1
    if item_id not in correct:
        continue
    cell["rule passes"] += 1
    boxes = chain_boxes(replies[item_id]["text"], row["pool"])
    if boxes and boxes[0] == chain_start(row["prompt"]):
        boxes = boxes[1:]
    expected = [str(x) for x in row["expected"]]
    if boxes == expected:
        cell["strict passes"] += 1
    elif boxes[: len(expected)] == expected:
        cell["overshoots"] += 1
        leads, place = leads_of(row["prompt"]), expected[-1]
        for box in boxes[len(expected):]:
            if leads.get(place) == box:
                place = box
            else:
                cell["unlinked"] += 1
                break
        else:
            cell["linked"] += 1
for arm, cell in sorted(tally.items()):
    print(f"{split} chains {arm:9}: items {cell['items']:3d} | rule passes {cell['rule passes']:3d} | "
          f"strict {cell['strict passes']:3d} | overshoot {cell['overshoots']:3d} "
          f"(linked {cell['linked']}, unlinked {cell['unlinked']})")
