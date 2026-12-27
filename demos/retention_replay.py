"""Package the fixed J646 two-schedule sample into one offline HTML replay."""
import argparse
import html
import json
import re
from pathlib import Path


def build(root: Path) -> str:
    panels = []
    for schedule, title in (("late", "Goal appears at the fork"), ("never", "Goal stays hidden")):
        folder = root / schedule
        data = json.loads((folder / "sample.json").read_text())
        images = re.findall(
            r"<img src='(data:image/png;base64,[A-Za-z0-9+/=]+)'[^>]*title='digest=([a-f0-9]+)'",
            (folder / "sample.html").read_text(),
        )
        expected = dict(policy="rotated_2902", seed=645000, delay=1, order=0,
                        goal=0, arm="normal", family="visibility", state_dim=145)
        if any(data[k] != v for k, v in expected.items()) or not data["coverage"]["complete"]:
            raise ValueError("Unexpected sample or incomplete rendering")
        episodes = data["episodes"]
        if len(episodes) != 7 or len({ep["mode"] for ep in episodes}) != 7:
            raise ValueError("Expected seven distinct memory modes")
        stream = iter(zip(data["ordered_actions"], data["ordered_tiles"], images, strict=True))
        cards = []
        for q, ep in enumerate(episodes):
            tiles = []
            for i, action in enumerate(ep["actions"]):
                a, t, (uri, digest) = next(stream)
                if (any((x["query_id"], x["segment_index"]) != (q, i) for x in (a, t))
                        or a["action"] != action or a["mode"] != ep["mode"] or t["digest"] != digest):
                    raise ValueError("Action and tile do not match")
                label = html.escape(a["label"].replace("_", " ").lower())
                tiles.append(f'<figure><img alt="" src="{uri}"><figcaption>{i+1} · {label}</figcaption></figure>')
            mode = html.escape(ep["mode"].replace("_", " "))
            end = html.escape(ep["terminated_by"].lower())
            cards.append(f'<article><h3>{mode}<small>{ep["reads"]} reads · {end}</small></h3>'
                         f'<div>{"".join(tiles)}</div></article>')
        if next(stream, None) is not None:
            raise ValueError("Unexpected trailing segments")
        panels.append(f'<section id="{schedule}"><h2>{title}</h2><p>{len(images)} actions · '
                      f'{len(images)} state tiles</p>{"".join(cards)}</section>')
    return """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Knot · Waiting for a goal</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1360px;padding:4vw;background:#10171d;color:#eef6f7;font:16px/1.5 system-ui}
header{max-width:780px}h1{font-size:clamp(2rem,5vw,4rem);line-height:1.04;letter-spacing:-.045em;margin:.4em 0}
b,small,h2{color:#8ce4cb}b{letter-spacing:.13em;font-size:.8rem}p,footer{color:#bacbd5}main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:2vw}
section+section h2,section+section small{color:#ffd39e}h2{margin-bottom:0}section p{margin-top:.2em}
article{background:#1b2731;border-radius:12px;padding:16px;margin:12px 0;min-height:194px}
h3{margin:0 0 12px;text-transform:capitalize}small{float:right;font-weight:400;text-transform:none}
div{display:grid;grid-template-columns:repeat(6,1fr);gap:8px}figure{margin:0}img{width:100%;height:40px;border-radius:5px;display:block}
figcaption{font-size:11px;color:#d4dee8}footer{margin-top:24px;max-width:900px}
@media(max-width:1050px){main{grid-template-columns:1fr}article{min-height:0}}
@media(max-width:580px){div{grid-template-columns:repeat(3,1fr)}small{float:none;display:block}}
</style><header><b>KNOT / EXPERIMENT 119</b><h1>Waiting for a goal</h1>
<p>Follow the same frozen controller through seven memory conditions. Each strip reads left to right.
Compare the clean reply with the conflicting reply, then see where the controller stops when the goal stays hidden.</p>
</header><main>""" + "".join(panels) + """</main>
<footer>RTX 3090 · Fit 2902 · World 645000 · Delay 1 · Order 0 · Goal 0.
The policy selects each operation. Text labels name the operations. Each color tile is a fixed projection
of the 145-value recurrent state. The simulator supplies the timing and memory responses.
These fourteen examples illustrate a controlled task. They do not measure general reasoning.</footer></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    page = build(args.sample)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(page)
