"""One local checkpoint, arbitrary literal labels, one remembered value."""
import argparse
import html
from pathlib import Path

import numpy as np

from demos.bookmark import _rgb_to_svg
from experiments.label_stream import Register
from jepa_play.expression import ExpressionStream, LatentVisualRenderer


def replay(params, cue, pairs, queries, emit, renderer=None):
    memory = Register(params, cue)
    visual = renderer or LatentVisualRenderer(latent_dim=32, size=16).render
    stream = ExpressionStream(visual, keep_tiles=True)
    records = []

    def record(label, result, yes, no):
        decision, product, logit = result
        action = yes if decision else no
        index = len(records)
        stream.submit(0, index, product)
        emit(f"{index+1:02d}  {action}  {label}")
        records.append((action, label, float(logit)))

    try:
        for key, value in pairs:
            record(f"{key} → {value}", memory.write(key, value), "SAVE", "SKIP")
        for query in queries:
            record(query, memory.read(query), "RETURN", "ABSTAIN")
    finally:
        tiles = stream.close()
    if [(t.query_id, t.segment_index) for t in tiles] != [(0, i) for i in range(len(records))]:
        raise RuntimeError("Visual stream lost segment identity")
    return records, tiles


def page(cue, records, tiles):
    cards = []
    for (action, label, logit), tile in zip(records, tiles, strict=True):
        cards.append(f'''<article data-segment="{tile.segment_index}" data-digest="{tile.digest}">
        <div>{_rgb_to_svg(tile.rgb)}</div><section>
        <small>{tile.segment_index+1:02d} · {action}</small>
        <h2>{html.escape(label)}</h2>
        <span>Decision score {logit:+.4f}</span></section></article>''')
    return '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Knot · Memory trace</title><style>
body{font:17px/1.5 system-ui;color:#172c33;background:#f6f5f0;margin:6vh auto;padding:0 6vw;max-width:780px}
small{font-weight:750;color:#28665e;letter-spacing:.13em}
h1,h2{line-height:1.15;letter-spacing:-.03em;overflow-wrap:anywhere}
h1{font-size:clamp(2rem,6vw,4rem);margin:.3em 0}h2{font-size:1.4rem;margin:.25em 0}
article{background:white;border:1px solid #dfe2d9;border-radius:16px;display:flex;align-items:center;margin:.7rem 0;padding:1rem;gap:1.3rem}
article div{flex:0 0 22%}section{min-width:0}svg{display:block;width:100%;height:auto;border-radius:9px}
span,footer{font-size:.9rem;color:#486469}footer{margin-top:2rem}</style>
<body><small>KNOT / ONE REGISTER / 33 WEIGHTS</small>
<h1>Remember ''' + html.escape(cue) + '''</h1>
<p>Positive scores save a value or accept a query. Each tile shows the 32 numbers
used for that decision. The same weights make every choice.</p>
<main>''' + "".join(cards) + '''</main>
<footer>Literal labels receive deterministic random vectors. This model can
make mistakes. RETURN accepts a supplied candidate. The model does not generate
the stored text or infer its meaning. The program supplies the write and read phases.</footer></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cue", required=True)
    parser.add_argument("--pair", nargs=2, action="append", required=True)
    parser.add_argument("--ask", action="append", required=True)
    args = parser.parse_args()
    with np.load(args.checkpoint, allow_pickle=False) as archive:
        params = {name: archive["p_" + name] for name in ("gate_w", "gate_b")}
    records, tiles = replay(params, args.cue, args.pair, args.ask, lambda line: print(line, flush=True))
    args.output.write_text(page(args.cue, records, tiles), encoding="utf-8")


if __name__ == "__main__":
    main()
