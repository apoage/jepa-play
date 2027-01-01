"""Replay J31 with A3F cohort.json and split JSON beside the frozen manifest.

One host block per goal/order, query ID = world ordinal, segment = emission
index within that response. RGB tiles go to stderr as JSONL after text.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from jepa_play.expression import LatentVisualRenderer
from jepa_play.expression_live import ExpressionStream

WORLDS = ('graph', 'register')
STAGES = ('protocol', 'selection', 'manifest', 'cohort', 'checkpoint', *WORLDS, 'forecast')


def blocks(world, family, state, digest, edit):
    from jepa_play.a3_scorer import RULE, identity, predict, queries, replay, table

    panel = [dict(family, id=0)]  # singleton local layout; retain sealed ID in narration
    z, book = predict(panel, state, 'J')
    saved = table(panel, z, book, 'J')
    replay(panel, saved, digest=identity(saved))  # demo sanity only; not held table audit
    for query, row in zip(queries(panel), saved['rows'], strict=True):
        key, k, stride, truth, case, _ = query
        _, _, j, v, g, order = key
        if v and not edit:
            continue
        _, scores, slot = row
        label = 'edited' if v else 'original'
        winner = 'tie' if slot == -1 else str(slot)
        candidates = case['starts'] if world == 'register' else [0, 1]
        text = (f"{world} J{RULE['seeds'][0]} sha256={digest} length={family['length']} "
                f"family={family['id']} case={j} {label} order={order} goal={g} "
                f"candidates={candidates[::stride]} scores={scores} winner={winner} | truth={truth}")
        yield text, z[k, v, ::stride].reshape(-1)


def emit(response, items, stream, write):
    for index, (text, latent) in enumerate(items):
        if stream is not None:
            stream.submit(response, index, latent)
        write(f'[{response}:{index}] {text}')


def respond(args, stream, write):
    # No model trajectory exists before admission. Snapshot the live gate state
    # instead, never a forecast from unverified weights or a held observation.
    requested = [w for w in WORLDS if args.world in (w, 'both')]
    stage = 'protocol'

    def progress(name):
        nonlocal stage
        stage = name

    try:
        from jepa_play.a3_scorer import LENGTHS, RULE
        from jepa_play.a3_seal import authorize

        progress('selection')
        n, i = divmod(int(args.family), RULE['families'])
        if not requested or any(not 0 <= n < len(LENGTHS[w]) for w in requested):
            raise ValueError('outside panel')
        progress('manifest')
        state, digest, panels = authorize(args.manifest, args.checkpoint, 'J', RULE['seeds'][0],
                                          requested, progress)
        progress('forecast')
        responses = {w: list(blocks(w, panels[w][LENGTHS[w][n]][i], state, digest, args.edit))
                     for w in requested}
    except Exception as exc:
        # Atomic refusal across both worlds; no raw exception text or partial truth.
        for w in requested or ['unknown']:
            response = WORLDS.index(w) if w in WORLDS else len(WORLDS)
            latent = np.zeros(64, np.float32)
            latent[[STAGES.index(stage), len(STAGES) + response]] = 1
            text = f'{w} refused at {stage} ({type(exc).__name__})'
            emit(response, [(text, latent)], stream, write)
        return 1
    for w, items in responses.items():
        emit(WORLDS.index(w), items, stream, write)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--world', default='both')
    parser.add_argument('--family', default=0, help='zero-based index across ascending lengths')
    parser.add_argument('--edit', action='store_true', help='also replay the revised word')
    args = parser.parse_args()
    renderers = {width: LatentVisualRenderer(width).render for width in (64, 256)}
    with ExpressionStream(lambda z: renderers[z.size](z)) as stream:
        status = respond(args, stream, lambda line: print(line, flush=True))
    for tile in stream.results():
        print(json.dumps(dict(response=tile.query_id, segment=tile.segment_index,
                              digest=tile.digest, rgb=tile.rgb.tolist())), file=sys.stderr)
    return status


if __name__ == '__main__':
    sys.exit(main())
