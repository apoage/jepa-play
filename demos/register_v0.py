"""Use python -m demos.register_v0 --help from the checkout root."""

import argparse
from pathlib import Path

import numpy as np

from experiments.register_questions import MODES, load_replay
from experiments.register_v0 import LABELS, Memory, load_fit
from jepa_play.expression import ExpressionStream, LatentVisualRenderer
from jepa_play.response import emit_response_segment


def revise(memory, goal, new_goal, swap, *, terminal=False):
    """Interleave text and forecast generation. Only a correction changes the tape."""
    def segment(name, target, start, scores, states, work):
        best = np.flatnonzero(scores == scores.max())
        state = np.asarray(states)[best].mean(axis=0)
        answer = "No unique start." if start is None else f"Start at {start}."
        return f"{name} · goal {target} · {answer} ({work} transitions)", state

    for name, target, work in (("Original", goal, memory.work), ("New goal", new_goal, 0)):
        start, scores = memory.goal(target)
        yield segment(name, target, start, scores, memory.states[-1], work)
    name = f"Swapped steps {swap+1} and {swap+2}"
    if terminal:
        if start is None:
            yield segment("Correction unavailable", new_goal, None, scores, memory.states[-1], 0)
            return
        start, scores, states = memory.terminal(swap, start)
        yield segment(name + " · pair exit", new_goal, start, scores, states, 16)
    else:
        changed = memory.swap(swap)
        start, scores = changed.goal(new_goal)
        yield segment(name, new_goal, start, scores, changed.states[-1], changed.work)


def emit(query, segments, stream, write):
    """Emit every segment immediately, leaving the renderer to drain later."""
    count = 0
    for index, (text, latent) in enumerate(segments):
        emit_response_segment(stream, response_id=int(query), segment_index=index, text=text,
                              latent=latent, source='register', authorship='host',
                              deliver=lambda seg: write(f"[{query}.{seg.segment_index}] {seg.text}"))
        count += 1
    return count


def show(query, segments, width):
    with ExpressionStream(LatentVisualRenderer(width).render) as stream:
        count = emit(query, segments, stream, lambda line: print(line, flush=True))
    tiles = stream.results()
    if [(t.query_id, t.segment_index) for t in tiles] != [(query, i) for i in range(count)]:
        raise RuntimeError("visual coverage mismatch")
    for tile in tiles:
        strip = "".join(f"\033[48;2;{r};{g};{b}m  \033[0m" for r, g, b in tile.rgb[8])
        print(f"[{query}.{tile.segment_index}]", strip, tile.digest)


def main():
    parser = argparse.ArgumentParser(description="Frozen Register-v0 development examples")
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("revise", help="use the original forecast seed 11 fit")
    live.add_argument("fit", type=Path)
    live.add_argument("--goal", type=int, choices=range(8), default=0)
    live.add_argument("--new-goal", type=int, choices=range(8), default=1)
    live.add_argument("--terminal", action="store_true", help="compare at the pair exit only")
    live.add_argument("--swap", type=int, choices=range(1, 8), default=5,
                      help="first step of the pair, counting from one")
    live.add_argument("--ops", nargs=8, choices=LABELS,
                      default="+3 +2 right 7-x 3x+1 +1 +1 +2".split())
    view = commands.add_parser("replay", help="display a stored question and reply")
    for name in ("traces", "fixed", "decisions"):
        view.add_argument(name, type=Path)
    view.add_argument("--history", type=int, default=177)
    view.add_argument("--mode", choices=MODES, default="honest")
    view.add_argument("--world", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    if args.command == "revise":
        memory = Memory.begin(load_fit(args.fit), tuple(LABELS.index(op) for op in args.ops))
        print("Frozen forecast 11 · host supplies starts, edits, replay and argmax")
        print("Program", *args.ops)
        show(0, revise(memory, args.goal, args.new_goal, args.swap - 1, terminal=args.terminal), 32)
    else:
        record = load_replay(args.traces, args.fixed, args.decisions,
                             history=args.history, mode=args.mode, world=args.world)
        print(f"Recorded history {args.history} · {args.mode} · authored question and memory")
        show(record.query, record.segments(), 64)
        if args.mode == "covert" and 1 <= record.ask <= 3:
            print("Evaluator note · The service returned the other world's answer as trusted.")


if __name__ == "__main__":
    main()
