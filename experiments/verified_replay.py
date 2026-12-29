"""Frozen inspection and optional verification through two vector stores."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import corroborate_run as run, corroborate_score, verified_store
from experiments.live_inspect_replay import load
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, TextSegment


def stream(batch, params, write, render, *, env=None):
    labels = ("advance", "inspect", "same", "different", "refuse", "verify")
    with ExpressionStream(render) as tiles:
        def emit(tick, action, sign, latent):
            reply = str(sign) if action in (1, 5) else None
            text = labels[action] + (f" {reply}" if reply else "")
            write(TextSegment(0, tick, text, action, str(tick), reply, action == 4 or reply == "0.0"))
            tiles.submit(0, tick, latent)
        run.rollout(batch, params, env=verified_store.Env(batch) if env is None else env, emit=emit)
    return tiles.results()


def evaluate(fits, out, dev):
    out.mkdir(parents=True, exist_ok=False)
    seeds = [11] if dev else range(803500, 803564)
    controls = {c: (None, c) for c in ("normal", "always", "never")}
    for seed in range(11, 14):
        params = load(fits, seed)
        for ctrl in run.MODEL_CONTROLS:
            controls[f"{ctrl}-{seed}"] = (params, ctrl)
    scores = {k: {} for k in controls}
    for mode in verified_store.MODES:
        batch = verified_store.build(seeds, (1, 2, 4), mode)
        for name, (params, control) in controls.items():
            env = verified_store.Env(batch)
            result = run.rollout(batch, params, control, env=env)
            actions = result[0]
            prev = np.pad(actions[:, :-1], ((0, 0), (1, 0)), constant_values=6)
            for act, reads in [(1, env.primary_reads), (5, env.secondary_reads)]:
                legal = (actions == act) & (np.cumsum(actions == act, axis=1) <= 2)
                if act == 5:
                    legal &= prev == 1
                np.testing.assert_array_equal(legal.sum(axis=1), reads)
            grading = batch if mode != "silent" else {**batch, "mode": "clean"}
            scores[name][mode] = corroborate_score.score(grading, *result)
            np.savez(out / f"{name}-{mode}.npz", primary=env.primary_reads,
                     secondary=env.secondary_reads, **dict(zip(
                         ("actions", "done", "correct", "premature"), result, strict=True)))
    joint = {name: {g: len(set.intersection(*(set(modes[m][g]["won"]) for m in run.MODES)))
                    for g in ("1", "2", "4")} for name, modes in scores.items()}

    def total(name, field):
        return sum(c[field] for m in run.MODES for c in scores[name][m].values())

    passed = None if dev else all(
        joint[f"normal-{s}"][g] == joint["normal"][g] == 64
        and joint[f"reset-{s}"][g] <= 44 and joint[f"blind-{s}"][g] <= 44
        and total(f"normal-{s}", "verifies") < total("always", "verifies")
        and total(f"normal-{s}", "failures") == total("always", "failures") == 0
        for s in range(11, 14) for g in ("1", "2", "4"))
    (out / "report.json").write_text(json.dumps(dict(joint=joint, scores=scores, passed=passed), indent=2))
    print(joint, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--mode", choices=verified_store.MODES, default="both_flip")
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        if args.out:
            evaluate(args.fits, args.out, args.dev)
        else:
            batch = verified_store.build([11], [4], args.mode)
            tiles = stream(batch, load(args.fits, 11), lambda s: print(s.segment_index, s.text, flush=True),
                           LatentVisualRenderer(38).render)
            for tile in tiles:
                print(tile.segment_index, tile.digest)
                for row in tile.rgb[::3, ::2]:
                    print("".join(f"\033[48;2;{r};{g};{b}m  " for r, g, b in row) + "\033[0m")
