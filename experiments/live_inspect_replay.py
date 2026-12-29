"""One causal rollout for the frozen VectorMemory benchmark and live demo."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import inspect_core
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, TextSegment

MODES = ("complete", "first", "second", "offline", "conflict", "swap")
LABELS = ("advance", "inspect", "same", "different", "refuse")


def load(fits, seed):
    with np.load(fits / f"policy-{seed}.npz") as f:
        return {k[2:]: f[k] for k in f.files if k.startswith("p_")}


def replay(env, params, reset=False, emit=None):
    obs = env.reset()
    n = len(obs)
    prev = np.full(n, 5, np.int32)
    h = np.zeros((n, 38), np.float32)
    actions = np.full((n, 12), -1, np.int32)
    replies = np.zeros((n, 12), np.float32)
    first = np.zeros(n, np.float32)
    done = np.zeros(n, bool)
    for tick in range(12):
        if params is None:
            sign = obs[:, -1]
            revealed = prev == 1
            second = revealed & (first != 0)
            act = ((obs[:, :-1].sum(-1) > .5) & ~revealed).astype(np.int32)
            act[second] = np.where(first[second] == sign[second], 2, 3)
            act[revealed & (sign == 0)] = 4
            first[revealed] = sign[revealed]
        else:
            h, logits = inspect_core.step(params, np.zeros_like(h) if reset else h, obs, prev)
            if not np.isfinite(logits).all() or not np.isfinite(h).all():
                raise ValueError("Nonfinite state")
            act = np.asarray(logits).argmax(-1).astype(np.int32)
        active = ~done
        actions[active, tick] = act[active]
        obs, done, correct, premature = env.step(act)
        replies[active, tick] = obs[active, -1]
        if emit and active[0]:
            emit(tick, int(act[0]), float(obs[0, -1]), np.asarray(h[0]))
        prev = act
        if done.all():
            break
    return dict(actions=actions, replies=replies, correct=correct, premature=premature,
                reads=env.reads, scans=env.scans, conflicts=env.conflicts)


def stream(env, params, write, render):
    """Emit the first row as it happens. Join the renderer after the final text."""
    with ExpressionStream(render) as tiles:
        def emit(tick, action, sign, latent):
            reply = None if action != 1 else {0: "unknown", 1: "+", -1: "-"}[sign]
            text = LABELS[action] + (f" {reply}" if reply else "")
            write(TextSegment(0, tick, text, action, str(tick), reply, action == 4 or reply == "unknown"))
            tiles.submit(0, tick, latent)
        replay(env, params, emit=emit)
    return tiles.results()


def grade(batch, mode, trace):
    """Reconstruct evidence from the transcript independently of terminal grading."""
    a = trace["actions"]
    looked = a == 1
    pos = (a == 0).cumsum(axis=1)
    valid = looked & (looked.cumsum(axis=1) <= 2)
    seen = [np.any(valid & (pos == p[:, None]), axis=1)
            for p in (batch["lead"], batch["lead"] + batch["gap"] + 1)]
    answered = np.isin(a, [2, 3]).any(axis=1)
    refused = (a == 4).any(axis=1)
    absent = (valid & (trace["replies"] == 0)).any(axis=1)
    same = batch["a"] == batch["b"]
    pre = answered & (~seen[0] | ~seen[1] | (mode not in ("complete", "swap")))
    false = refused & (~absent | (mode in ("complete", "swap")))
    good = (answered & ~pre & ((a == 2).any(axis=1) == same)) | (refused & ~false)
    np.testing.assert_array_equal(trace["correct"], good)
    np.testing.assert_array_equal(trace["premature"], pre)
    if mode == "offline" and (np.any(trace["reads"]) or np.any(trace["scans"])):
        raise ValueError("disconnected lookup")
    cells = {}
    for gap in (1, 2, 4):
        rows = batch["gap"] == gap
        seeds, counts = np.unique(batch["seed"][rows], return_counts=True)
        if not len(seeds) or not np.all(counts == 12):
            raise ValueError("incomplete group")
        lost = np.unique(batch["seed"][rows & ~good])
        cells[str(gap)] = dict(won=np.setdiff1d(seeds, lost).tolist(),
                               premature=int(pre[rows].sum()), false=int(false[rows].sum()),
                               correct=int(good[rows].sum()), answers=int(answered[rows].sum()),
                               **{k: int(trace[k][rows].sum()) for k in ("reads", "scans", "conflicts")})
    return cells


def evaluate(fits, out, dev):
    from experiments import live_store
    out.mkdir(parents=True, exist_ok=False)
    scores = {}
    for mode in MODES:
        batch = live_store.build([11] if dev else range(792500, 792564), (1, 2, 4), mode)
        for label in ["threshold", "policy", "reset"]:
            for seed in ([None] if label == "threshold" else [11, 12, 13]):
                name = label if seed is None else f"{label}-{seed}"
                params = None if seed is None else load(fits, seed)
                trace = replay(live_store.Env(batch), params, label == "reset")
                np.savez(out / f"{name}-{mode}.npz", **trace)
                scores.setdefault(name, {})[mode] = grade(batch, mode, trace)
    joint = {name: {g: len(set.intersection(*(set(modes[m][g]["won"]) for m in MODES[:-1])))
                    for g in ("1", "2", "4")} for name, modes in scores.items()}
    passed = None if dev else all(
        joint[f"policy-{s}"][g] >= max(58, joint[f"reset-{s}"][g] + 20)
        and all(scores[f"policy-{s}"][m][g][k] == 0 for m in MODES[:-1] for k in ("premature", "false"))
        and joint["threshold"][g] == 64 for g in ("1", "2", "4") for s in (11, 12, 13))
    (out / "report.json").write_text(json.dumps(dict(scores=scores, joint=joint, passed=passed), indent=2))
    print(joint, passed)


if __name__ == "__main__":
    from experiments import live_store
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--mode", choices=MODES, default="complete")
    with jax.default_matmul_precision("highest"):
        args = parser.parse_args()
        if args.out:
            evaluate(args.fits, args.out, args.dev)
        else:
            env = live_store.Env(live_store.build([11], [4], args.mode))
            tiles = stream(env, load(args.fits, 11), lambda s: print(s.segment_index, s.text, flush=True),
                           LatentVisualRenderer(38).render)
            for tile in tiles:
                print(tile.segment_index, tile.digest)
                for row in tile.rgb[::3, ::2]:
                    print("".join(f"\033[48;2;{r};{g};{b}m  " for r, g, b in row) + "\033[0m")
