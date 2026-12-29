"""Replay a private six-action policy while holding visuals until text finishes."""
import argparse
from pathlib import Path
from threading import Event
from time import monotonic

from experiments import joint_retention_eval as joint
from experiments import verified_replay as runner
from experiments import verified_store


def demo(fits, seed, mode):
    params = joint._load_params(fits / f"policy-{seed}.npz")
    missing = mode in joint.MISSING_MODES
    store = joint.live_store if missing else verified_store
    batch = store.build([11], [4], mode)
    env = joint.MissingStoreWrapper(batch) if missing else None
    renderer = runner.LatentVisualRenderer(params["gru_w_hh"].shape[0])
    gate = Event()
    text = []

    def render(h):
        if not gate.wait(10):
            raise TimeoutError("text did not finish before rendering")
        return renderer.render(h)

    def write(segment):
        text.append(segment)
        print(segment.text, flush=True)
        if segment.action in (2, 3, 4):
            gate.set()

    start = monotonic()
    tiles = runner.stream(batch, params, write, render, env=env)
    if not gate.is_set() or not all(
        t.segment_index == s.segment_index == i
        for i, (t, s) in enumerate(zip(tiles, text, strict=True))
    ):
        raise RuntimeError("incomplete or misaligned stream")
    print(f"{seed} {mode} {len(tiles)} visuals in {monotonic()-start:.3f}s including drain")
    return tiles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("--seed", type=int, choices=joint.FITS, default=11)
    parser.add_argument("--mode", choices=joint.ALL_MODES)
    args = parser.parse_args()
    for case in [args.mode] if args.mode else joint.ALL_MODES:
        demo(args.fits, args.seed, case)
