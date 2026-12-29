"""Stream action history with prefix observations, own actions, and latent visuals (J849)."""
from __future__ import annotations

import argparse
from pathlib import Path

import jax
import numpy as np

from experiments import audit_replay, verified_store
from experiments.live_inspect_replay import load
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, TextSegment

LABELS = ("advance", "inspect", "same", "different", "refuse", "verify")
PREFIX_TICKS = audit_replay.PREFIX_TICKS


def _norm_sign(value: float) -> str:
    """Return normalized sign string ('-1.0', '0.0', or '1.0') without raw magnitude."""
    return str(float(np.sign(value)))


def stream(batch, params, sign, write, render):
    """Stream row-0 prefix and body decisions from ``audit_replay.rollout`` (normal).

    Emits ``TextSegment`` objects in tick order without waiting for ``render``,
    and returns ordered ``RenderedTile`` objects from ``ExpressionStream``.
    """
    with ExpressionStream(render) as tiles:
        def emit(tick, action, reveal, latent):
            act = int(action)
            label = LABELS[act]
            sign_str = _norm_sign(reveal)
            if tick < PREFIX_TICKS:
                reply = sign_str
                text = f"prefix obs {reply} {label}"
                if act != 0:
                    text += " [non-advance failure]"
                is_unknown = act != 0 or reply == "0.0"
            else:
                reply = sign_str if act in (1, 5) else None
                text = label + (f" {reply}" if reply is not None else "")
                is_unknown = act == 4 or reply == "0.0"
            write(TextSegment(0, tick, text, act, str(tick), reply, is_unknown))
            tiles.submit(0, tick, latent)

        audit_replay.rollout(batch, params, sign, control="normal", emit=emit)
    return tiles.results()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--mode", choices=audit_replay.ALLOWED_MODES, default="clean")
    parser.add_argument("--sign", type=int, choices=(-1, 1), default=1)
    args = parser.parse_args(argv)
    with jax.default_matmul_precision("highest"):
        batch = verified_store.build([args.seed], [4], args.mode)
        tiles = stream(
            batch,
            load(args.fits, args.seed),
            args.sign,
            lambda s: print(s.segment_index, s.text, flush=True),
            LatentVisualRenderer(38).render,
        )
        for tile in tiles:
            print(tile.segment_index, tile.digest)
            for row in tile.rgb[::3, ::2]:
                print("".join(f"\033[48;2;{r};{g};{b}m  " for r, g, b in row) + "\033[0m")


if __name__ == "__main__":
    main()
