"""Offline causal trace demo for one selective-inspection episode (J783).

CLI:
    python -m demos.inspect_trace checkpoint.npz output.html \
        --seed 11 --gap 4 --lead 2 --a 1 --b -1
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import jax
import numpy as np

from demos.bookmark import _rgb_to_svg
from experiments import inspect_core as model
from experiments import inspect_world as world
from jepa_play.expression import ExpressionStream, LatentVisualRenderer

ACTION_NAMES = {
    world.ADVANCE: "ADVANCE",
    world.INSPECT: "INSPECT",
    world.SAME: "SAME",
    world.DIFFERENT: "DIFFERENT",
    4: "ABSTAIN",
}


def select_episode(seed: int, gap: int, lead: int, a: int, b: int) -> dict[str, np.ndarray]:
    """Build one (seed, gap) world batch and select the single matching row."""
    batch = world.build([int(seed)], [int(gap)])
    mask = (
        (batch["seed"] == int(seed))
        & (batch["gap"] == int(gap))
        & (batch["lead"] == int(lead))
        & (batch["a"] == int(a))
        & (batch["b"] == int(b))
    )
    hits = np.flatnonzero(mask)
    if hits.shape != (1,):
        raise ValueError(
            f"Expected exactly 1 row for (seed={seed}, gap={gap}, lead={lead}, "
            f"a={a}, b={b}), found {int(hits.shape[0])}"
        )
    idx = int(hits[0])
    return {k: v[idx : idx + 1] for k, v in batch.items()}


def load_policy_params(checkpoint: Path) -> dict[str, np.ndarray]:
    """Load only 'p_' parameters from a checkpoint archive."""
    with np.load(checkpoint, allow_pickle=False) as archive:
        params = {k[2:]: archive[k] for k in archive.files if k.startswith("p_")}
    if not params:
        raise ValueError(f"No 'p_' parameters found in {checkpoint}")
    return params


def _classify_outcome(
    env: world.Env,
    act: int,
    correct: bool,
    premature: bool,
) -> str:
    if correct:
        return "correct"
    if premature:
        return "premature"
    if act == world.INSPECT and int(env._inspections[0]) > world.MAX_INSPECTIONS:
        return "over_budget"
    if act in (world.SAME, world.DIFFERENT):
        return "wrong"
    if int(env._pos[0]) >= world.STREAM_LEN:
        return "out_of_stream"
    return "timeout"


def replay(
    params: dict[str, np.ndarray],
    episode: dict[str, np.ndarray],
    emit,
    renderer=None,
    *,
    mode=None,
) -> dict:
    """Run a single causal rollout and record text + async h_new tiles.

    Each emitted text line reveals only public evidence from the current
    observation (cue-key inner product and revealed sign, if any) and the
    model's argmax action. Future signs, correctness, and relevance are not
    emitted during the episode.
    """
    start = world.START_PREV
    if mode is None:
        env = world.Env(episode)
    else:
        from experiments import inspect_missing
        start = inspect_missing.START_PREV
        if mode not in inspect_missing.MODES:
            raise ValueError("Invalid inspection mode")
        batch = dict(episode, mode=mode, hidden=episode["hidden"].copy())
        if mode != "complete":
            pos = int(batch["lead"][0]) + (1 + int(batch["gap"][0]) if mode == "second" else 0)
            batch["hidden"][0, pos] = 0
        env = inspect_missing.Env(batch)
    if "policy_b" in params and len(params["policy_b"]) != start:
        raise ValueError("Checkpoint action count does not match the requested mode")
    obs = env.reset()
    n = int(obs.shape[0])
    if n != 1:
        raise ValueError(f"replay expects exactly 1 row, got {n}")

    h = np.zeros((1, model.WIDTH), dtype=np.float32)
    prev = np.full((1,), start, dtype=np.int32)
    visual = renderer or LatentVisualRenderer(latent_dim=model.WIDTH, size=16).render
    stream = ExpressionStream(visual, keep_tiles=True)

    records: list[dict] = []
    actions: list[int] = []
    done = False
    correct = False
    premature = False
    last_act = world.ADVANCE

    try:
        for tick in range(world.MAX_STEPS):
            cue_dot = float(obs[0, : world.KEY_DIM].sum())
            revealed_sign = float(obs[0, world.KEY_DIM])

            h_new, logits = model.step(params, h, obs, prev)
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite policy scores")

            act = int(np.asarray(logits).argmax(-1)[0])
            action_name = ACTION_NAMES.get(act, str(act))
            h_vec = np.asarray(h_new[0], dtype=np.float32).copy()

            index = len(records)
            stream.submit(0, index, h_vec)
            sign_text = f"{revealed_sign:+.0f}" if revealed_sign != 0.0 else "none"
            emit(
                f"{index + 1:02d}  {action_name:<9}  "
                f"cue_dot={cue_dot:+.4f}  reveal={sign_text}"
            )
            records.append(
                {
                    "step": tick,
                    "action": act,
                    "action_name": action_name,
                    "cue_dot": cue_dot,
                    "revealed_sign": revealed_sign,
                }
            )
            actions.append(act)

            obs, done_arr, correct_arr, premature_arr = env.step(
                np.array([act], dtype=np.int32)
            )
            h = np.asarray(h_new, dtype=np.float32)
            prev = np.array([act], dtype=np.int32)
            last_act = act
            done = bool(done_arr[0])
            correct = bool(correct_arr[0])
            premature = bool(premature_arr[0])
            if done:
                break
    finally:
        tiles = stream.close()

    expected = [(0, i) for i in range(len(records))]
    actual = [(t.query_id, t.segment_index) for t in tiles]
    if actual != expected:
        raise RuntimeError(
            f"Visual stream lost segment identity: expected {expected}, got {actual}"
        )

    tracker = env if mode is None else env._inner
    outcome = _classify_outcome(tracker, last_act, correct, premature)
    if last_act == 4:
        outcome = "correct refusal" if correct else "false refusal"
    meta = {
        "seed": int(episode["seed"][0]),
        "gap": int(episode["gap"][0]),
        "lead": int(episode["lead"][0]),
        "a": int(episode["a"][0]),
        "b": int(episode["b"][0]),
    }
    return {
        "episode": meta,
        "actions": actions,
        "records": records,
        "tiles": tiles,
        "done": done,
        "correct": correct,
        "premature": premature,
        "outcome": outcome,
        "steps": len(records),
        "inspections": int(tracker._inspections[0]),
        "mode": mode,
    }


def page(result: dict) -> str:
    """Render a self-contained offline HTML summary of one episode trace."""
    meta = result["episode"]
    cards = []
    for rec, tile in zip(result["records"], result["tiles"], strict=True):
        sign_text = (
            f"{rec['revealed_sign']:+.0f}" if rec["revealed_sign"] != 0.0 else "none"
        )
        cards.append(
            f'<article data-segment="{tile.segment_index}" data-digest="{tile.digest}">'
            f"<div>{_rgb_to_svg(tile.rgb)}</div>"
            f"<section>"
            f"<small>{tile.segment_index + 1:02d} &middot; {html.escape(rec['action_name'])}</small>"
            f"<h2>cue_dot {rec['cue_dot']:+.4f} &middot; reveal {sign_text}</h2>"
            f"<span>action {rec['action']}</span>"
            f"</section></article>"
        )

    title = (
        f"seed={meta['seed']} gap={meta['gap']} lead={meta['lead']} "
        f"a={meta['a']:+d} b={meta['b']:+d}"
    )
    if result.get("mode") is not None:
        title = {"complete": "Both observations available", "first": "First observation missing",
                 "second": "Second observation missing"}[result["mode"]]
    actions_text = html.escape(str(result["actions"]))
    outcome = html.escape(result["outcome"])
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Inspect Trace</title><style>"
        "body{font:16px/1.5 system-ui;color:#172c33;background:#f6f5f0;"
        "margin:5vh auto;padding:0 5vw;max-width:780px}"
        "small{font-weight:700;color:#28665e;letter-spacing:.1em}"
        "h1,h2{line-height:1.2;margin:.25em 0}"
        "article{background:#fff;border:1px solid #dfe2d9;border-radius:12px;"
        "display:flex;align-items:center;margin:.6rem 0;padding:.85rem;gap:1.1rem}"
        "article div{flex:0 0 18%}section{min-width:0}"
        "svg{display:block;width:100%;height:auto;border-radius:8px}"
        "span,footer{font-size:.9rem;color:#486469}"
        ".summary{background:#fff;border:1px solid #dfe2d9;border-radius:12px;padding:.85rem 1rem;margin:1rem 0}"
        "footer{margin-top:1.5rem}</style>"
        "<body><small>SELECTIVE INSPECTION / ONE-EPISODE TRACE</small>"
        f"<h1>{html.escape(title)}</h1>"
        '<section class="summary">'
        f"<strong>Terminal outcome:</strong> {outcome} &middot; "
        f"<strong>Steps:</strong> {result['steps']} &middot; "
        f"<strong>Inspections:</strong> {result['inspections']}<br>"
        f"<strong>Action sequence:</strong> <code>{actions_text}</code>"
        "</section>"
        "<p>Each step displays only the public cue-key inner product, any currently "
        "revealed sign, and the model's argmax action. Each tile renders the actual "
        "post-step hidden state <code>h_new</code> asynchronously.</p>"
        f"<main>{''.join(cards)}</main>"
        "<footer>One episode only; this trace is not a benchmark score or proof of "
        "generalization. No reasoning text is fabricated. Future signs, correctness, "
        "and relevance are withheld during decision steps and only the terminal "
        "outcome is summarized above. Only <code>p_</code> checkpoint parameters are "
        "loaded.</footer></body></html>"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gap", type=int, required=True)
    parser.add_argument("--lead", type=int, required=True)
    parser.add_argument("--a", type=int, choices=(-1, 1), required=True)
    parser.add_argument("--b", type=int, choices=(-1, 1), required=True)
    parser.add_argument("--mode", choices=("complete", "first", "second"))
    args = parser.parse_args(argv)

    params = load_policy_params(args.checkpoint)
    episode = select_episode(args.seed, args.gap, args.lead, args.a, args.b)
    with jax.default_matmul_precision("highest"):
        result = replay(
            params,
            episode,
            lambda line: print(line, flush=True),
            mode=args.mode,
        )
    args.output.write_text(page(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
