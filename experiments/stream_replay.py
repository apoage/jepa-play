"""Check frozen operation and expression replay across all memory conditions."""
import argparse
import json
from pathlib import Path
from statistics import median

import jax
import numpy as np

from experiments import branch_env, memory_world
from jepa_play import policy_step
from jepa_play.trajectory import format_operation_text
from jepa_play.expression import tile_digest


def verify(record, query_id, actions, blocked, world=None):
    if record["query_id"] != query_id or tuple(record["actions"]) != tuple(actions):
        raise ValueError("Archived and live actions disagree")
    if record["blocked_verified"] is not (True if blocked else None):
        raise ValueError("Bad renderer control")
    if not actions or len(record["segments"]) != len(actions):
        raise ValueError("Incomplete coverage")
    env = memory_world.MemoryEnv(world) if world is not None else None
    if env is not None:
        env.reset()
    for pos, segment in enumerate(record["segments"]):
        act = actions[pos]
        timeout = pos == len(actions) - 1 and act not in (branch_env.ANSWER, branch_env.ABSTAIN)
        text = format_operation_text((*branch_env.ACTION_NAMES, "READ"), act, timeout)
        if segment["text"] != text or segment["outcome_name"] not in branch_env.OUTCOME_NAMES:
            raise ValueError("Incorrect operation metadata")
        if env is not None:
            _, outcome, done = env.step(act)
            if (done != segment["is_terminal"]
                    or branch_env.OUTCOME_NAMES[outcome] != segment["outcome_name"]):
                raise ValueError("Incorrect outcome")
        pixels = np.frombuffer(bytes.fromhex(segment["rgb_hex"]), np.uint8).reshape(16, 16, 3)
        if (segment["query_id"] != query_id or segment["segment_index"] != pos
                or segment["action"] != actions[pos] or not segment["text"]
                or segment["is_terminal"] != (pos == len(actions) - 1)
                or segment["digest"] != tile_digest(pixels)):
            raise ValueError("Segment mismatch")
    for name in ("text_s", "drain_s"):
        if not np.isfinite(record[name]) or record[name] < 0:
            raise ValueError("Invalid elapsed time")


def replay(policies, cases, root, *, episode):
    root.mkdir(exist_ok=False, parents=True)
    step = jax.jit(policy_step.step)
    seen, timings = set(), []
    count = 0
    with (root / "trace.jsonl").open("x") as out, jax.default_matmul_precision("highest"):
        for q, (name, family, key, world, reference) in enumerate(cases):
            params = policies[name]
            first = name not in seen
            if first:
                policy_step.validate_alignment(params)
                warm = episode(params, world, q, step_fn=step)
                verify(warm, q, reference, False, world)
            live = episode(params, world, q, step_fn=step)
            verify(live, q, reference, False, world)
            if first:
                probe = episode(params, world, q, step_fn=step, blocked=True)
                verify(probe, q, reference, True, world)
                if warm["segments"] != live["segments"] or probe["segments"] != live["segments"]:
                    raise ValueError("Render scheduling changed expression")
                seen.add(name)
            timings.append((live["text_s"], live["drain_s"]))
            count += len(live["actions"])
            out.write(json.dumps(dict(live, policy=name, family=family, key=key,
                                      blocked_replay=first), allow_nan=False) + "\n")
    if seen != set(policies):
        raise ValueError("Missing policy")
    report = dict(episodes=len(timings), segments=count, blocked_controls=len(seen),
                  median_text_s=median(t[0] for t in timings),
                  median_drain_s=median(t[1] for t in timings))
    with (root / "report.json").open("x") as out:
        json.dump(report, out, allow_nan=False)
    return report


if __name__ == "__main__":
    from experiments import reverse_fit, live_stream, stream_cases

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "archive", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cases = stream_cases.select(args.archive)
    if len(cases) != 720:
        raise ValueError("Incomplete cases")
    print(replay(reverse_fit.load_all(args.fit), cases, args.out, episode=live_stream.episode))
