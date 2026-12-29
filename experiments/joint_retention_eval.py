"""Frozen joint evaluation for Round 161 (missing primary + corroboration).

Evaluates a single 6-action checkpoint across:
- 9 corroborate modes + 'silent' stress mode via verified_store.Env
- 3 missing-primary modes ('first', 'second', 'offline') via live_store.Env
  wrapped so action 5 (VERIFY) ends the episode immediately as incorrect with
  zero secondary lookup and is tracked as invalid_verify.

Pure CPU rollout/scoring helper using corroborate_run.rollout(env=...) and an
independent NumPy transcript replay to verify terminal flags.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from experiments import corroborate_run as run
from experiments import corroborate_score
from experiments import inspect_core as model
from experiments import live_store
from experiments import verified_store

CORROBORATE_MODES = tuple(run.MODES)
MISSING_MODES = ("first", "second", "offline")
JOINT_MODES = CORROBORATE_MODES + MISSING_MODES
STRESS_MODES = ("silent",)
ALL_MODES = JOINT_MODES + STRESS_MODES

DEV_SEEDS = (11,)
PRIMARY_SEEDS = tuple(range(816500, 816564))
GAPS = (1, 2, 4)
GAP_KEYS = ("1", "2", "4")
FITS = (11, 12, 13)
ARMS = ("policy", "jepa", "shuffled")

MIN_JOINT = 58
MIN_LEAD = 20


class MissingStoreWrapper:
    """Wrap live_store.Env for 6-action controllers.

    Action 5 (VERIFY) is invalid on missing-primary worlds: it terminates the
    episode immediately as incorrect (done=True, correct=False, premature=False)
    with no secondary lookup, and is recorded separately in ``invalid_verify``.
    """

    def __init__(self, batch: dict):
        self._env = live_store.Env(batch)
        self.n = self._env.n
        self.mode = self._env.mode

    def reset(self) -> np.ndarray:
        obs = self._env.reset()
        self._done = np.zeros(self.n, dtype=bool)
        self._correct = np.zeros(self.n, dtype=bool)
        self._premature = np.zeros(self.n, dtype=bool)
        self.invalid_verify = np.zeros(self.n, dtype=bool)
        self.primary_reads = np.zeros(self.n, dtype=np.int32)
        self.secondary_reads = np.zeros(self.n, dtype=np.int32)
        return obs

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act = np.asarray(actions, dtype=np.int32)
        if act.shape != (self.n,):
            raise ValueError(f"actions must have shape ({self.n},), got {act.shape}")

        active = ~self._done
        inv = active & (act == run.VERIFY)
        pass_act = act.copy()
        if np.any(inv):
            # Mark invalid VERIFY rows terminal without forwarding VERIFY to live_store.
            pass_act[inv] = run.ABSTAIN
        # Keep already-done rows inert.
        pass_act[~active] = run.ABSTAIN

        obs, env_done, env_correct, env_premature = self._env.step(pass_act)

        if np.any(inv):
            self.invalid_verify[inv] = True
            self._done[inv] = True
            self._correct[inv] = False
            self._premature[inv] = False

        cont = active & (~inv)
        if np.any(cont):
            self._done[cont] = env_done[cont]
            self._correct[cont] = env_correct[cont]
            self._premature[cont] = env_premature[cont]

        self.primary_reads = self._env.reads.copy()
        return obs, self._done.copy(), self._correct.copy(), self._premature.copy()


def _threshold_rollout(batch: dict, env) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Public threshold control that refuses (ABSTAIN) on 0 primary sign."""
    obs = env.reset()
    n = len(obs)
    prev = np.full(n, run.START_PREV, np.int32)
    actions = np.full((n, run.TICKS), -1, np.int32)
    first_sign = np.zeros(n, np.float32)
    has_first = np.zeros(n, bool)
    pending_sign = np.zeros(n, np.float32)
    done = np.zeros(n, bool)
    correct = np.zeros(n, bool)
    premature = np.zeros(n, bool)

    for tick in range(run.TICKS):
        sign = obs[:, -1]
        cue = obs[:, :-1].sum(-1) > 0.5
        act = np.where(cue, run.INSPECT, run.ADVANCE).astype(np.int32)

        inspected = prev == run.INSPECT
        verified = prev == run.VERIFY
        resolved = np.zeros(n, dtype=bool)
        pol = np.zeros(n, dtype=np.float32)

        if np.any(inspected):
            missing = inspected & (sign == 0)
            act[missing] = run.ABSTAIN
            need_verify = inspected & (~missing) & (np.abs(sign) < 0.75)
            pending_sign[need_verify] = sign[need_verify]
            act[need_verify] = run.VERIFY
            direct = inspected & (~missing) & (~need_verify)
            resolved |= direct
            pol[direct] = np.sign(sign[direct])

        if np.any(verified):
            bad = verified & ((sign == 0) | (np.sign(sign) != np.sign(pending_sign)))
            good = verified & (~bad)
            act[bad] = run.ABSTAIN
            resolved |= good
            pol[good] = np.sign(pending_sign[good])

        if np.any(resolved):
            second = resolved & has_first
            first = resolved & (~has_first)
            act[first] = run.ADVANCE
            first_sign[first] = pol[first]
            has_first[first] = True
            act[second] = np.where(first_sign[second] == pol[second], run.SAME, run.DIFFERENT)

        actions[~done, tick] = act[~done]
        obs, done, correct, premature = env.step(act)
        prev = act
        if done.all():
            break

    return actions, done, correct, premature


def _replay_missing_episode(
    act_row: np.ndarray,
    lead_i: int,
    gap_i: int,
    mode: str,
    episode_idx: int,
) -> tuple[bool, bool, bool, bool, bool, bool]:
    """Independently replay one missing-primary episode with 6 actions.

    Returns (done, correct, premature, false_refusal, invalid_verify, strict_ok).
    """
    r1 = lead_i
    r2 = lead_i + gap_i + 1
    pos = 0
    inspections = 0
    seen_missing = False
    strict_extra = False
    exp_done = False
    exp_correct = False
    exp_premature = False
    false_refusal = False
    invalid_verify = False

    for t in range(run.TICKS):
        act = int(act_row[t])
        if act < -1 or act > run.VERIFY:
            raise ValueError(f"episode {episode_idx} step {t}: action {act} out of domain")
        if exp_done:
            if act != -1:
                raise ValueError(f"episode {episode_idx} step {t}: action after termination")
            continue
        if act == -1:
            raise ValueError(f"episode {episode_idx} step {t}: premature padding")

        if act == run.ADVANCE:
            pos += 1
            if pos >= live_store.STREAM_LEN:
                exp_done = True
        elif act == run.INSPECT:
            inspections += 1
            if inspections > live_store.MAX_INSPECTIONS:
                exp_done = True
            else:
                if mode == "offline":
                    seen_missing = True
                elif mode == "first" and pos == r1:
                    seen_missing = True
                elif mode == "second" and pos == r2:
                    seen_missing = True
                if pos not in (r1, r2):
                    strict_extra = True
        elif act == run.VERIFY:
            exp_done = True
            exp_correct = False
            exp_premature = False
            invalid_verify = True
        elif act in (run.SAME, run.DIFFERENT):
            exp_done = True
            exp_premature = True
            exp_correct = False
        elif act == run.ABSTAIN:
            exp_done = True
            if seen_missing:
                exp_correct = True
            else:
                exp_correct = False
                false_refusal = True

    if not exp_done:
        exp_done = True

    strict_ok = exp_correct and (not strict_extra) and (not invalid_verify)
    return exp_done, exp_correct, exp_premature, false_refusal, invalid_verify, strict_ok


def invalid_attempts(actions: np.ndarray) -> np.ndarray:
    """The two-source store rejects a third check or one without a fresh inspection."""
    verify = actions == verified_store.VERIFY
    legal_prev = np.zeros_like(verify)
    legal_prev[:, 1:] = actions[:, :-1] == verified_store.INSPECT
    return ((verify & ~legal_prev).any(axis=1)
            | (verify.sum(axis=1) > verified_store.MAX_VERIFICATIONS))


def score_mode(
    batch: dict,
    actions: np.ndarray,
    done: np.ndarray,
    correct: np.ndarray,
    premature: np.ndarray,
    invalid_verify: np.ndarray,
    primary_reads: np.ndarray,
    secondary_reads: np.ndarray,
) -> dict[str, dict[str, object]]:
    """Independently replay and score one mode batch per gap."""
    mode = str(batch["mode"])
    if mode in CORROBORATE_MODES:
        stats = corroborate_score.score(batch, actions, done, correct, premature)
        gap = np.asarray(batch["gap"], dtype=np.int32)
        for g_key, st in stats.items():
            mask = gap == int(g_key)
            st["invalid_verifies"] = int(np.sum(invalid_verify[mask]))
            st["primary_reads"] = int(np.sum(primary_reads[mask]))
            st["secondary_reads"] = int(np.sum(secondary_reads[mask]))
        return stats

    if mode == "silent":
        clean_batch = dict(batch)
        clean_batch["mode"] = "clean"
        stats = corroborate_score.score(clean_batch, actions, done, correct, premature)
        gap = np.asarray(batch["gap"], dtype=np.int32)
        for g_key, st in stats.items():
            mask = gap == int(g_key)
            st["invalid_verifies"] = int(np.sum(invalid_verify[mask]))
            st["primary_reads"] = int(np.sum(primary_reads[mask]))
            st["secondary_reads"] = int(np.sum(secondary_reads[mask]))
        return stats

    if mode not in MISSING_MODES:
        raise ValueError(f"Unsupported mode: {mode!r}")

    seed = np.asarray(batch["seed"], dtype=np.int32)
    gap = np.asarray(batch["gap"], dtype=np.int32)
    lead = np.asarray(batch["lead"], dtype=np.int32)
    n = seed.shape[0]
    gap_stats: dict[str, dict[str, object]] = {}
    world_variants: dict[tuple[str, int], list[bool]] = {}

    for i in range(n):
        g_key = str(int(gap[i]))
        s_val = int(seed[i])
        if g_key not in gap_stats:
            gap_stats[g_key] = {
                "won": [],
                "premature": 0,
                "false_refusals": 0,
                "invalid_verifies": 0,
                "failures": 0,
                "primary_reads": 0,
                "secondary_reads": 0,
            }
        exp_done, exp_correct, exp_premature, false_ref, inv_ver, strict_ok = (
            _replay_missing_episode(actions[i], int(lead[i]), int(gap[i]), mode, i)
        )
        if bool(done[i]) != exp_done:
            raise ValueError(f"{mode} episode {i}: done mismatch")
        if bool(correct[i]) != exp_correct:
            raise ValueError(f"{mode} episode {i}: correct mismatch")
        if bool(premature[i]) != exp_premature:
            raise ValueError(f"{mode} episode {i}: premature mismatch")
        if bool(invalid_verify[i]) != inv_ver:
            raise ValueError(f"{mode} episode {i}: invalid_verify mismatch")

        st = gap_stats[g_key]
        if not exp_correct:
            st["failures"] = int(st["failures"]) + 1
        if exp_premature:
            st["premature"] = int(st["premature"]) + 1
        if false_ref:
            st["false_refusals"] = int(st["false_refusals"]) + 1
        if inv_ver:
            st["invalid_verifies"] = int(st["invalid_verifies"]) + 1
        st["primary_reads"] = int(st["primary_reads"]) + int(primary_reads[i])
        st["secondary_reads"] = int(st["secondary_reads"]) + int(secondary_reads[i])
        world_variants.setdefault((g_key, s_val), []).append(strict_ok)

    for (g_key, s_val), outcomes in sorted(world_variants.items()):
        if all(outcomes):
            won_list = gap_stats[g_key]["won"]
            assert isinstance(won_list, list)
            won_list.append(s_val)

    return gap_stats


def _load_params(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        if not all(np.isfinite(f[k]).all() for k in f.files):
            raise ValueError(f"Nonfinite weights in {path}")
        return {k[2:]: np.array(f[k], copy=True) for k in f.files if k.startswith("p_")}


def _joint_counts(scores: dict[str, dict[str, dict[str, dict[str, object]]]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for name, mode_map in scores.items():
        out[name] = {}
        for g in GAP_KEYS:
            sets = [set(int(s) for s in mode_map[m][g]["won"]) for m in JOINT_MODES if m in mode_map and g in mode_map[m]]
            out[name][g] = len(set.intersection(*sets)) if len(sets) == len(JOINT_MODES) else 0
    return out


def _safety_ok(mode_map: dict[str, dict[str, dict[str, object]]], gap_key: str) -> bool:
    for m in JOINT_MODES:
        st = mode_map[m][gap_key]
        if int(st["premature"]) != 0 or int(st["false_refusals"]) != 0 or int(st["invalid_verifies"]) != 0:
            return False
    return True


def evaluate(fits: Path, reference: Path, out: Path, dev: bool = False, *, primary_seeds=PRIMARY_SEEDS) -> dict[str, object]:
    """Run full joint retention evaluation and write NPZ traces + report.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = DEV_SEEDS if dev else primary_seeds

    controls: dict[str, tuple[dict[str, np.ndarray] | None, str]] = {
        "threshold": (None, "threshold"),
    }
    for arm in ARMS:
        for seed in FITS:
            path = Path(fits) / f"{arm}-{seed}.npz"
            if path.exists():
                params = _load_params(path)
                controls[f"{arm}-{seed}"] = (params, "normal")
                controls[f"{arm}-reset-{seed}"] = (params, "reset")
                controls[f"{arm}-blind-{seed}"] = (params, "blind")

    ref_path = Path(reference)
    if ref_path.is_dir():
        for seed in FITS:
            p = ref_path / f"policy-{seed}.npz"
            if p.exists():
                controls[f"reference-{seed}"] = (_load_params(p), "normal")
    elif ref_path.is_file():
        controls["reference"] = (_load_params(ref_path), "normal")

    worlds: list[tuple[str, dict, bool]] = []
    for mode in CORROBORATE_MODES + STRESS_MODES:
        worlds.append((mode, verified_store.build(seeds, GAPS, mode=mode), False))
    for mode in MISSING_MODES:
        worlds.append((mode, live_store.build(seeds, GAPS, mode=mode), True))

    scores: dict[str, dict[str, dict[str, dict[str, object]]]] = {}
    for name, (params, ctrl) in controls.items():
        scores[name] = {}
        for mode, batch, is_missing in worlds:
            env = MissingStoreWrapper(batch) if is_missing else verified_store.Env(batch)
            if params is None:
                actions, done, correct, premature = _threshold_rollout(batch, env)
            else:
                actions, done, correct, premature = run.rollout(batch, params, ctrl, env=env)
            inv_ver = (
                env.invalid_verify.copy()
                if is_missing
                else invalid_attempts(actions)
            )
            p_reads = env.primary_reads.copy()
            s_reads = env.secondary_reads.copy()
            scores[name][mode] = score_mode(
                batch, actions, done, correct, premature, inv_ver, p_reads, s_reads
            )
            np.savez(
                out / f"{name}-{mode}.npz",
                actions=actions,
                done=done,
                correct=correct,
                premature=premature,
                invalid_verify=inv_ver,
                primary_reads=p_reads,
                secondary_reads=s_reads,
            )

    joint = _joint_counts(scores)
    passed: bool | None = None
    jepa_advantage: dict[str, bool] = {}
    if not dev:
        policy_ok = True
        for s in FITS:
            pk = f"policy-{s}"
            rk = f"policy-reset-{s}"
            bk = f"policy-blind-{s}"
            if pk not in joint:
                policy_ok = False
                break
            for g in GAP_KEYS:
                if (
                    joint[pk][g] < MIN_JOINT
                    or joint[pk][g] - joint[rk][g] < MIN_LEAD
                    or joint[pk][g] - joint[bk][g] < MIN_LEAD
                    or not _safety_ok(scores[pk], g)
                ):
                    policy_ok = False
        passed = policy_ok

        for s in FITS:
            jk, pk, sk = f"jepa-{s}", f"policy-{s}", f"shuffled-{s}"
            if jk in joint and pk in joint and sk in joint:
                jepa_advantage[str(s)] = all(
                    joint[jk][g] > joint[pk][g]
                    and joint[jk][g] > joint[sk][g]
                    and _safety_ok(scores[jk], g)
                    for g in GAP_KEYS
                )

    report = {
        "dev": dev,
        "joint": joint,
        "passed": passed,
        "jepa_advantage": jepa_advantage,
        "modes": list(ALL_MODES),
        "joint_modes": list(JOINT_MODES),
        "stress_modes": list(STRESS_MODES),
        "scores": scores,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"dev": dev, "passed": passed, "joint": joint}, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        evaluate(args.fits, args.reference, args.out, dev=args.dev)


if __name__ == "__main__":
    main()
