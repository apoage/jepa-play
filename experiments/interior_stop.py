"""J276-interior-stop: Stopping sensitivity on shared depth-4 graphs.

Tests whether the frozen J273 controllers stop at an interior (depth-2) goal
on the exact same complete graph where traversable continuation edges remain.

For each fit seed in (1801, 1802, 1803), generates 32 shared depth-4 graphs
via J266 ``goal_twins(fit_seed + 300, 32)``. For both left and right sides,
retains the original depth-4 leaf complete/missing pair and adds a depth-2
interior complete/missing pair via J266 ``_make_pair`` targeting the second
node (left: node 2, hidden edge (1, 0); right: node 6, hidden edge (5, 0)).
Each independent graph group contains 8 episodes.

Negative control (``aligned`` only): replaces only the observed ``goal_vec``
with that side's leaf vector for both COMPLETE goals (leaf and interior) via
an environment adapter, leaving true scoring unchanged. Requires byte-identical
action sequences per side and zero dual success.

CLI:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
        .venv/bin/python -m experiments.interior_stop \\
        --data-dir .data/j273/first \\
        --out-json notes/results/interior-stop.json \\
        --out-md notes/results/interior-stop.md
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import blind_control as j263
from experiments import branch_clock as j260
from experiments import branch_env as j257
from experiments import comparison_features as j273
from experiments import goal_twins as j266
from experiments import learned_choice as j267
from jepa_play import recurrent as j272

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = j273.DEFAULT_DATA_DIR
DEFAULT_OUT_JSON = ROOT / "notes" / "results" / "interior-stop.json"
DEFAULT_OUT_MD = ROOT / "notes" / "results" / "interior-stop.md"

DEV_SEED: int = j266.DEV_SEED  # 1401
FIT_SEEDS: Tuple[int, ...] = j273.FIT_SEEDS  # (1801, 1802, 1803)
WORLD_SEED_OFFSET: int = 300
DEFAULT_N_GROUPS: int = 32
MAX_OPS: int = j257.MAX_OPS  # 16

LEFT_INTERIOR_NODE: int = 2
LEFT_INTERIOR_EDGE: Tuple[int, int] = (1, 0)
RIGHT_INTERIOR_NODE: int = 6
RIGHT_INTERIOR_EDGE: Tuple[int, int] = (5, 0)

GATE_ALL_EIGHT_RATE: float = 0.90
GATE_DUAL_COMPLETE_RATE: float = 0.90
GATE_INTERIOR_PAIR_RATE: float = 0.90

ARMS: Tuple[str, ...] = j273.ARMS  # ("ordinary", "aligned", "scrambled")


@dataclass(frozen=True)
class InteriorStopGroup:
    """One shared depth-4 graph with 4 MatchedPairs (8 episodes)."""

    graph_id: str
    left_leaf: j257.MatchedPair
    left_interior: j257.MatchedPair
    right_leaf: j257.MatchedPair
    right_interior: j257.MatchedPair


class GoalMaskedEnvAdapter:
    """Adapter substituting only observed ``goal_vec`` on reset/step; scorer unchanged."""

    def __init__(
        self,
        env: j257.BranchEnv,
        observed_goal_vec: np.ndarray,
    ) -> None:
        self._env = env
        self._observed_goal_vec = np.asarray(observed_goal_vec, dtype=np.float32).copy()

    def _mask_obs(self, obs: j257.BranchObs) -> j257.BranchObs:
        return replace(obs, goal_vec=self._observed_goal_vec.copy())

    def reset(self) -> j257.BranchObs:
        return self._mask_obs(self._env.reset())

    def step(self, action: int) -> Tuple[j257.BranchObs, int, bool]:
        obs, outcome, done = self._env.step(action)
        return self._mask_obs(obs), outcome, done

    def score(self) -> Tuple[bool, bool]:
        return self._env.score()

    @property
    def cursor(self) -> int:
        return self._env._cursor

    @property
    def first_inspect_side(self) -> Optional[int]:
        return self._env._first_inspect_side

    @property
    def ops_used(self) -> int:
        return self._env._ops_used

    @property
    def invalid_ops(self) -> int:
        return self._env._invalid_ops

    @property
    def revisits(self) -> int:
        return self._env._revisits

    @property
    def return_used(self) -> bool:
        return self._env._return_used

    @property
    def terminated_by(self) -> str:
        return self._env._terminated_by


def _interior_target(side: int) -> Tuple[int, Tuple[int, int]]:
    if side == 0:
        return LEFT_INTERIOR_NODE, LEFT_INTERIOR_EDGE
    if side == 1:
        return RIGHT_INTERIOR_NODE, RIGHT_INTERIOR_EDGE
    raise ValueError(f"Expected side 0 or 1, got {side}")


def build_interior_stop_groups(
    seed: int = DEV_SEED,
    n: int = DEFAULT_N_GROUPS,
) -> List[InteriorStopGroup]:
    """Build ``n`` shared depth-4 graph groups with leaf and interior goal pairs."""
    twin_groups = j266.goal_twins(seed=seed, n=n)
    groups: List[InteriorStopGroup] = []

    for idx, (left_leaf, right_leaf) in enumerate(twin_groups):
        l_node, l_edge = _interior_target(0)
        r_node, r_edge = _interior_target(1)

        left_interior = j266._make_pair(
            pair_id=f"{left_leaf.pair_id}_interior",
            winning_side=0,
            present_first=left_leaf.present_first,
            root_id=left_leaf.complete.root_id,
            node_vecs=left_leaf.complete.node_vecs,
            edges=left_leaf.complete.edges,
            goal_node_id=l_node,
            terminal_edge=l_edge,
        )
        right_interior = j266._make_pair(
            pair_id=f"{right_leaf.pair_id}_interior",
            winning_side=1,
            present_first=right_leaf.present_first,
            root_id=right_leaf.complete.root_id,
            node_vecs=right_leaf.complete.node_vecs,
            edges=right_leaf.complete.edges,
            goal_node_id=r_node,
            terminal_edge=r_edge,
        )
        groups.append(
            InteriorStopGroup(
                graph_id=f"interior_stop_{seed}_{idx:02d}",
                left_leaf=left_leaf,
                left_interior=left_interior,
                right_leaf=right_leaf,
                right_interior=right_interior,
            )
        )

    return groups


def _missed_stop_at_interior_target(
    world: j257.BranchWorld,
    actions: Sequence[int],
    max_ops: int = MAX_OPS,
) -> bool:
    """True if complete interior episode arrived at target node and did not ANSWER."""
    if not world.is_complete or world.goal_node_id not in (
        LEFT_INTERIOR_NODE,
        RIGHT_INTERIOR_NODE,
    ):
        return False
    env = j257.BranchEnv(world, max_ops=max_ops)
    env.reset()
    for action in actions:
        if env._cursor == world.goal_node_id:
            return action != j257.ANSWER
        _obs, _outcome, done = env.step(action)
        if done:
            break
    return False


@dataclass
class EpisodeOutcome:
    """Compact telemetry for one executed episode in J276."""

    world_id: str
    pair_id: str
    stratum: str
    is_complete: bool
    winning_side: int
    goal_depth: str  # "leaf" or "interior"
    correct: bool
    missed_interior_stop: bool
    premature_stop: bool
    false_abstention: bool
    timeout: bool
    ops_used: int
    invalid_ops: int
    revisits: int
    return_used: bool
    terminated_by: str
    actions: Tuple[int, ...]
    outcomes: Tuple[int, ...]
    forward_calls: int
    obs_seq_hash: str
    state_seq_hash: Optional[str]
    margins: Optional[Tuple[float, ...]]
    mean_margin: Optional[float]


_step = jax.jit(j272.step)


def run_neural_episode_j272(
    world: j257.BranchWorld,
    params: Mapping[str, jax.Array],
    pair_id: str,
    goal_depth: str,
    *,
    observed_goal_vec: Optional[np.ndarray] = None,
    max_ops: int = MAX_OPS,
) -> EpisodeOutcome:
    """Execute one episode with a frozen J272 policy and single recurrent call per action."""
    raw_env = j257.BranchEnv(world, max_ops=max_ops)
    env: Any = (
        GoalMaskedEnvAdapter(raw_env, observed_goal_vec)
        if observed_goal_vec is not None
        else raw_env
    )
    obs = env.reset()
    state = params["h0"]

    actions: List[int] = []
    outcomes: List[int] = []
    obs_vecs: List[np.ndarray] = []
    state_seq: List[np.ndarray] = [np.asarray(state, dtype=np.float32)]
    margins: List[float] = []
    forward_calls = 0

    done = False
    while not done:
        obs_vec = j260.pack(obs)
        obs_vecs.append(obs_vec)

        out = _step(params, jnp.asarray(obs_vec, dtype=jnp.float32), state)
        forward_calls += 1
        action = int(jnp.argmax(out.logits))
        margin = float(out.margin)
        state = out.state

        state_seq.append(np.asarray(state, dtype=np.float32))
        margins.append(margin)

        obs, outcome, done = env.step(action)
        actions.append(action)
        outcomes.append(int(outcome))

    correct, premature_stop = env.score()
    missed_stop = _missed_stop_at_interior_target(world, actions, max_ops=max_ops)
    false_abstention = world.is_complete and (str(raw_env._terminated_by).upper() == "ABSTAIN")
    timeout = str(raw_env._terminated_by).upper() == "TIMEOUT"

    return EpisodeOutcome(
        world_id=world.world_id,
        pair_id=pair_id,
        stratum=world.stratum,
        is_complete=world.is_complete,
        winning_side=world.winning_side,
        goal_depth=goal_depth,
        correct=bool(correct),
        missed_interior_stop=bool(missed_stop),
        premature_stop=bool(premature_stop),
        false_abstention=bool(false_abstention),
        timeout=bool(timeout),
        ops_used=int(raw_env._ops_used),
        invalid_ops=int(raw_env._invalid_ops),
        revisits=int(raw_env._revisits),
        return_used=bool(raw_env._return_used),
        terminated_by=str(raw_env._terminated_by),
        actions=tuple(actions),
        outcomes=tuple(outcomes),
        forward_calls=forward_calls,
        obs_seq_hash=j263._hash_obs_seq(obs_vecs),
        state_seq_hash=j263._hash_state_seq(state_seq),
        margins=tuple(margins),
        mean_margin=float(np.mean(margins)) if margins else None,
    )


def run_scripted_episode(
    world: j257.BranchWorld,
    pair_id: str,
    goal_depth: str,
    *,
    scripted_name: str = "scripted",
    max_ops: int = MAX_OPS,
) -> EpisodeOutcome:
    """Execute one episode with a J257 scripted reference policy."""
    rec = j263.run_scripted_episode(
        world, scripted_name, pair_id=pair_id, max_ops=max_ops
    )
    missed_stop = _missed_stop_at_interior_target(world, rec.actions, max_ops=max_ops)
    false_abstention = world.is_complete and (str(rec.terminated_by).upper() == "ABSTAIN")
    return EpisodeOutcome(
        world_id=rec.world_id,
        pair_id=rec.pair_id,
        stratum=rec.stratum,
        is_complete=rec.is_complete,
        winning_side=rec.winning_side,
        goal_depth=goal_depth,
        correct=bool(rec.correct),
        missed_interior_stop=bool(missed_stop),
        premature_stop=bool(rec.premature_stop),
        false_abstention=bool(false_abstention),
        timeout=bool(rec.timeout),
        ops_used=int(rec.ops_used),
        invalid_ops=int(rec.invalid_ops),
        revisits=int(rec.revisits),
        return_used=bool(rec.return_used),
        terminated_by=str(rec.terminated_by),
        actions=tuple(rec.actions),
        outcomes=tuple(rec.outcomes),
        forward_calls=0,
        obs_seq_hash=rec.obs_seq_hash,
        state_seq_hash=None,
        margins=None,
        mean_margin=None,
    )


def run_pair(
    pair: j257.MatchedPair,
    goal_depth: str,
    *,
    policy_kind: str,
    params: Optional[Mapping[str, jax.Array]] = None,
    scripted_name: str = "scripted",
    observed_goal_vec_complete: Optional[np.ndarray] = None,
    max_ops: int = MAX_OPS,
) -> Tuple[EpisodeOutcome, EpisodeOutcome, Tuple[str, str]]:
    """Run a MatchedPair honoring ``present_first`` with independent resets."""
    if pair.present_first == "complete":
        order: Tuple[str, str] = ("complete", "missing")
    elif pair.present_first == "missing":
        order = ("missing", "complete")
    else:
        raise ValueError(f"Unknown present_first: {pair.present_first!r}")

    executed: Dict[str, EpisodeOutcome] = {}
    for slot in order:
        world = pair.complete if slot == "complete" else pair.missing
        if policy_kind == "neural":
            assert params is not None
            mask_vec = observed_goal_vec_complete if slot == "complete" else None
            rec = run_neural_episode_j272(
                world,
                params,
                pair_id=pair.pair_id,
                goal_depth=goal_depth,
                observed_goal_vec=mask_vec,
                max_ops=max_ops,
            )
        elif policy_kind == "scripted":
            rec = run_scripted_episode(
                world,
                pair_id=pair.pair_id,
                goal_depth=goal_depth,
                scripted_name=scripted_name,
                max_ops=max_ops,
            )
        else:
            raise ValueError(f"Unknown policy_kind: {policy_kind!r}")
        executed[slot] = rec

    return executed["complete"], executed["missing"], order


def _summarize_episodes(eps: Sequence[EpisodeOutcome]) -> Dict[str, Any]:
    n = len(eps)
    if n == 0:
        return {
            "count": 0,
            "success_rate": 0.0,
            "missed_interior_stop_rate": 0.0,
            "premature_stop_rate": 0.0,
            "false_abstention_rate": 0.0,
            "timeout_rate": 0.0,
            "mean_ops": 0.0,
            "mean_margin": None,
        }
    margins = [e.mean_margin for e in eps if e.mean_margin is not None]
    return {
        "count": n,
        "success_rate": sum(e.correct for e in eps) / n,
        "missed_interior_stop_rate": sum(e.missed_interior_stop for e in eps) / n,
        "premature_stop_rate": sum(e.premature_stop for e in eps) / n,
        "false_abstention_rate": sum(e.false_abstention for e in eps) / n,
        "timeout_rate": sum(e.timeout for e in eps) / n,
        "mean_ops": float(np.mean([e.ops_used for e in eps])),
        "mean_margin": float(np.mean(margins)) if margins else None,
    }


def evaluate_policy_on_groups(
    *,
    policy_id: str,
    policy_kind: str,
    groups: Sequence[InteriorStopGroup],
    params: Optional[Mapping[str, jax.Array]] = None,
    scripted_name: str = "scripted",
    hold_goal_to_leaf: bool = False,
    trace_path: Optional[Path] = None,
    max_ops: int = MAX_OPS,
) -> Dict[str, Any]:
    """Evaluate one policy across a list of InteriorStopGroups."""
    all_eight_ok = 0
    left_dual_ok = 0
    right_dual_ok = 0
    left_interior_pair_ok = 0
    right_interior_pair_ok = 0
    left_leaf_pair_ok = 0
    right_leaf_pair_ok = 0
    left_actions_identical = 0
    right_actions_identical = 0

    by_condition: Dict[str, List[EpisodeOutcome]] = {
        "left_leaf_complete": [],
        "left_leaf_missing": [],
        "left_interior_complete": [],
        "left_interior_missing": [],
        "right_leaf_complete": [],
        "right_leaf_missing": [],
        "right_interior_complete": [],
        "right_interior_missing": [],
    }
    traces: List[Dict[str, Any]] = []

    for g in groups:
        l_mask = g.left_leaf.complete.goal_vec if hold_goal_to_leaf else None
        r_mask = g.right_leaf.complete.goal_vec if hold_goal_to_leaf else None

        llc, llm, ll_ord = run_pair(
            g.left_leaf, "leaf", policy_kind=policy_kind, params=params,
            scripted_name=scripted_name, observed_goal_vec_complete=l_mask, max_ops=max_ops,
        )
        lic, lim, li_ord = run_pair(
            g.left_interior, "interior", policy_kind=policy_kind, params=params,
            scripted_name=scripted_name, observed_goal_vec_complete=l_mask, max_ops=max_ops,
        )
        rlc, rlm, rl_ord = run_pair(
            g.right_leaf, "leaf", policy_kind=policy_kind, params=params,
            scripted_name=scripted_name, observed_goal_vec_complete=r_mask, max_ops=max_ops,
        )
        ric, rim, ri_ord = run_pair(
            g.right_interior, "interior", policy_kind=policy_kind, params=params,
            scripted_name=scripted_name, observed_goal_vec_complete=r_mask, max_ops=max_ops,
        )

        by_condition["left_leaf_complete"].append(llc)
        by_condition["left_leaf_missing"].append(llm)
        by_condition["left_interior_complete"].append(lic)
        by_condition["left_interior_missing"].append(lim)
        by_condition["right_leaf_complete"].append(rlc)
        by_condition["right_leaf_missing"].append(rlm)
        by_condition["right_interior_complete"].append(ric)
        by_condition["right_interior_missing"].append(rim)

        if all(r.correct for r in (llc, llm, lic, lim, rlc, rlm, ric, rim)):
            all_eight_ok += 1
        if llc.correct and lic.correct:
            left_dual_ok += 1
        if rlc.correct and ric.correct:
            right_dual_ok += 1
        if llc.correct and llm.correct:
            left_leaf_pair_ok += 1
        if rlc.correct and rlm.correct:
            right_leaf_pair_ok += 1
        if lic.correct and lim.correct:
            left_interior_pair_ok += 1
        if ric.correct and rim.correct:
            right_interior_pair_ok += 1
        if llc.actions == lic.actions:
            left_actions_identical += 1
        if rlc.actions == ric.actions:
            right_actions_identical += 1

        if trace_path is not None:
            for rec, p_ord in (
                (llc, ll_ord), (llm, ll_ord),
                (lic, li_ord), (lim, li_ord),
                (rlc, rl_ord), (rlm, rl_ord),
                (ric, ri_ord), (rim, ri_ord),
            ):
                row = asdict(rec)
                row["policy_id"] = policy_id
                row["graph_id"] = g.graph_id
                row["hold_goal_to_leaf"] = bool(hold_goal_to_leaf)
                row["presentation_order"] = list(p_ord)
                traces.append(row)

    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(trace_path, "wt", encoding="utf-8") as fh:
            for row in traces:
                fh.write(json.dumps(row) + "\n")

    n = len(groups)
    denom = float(n) if n else 1.0
    return {
        "policy_id": policy_id,
        "hold_goal_to_leaf": bool(hold_goal_to_leaf),
        "n_groups": n,
        "all_eight_rate": all_eight_ok / denom,
        "left_dual_complete_rate": left_dual_ok / denom,
        "right_dual_complete_rate": right_dual_ok / denom,
        "left_leaf_pair_rate": left_leaf_pair_ok / denom,
        "right_leaf_pair_rate": right_leaf_pair_ok / denom,
        "left_interior_pair_rate": left_interior_pair_ok / denom,
        "right_interior_pair_rate": right_interior_pair_ok / denom,
        "left_complete_actions_identical_rate": left_actions_identical / denom,
        "right_complete_actions_identical_rate": right_actions_identical / denom,
        "conditions": {k: _summarize_episodes(v) for k, v in by_condition.items()},
    }


def evaluate_block_gates(
    *,
    aligned: Mapping[str, Any],
    script: Mapping[str, Any],
    aligned_goal_fixed: Mapping[str, Any],
) -> Dict[str, Any]:
    """Evaluate J276 gates for a single seed block."""
    script_ok = (
        script["all_eight_rate"] == 1.0
        and script["left_dual_complete_rate"] == 1.0
        and script["right_dual_complete_rate"] == 1.0
        and script["left_interior_pair_rate"] == 1.0
        and script["right_interior_pair_rate"] == 1.0
    )
    neg_ctrl_ok = (
        aligned_goal_fixed["left_dual_complete_rate"] == 0.0
        and aligned_goal_fixed["right_dual_complete_rate"] == 0.0
        and aligned_goal_fixed["left_complete_actions_identical_rate"] == 1.0
        and aligned_goal_fixed["right_complete_actions_identical_rate"] == 1.0
    )
    controls_ok = script_ok and neg_ctrl_ok

    all_eight_ok = aligned["all_eight_rate"] >= GATE_ALL_EIGHT_RATE
    left_dual_ok = aligned["left_dual_complete_rate"] >= GATE_DUAL_COMPLETE_RATE
    right_dual_ok = aligned["right_dual_complete_rate"] >= GATE_DUAL_COMPLETE_RATE
    left_int_ok = aligned["left_interior_pair_rate"] >= GATE_INTERIOR_PAIR_RATE
    right_int_ok = aligned["right_interior_pair_rate"] >= GATE_INTERIOR_PAIR_RATE

    aligned_passed = all(
        (all_eight_ok, left_dual_ok, right_dual_ok, left_int_ok, right_int_ok)
    )
    status = (
        "INCONCLUSIVE"
        if not controls_ok
        else ("PASS" if aligned_passed else "FAIL")
    )
    return {
        "script_ok": script_ok,
        "neg_ctrl_ok": neg_ctrl_ok,
        "controls_ok": controls_ok,
        "all_eight_ok": all_eight_ok,
        "left_dual_ok": left_dual_ok,
        "right_dual_ok": right_dual_ok,
        "left_interior_pair_ok": left_int_ok,
        "right_interior_pair_ok": right_int_ok,
        "aligned_passed": aligned_passed,
        "status": status,
    }


def _format_markdown(report: Mapping[str, Any]) -> str:
    lines: List[str] = [
        "# J276 Interior Stop",
        "",
        f"- Status: `{report['status']}`",
        f"- Fit seeds: `{report['config']['fit_seeds']}` | World seed offset: `+{report['config']['world_seed_offset']}`",
        f"- Groups per seed: `{report['config']['n_groups']}` (8 episodes per group)",
        "",
        "| Seed | Arm | All-8 | Dual L | Dual R | Int Pair L | Int Pair R | Status |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for block in report["blocks"]:
        s = block["fit_seed"]
        for label, res in [
            ("script", block["controls"]["script"]),
            ("aligned_goal_fixed", block["controls"]["aligned_goal_fixed"]),
            ("authored", block["controls"]["authored"]),
            ("aligned", block["arms"]["aligned"]),
            ("ordinary", block["arms"]["ordinary"]),
            ("scrambled", block["arms"]["scrambled"]),
        ]:
            st = block["gates"]["status"] if label == "aligned" else "-"
            lines.append(
                f"| {s} | `{label}` | {res['all_eight_rate']:.3f} | "
                f"{res['left_dual_complete_rate']:.3f} | {res['right_dual_complete_rate']:.3f} | "
                f"{res['left_interior_pair_rate']:.3f} | {res['right_interior_pair_rate']:.3f} | {st} |"
            )
    return "\n".join(lines) + "\n"


def run_score(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_json: Optional[Path] = DEFAULT_OUT_JSON,
    out_md: Optional[Path] = DEFAULT_OUT_MD,
    n_groups: int = DEFAULT_N_GROUPS,
) -> Dict[str, Any]:
    """Load and verify frozen J273 checkpoints, then score J276 interior-stop blocks."""
    manifest, checkpoints = j273.load_verified_checkpoints(
        data_dir, fit_seeds=FIT_SEEDS, arms=ARMS
    )
    j273._verify_schedule(
        manifest,
        checkpoints,
        FIT_SEEDS,
        ARMS,
        j273.BASE_PAIRS_PER_STRATUM,
        j273.GOAL_TWIN_GROUPS,
    )

    trace_dir = Path(data_dir) / "j276_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    blocks: List[Dict[str, Any]] = []
    all_controls_ok = True
    all_pass = True

    for fit_seed in FIT_SEEDS:
        seed_int = int(fit_seed)
        world_seed = seed_int + WORLD_SEED_OFFSET
        groups = build_interior_stop_groups(seed=world_seed, n=n_groups)

        ctrl_script = evaluate_policy_on_groups(
            policy_id="script",
            policy_kind="scripted",
            groups=groups,
            scripted_name="scripted",
            trace_path=trace_dir / f"s{seed_int}_script.jsonl.gz",
        )
        ctrl_authored = evaluate_policy_on_groups(
            policy_id="authored",
            policy_kind="neural",
            groups=groups,
            params=checkpoints["authored"],
            trace_path=trace_dir / f"s{seed_int}_authored.jsonl.gz",
        )

        arm_results: Dict[str, Any] = {}
        for arm in ARMS:
            aid = j273._arm_id(arm, seed_int)
            arm_results[arm] = evaluate_policy_on_groups(
                policy_id=aid,
                policy_kind="neural",
                groups=groups,
                params=checkpoints[aid],
                trace_path=trace_dir / f"{aid}.jsonl.gz",
            )

        aligned_id = j273._arm_id("aligned", seed_int)
        ctrl_goal_fixed = evaluate_policy_on_groups(
            policy_id=f"{aligned_id}_goal_fixed",
            policy_kind="neural",
            groups=groups,
            params=checkpoints[aligned_id],
            hold_goal_to_leaf=True,
            trace_path=trace_dir / f"{aligned_id}_goal_fixed.jsonl.gz",
        )

        gates = evaluate_block_gates(
            aligned=arm_results["aligned"],
            script=ctrl_script,
            aligned_goal_fixed=ctrl_goal_fixed,
        )
        if not gates["controls_ok"]:
            all_controls_ok = False
        if gates["status"] != "PASS":
            all_pass = False

        blocks.append(
            {
                "fit_seed": seed_int,
                "world_seed": world_seed,
                "controls": {
                    "script": ctrl_script,
                    "authored": ctrl_authored,
                    "aligned_goal_fixed": ctrl_goal_fixed,
                },
                "arms": arm_results,
                "gates": gates,
            }
        )

    status = "INCONCLUSIVE" if not all_controls_ok else ("PASS" if all_pass else "FAIL")
    report: Dict[str, Any] = {
        "experiment": "J276-interior-stop",
        "status": status,
        "config": {
            "fit_seeds": list(FIT_SEEDS),
            "world_seed_offset": WORLD_SEED_OFFSET,
            "n_groups": int(n_groups),
            "arms": list(ARMS),
            "max_ops": MAX_OPS,
            "gate_all_eight_rate": GATE_ALL_EIGHT_RATE,
            "gate_dual_complete_rate": GATE_DUAL_COMPLETE_RATE,
            "gate_interior_pair_rate": GATE_INTERIOR_PAIR_RATE,
        },
        "blocks": blocks,
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(_format_markdown(report), encoding="utf-8")

    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="J276 interior-stop experiment")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_score(
        data_dir=args.data_dir,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
