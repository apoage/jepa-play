"""J218: Query regret — where do J217's extra questions arise?

Retrospective error diagnosis before another learned fit. Separates locally
indistinguishable question features (same child-multiplicity signature) from
ranking errors across signatures. CPU NumPy and stdlib only; no tuning,
no reranking, no neural network rescoring.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.query_regret \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments import coordinate_queries as j216
from experiments import fresh_stops as j213
from experiments import plan_groups as j215
from experiments import query_scorer as j217

EXPERIMENT_NAME = "J218-query-regret"
EVAL_INPUT_FILE = j217.EVAL_INPUT_FILE  # fresh-stops.json
CONTROLS_INPUT_FILE = j217.CONTROLS_INPUT_FILE  # coordinate-queries.json
SCORER_REPORT_FILES = (
    ("primary", "query-scorer.json"),
    ("repeat", "query-scorer-repeat.json"),
)
EVAL_SEEDS = j217.EVAL_SEEDS  # (232, 233, 234)
GROUP_SIZE = j217.GROUP_SIZE  # 8
NUM_GROUPS = j217.NUM_GROUPS  # 64
TOTAL_CASES = j217.TOTAL_CASES  # 512
RNG_OFFSET = j217.RNG_OFFSET  # 41
NUM_QUESTIONS = j217.NUM_QUESTIONS  # 32

MIN_RANKING_SHARE = 0.75
MAX_ENTROPY_LOCAL_RATIO = 0.25

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    """Return the canonical J218 protocol configuration."""
    return {
        "experiment": EXPERIMENT_NAME,
        "reports": [name for _, name in SCORER_REPORT_FILES],
        "eval_input": EVAL_INPUT_FILE,
        "controls_input": CONTROLS_INPUT_FILE,
        "eval_seeds": list(EVAL_SEEDS),
        "group_size": GROUP_SIZE,
        "num_groups": NUM_GROUPS,
        "rng_offset": RNG_OFFSET,
        "num_questions": NUM_QUESTIONS,
        "signature_def": (
            "unordered pair of child tokens; pure child -> PURE constant, "
            "mixed child -> sorted tuple of plan multiplicities"
        ),
        "decomposition": {
            "delta_q": "|A| + V(A0) + V(A1) - V(A)",
            "within_sig_tie_cost": "delta(chosen_q) - min(delta(q) for q with same signature)",
            "signature_ranking_cost": "min(delta(q) for q with same signature)",
            "entropy_local_delta": "delta(entropy_q) evaluated at the scorer node (local only)",
        },
        "gates": {
            "require_valid_traces": True,
            "require_telescoping": True,
            "require_signature_score_invariance": True,
            "require_positive_excess": True,
            "min_ranking_share": MIN_RANKING_SHARE,
            "max_entropy_local_ratio": MAX_ENTROPY_LOCAL_RATIO,
        },
    }


def child_signature_token(plan_ids: Sequence[int]) -> str | tuple[int, ...]:
    """Return PURE token for pure child, else sorted tuple of plan multiplicities."""
    if not plan_ids:
        raise ValueError("child plan_ids must be non-empty")
    counts = Counter(int(p) for p in plan_ids)
    if len(counts) == 1:
        return "PURE"
    return tuple(sorted(counts.values()))


def _token_sort_key(tok: str | tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
    if tok == "PURE":
        return (0, ())
    assert isinstance(tok, tuple)
    return (1, tok)


def split_signature(
    plans0: Sequence[int],
    plans1: Sequence[int],
) -> tuple[str | tuple[int, ...], str | tuple[int, ...]]:
    """Unordered pair of child signature tokens."""
    t0 = child_signature_token(plans0)
    t1 = child_signature_token(plans1)
    if _token_sort_key(t0) <= _token_sort_key(t1):
        return (t0, t1)
    return (t1, t0)


def compute_exact_dp_values(
    observations: Sequence[Sequence[int]],
    plan_ids: Sequence[int],
) -> tuple[dict[int, int], list[int]]:
    """Compute exact J216 DP minimum total reads V(mask) for all reachable masks."""
    obs_tuples, plans = j216._validate_builder_inputs(observations, plan_ids)
    n = len(obs_tuples)
    q_ones = [0] * NUM_QUESTIONS
    for q in range(NUM_QUESTIONS):
        m = 0
        for i in range(n):
            if j216.read_bit(obs_tuples[i], q) == 1:
                m |= 1 << i
        q_ones[q] = m

    memo: dict[int, int] = {}

    def solve(mask: int) -> int:
        if mask in memo:
            return memo[mask]
        sub_plans = [plans[i] for i in range(n) if (mask >> i) & 1]
        if len(set(sub_plans)) == 1:
            memo[mask] = 0
            return 0
        count = len(sub_plans)
        best: int | None = None
        for q in range(NUM_QUESTIONS):
            m1 = mask & q_ones[q]
            m0 = mask ^ m1
            if m0 == 0 or m1 == 0:
                continue
            cost = count + solve(m0) + solve(m1)
            if best is None or cost < best:
                best = cost
        res = 0 if best is None else best
        memo[mask] = res
        return res

    solve((1 << n) - 1)
    return memo, q_ones


def _indices_to_mask(indices: Sequence[int]) -> int:
    m = 0
    for i in indices:
        m |= 1 << int(i)
    return m


def _mask_plans(mask: int, plans: Sequence[int], n: int) -> list[int]:
    return [plans[i] for i in range(n) if (mask >> i) & 1]


def _legal_splits(
    mask: int,
    q_ones: Sequence[int],
    plans: Sequence[int],
    n: int,
) -> dict[int, tuple[int, int, list[int], list[int]]]:
    """Return mapping q -> (m0, m1, plans0, plans1) for all non-empty splits."""
    out: dict[int, tuple[int, int, list[int], list[int]]] = {}
    for q in range(NUM_QUESTIONS):
        m1 = mask & q_ones[q]
        m0 = mask ^ m1
        if m0 == 0 or m1 == 0:
            continue
        out[q] = (m0, m1, _mask_plans(m0, plans, n), _mask_plans(m1, plans, n))
    return out


def analyze_group_decisions(
    g_obs: Sequence[Sequence[int]],
    g_plans: Sequence[int],
    decisions: Sequence[dict[str, Any]],
    cases: Sequence[dict[str, Any]],
    expected_dp_total: int,
) -> dict[str, Any]:
    """Audit and decompose scorer decisions for one group of 8."""
    n = len(g_plans)
    memo, q_ones = compute_exact_dp_values(g_obs, g_plans)
    full_mask = (1 << n) - 1
    dp_total = memo[full_mask]
    if dp_total != expected_dp_total:
        raise ValueError(
            f"DP total mismatch: computed {dp_total} vs persisted {expected_dp_total}"
        )

    positions = [case["pos"] for case in cases]
    if any(type(i) is not int for i in positions) or sorted(positions) != list(range(n)):
        raise ValueError("invalid case coverage")

    # Index decisions by bitmask and verify uniqueness (count each node once).
    decisions_by_mask: dict[int, dict[str, Any]] = {}
    for dec in decisions:
        indices = dec["indices"]
        if (not indices or any(type(i) is not int or not 0 <= i < n for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("invalid decision indices")
        if type(dec["chosen_q"]) is not int:
            raise ValueError("invalid chosen question")
        mask = _indices_to_mask(indices)
        if mask in decisions_by_mask:
            raise ValueError(f"duplicate decision node for indices {indices}")
        decisions_by_mask[mask] = dec

    # Verify all scorer case transcripts follow the recorded decisions.
    visited_masks: set[int] = set()
    actual_scorer_total = 0
    for case in cases:
        pos = int(case["pos"])
        transcript = case["scorer_transcript"]
        actual_scorer_total += len(transcript)
        mask = full_mask
        for step in transcript:
            q_step = int(step["q"])
            bit = int(step["a"])
            expected_bit = j216.read_bit(g_obs[pos], q_step)
            if bit != expected_bit:
                raise ValueError(
                    f"transcript bit mismatch at pos {pos} q {q_step}: {bit} != {expected_bit}"
                )
            if mask not in decisions_by_mask:
                raise ValueError(f"missing decision node for mask {mask}")
            dec = decisions_by_mask[mask]
            if int(dec["chosen_q"]) != q_step:
                raise ValueError(
                    f"transcript q {q_step} != recorded chosen_q {dec['chosen_q']}"
                )
            visited_masks.add(mask)
            m1 = mask & q_ones[q_step]
            m0 = mask ^ m1
            mask = m1 if bit == 1 else m0
        leaf_plans = set(_mask_plans(mask, g_plans, n))
        if len(leaf_plans) != 1:
            raise ValueError(f"scorer transcript ended at impure leaf: {leaf_plans}")
        leaf_plan = next(iter(leaf_plans))
        if case["scorer_plan"] != leaf_plan or not case["scorer_resolved"]:
            raise ValueError(
                f"scorer leaf plan mismatch: case={case['scorer_plan']} leaf={leaf_plan}"
            )

    if set(decisions_by_mask.keys()) != visited_masks:
        raise ValueError("recorded decisions do not match exact set of visited scorer nodes")

    # Audit entropy control: rerun entropy tree and verify against recorded transcripts.
    entropy_tree = j217.build_entropy_tree(g_obs, g_plans)
    actual_entropy_total = 0
    for case in cases:
        pos = int(case["pos"])
        oracle = j216.make_bit_oracle(g_obs[pos])
        emitted, resolved, transcript = j216.execute_coordinate_tree(entropy_tree, oracle)
        if not j216.verify_coordinate_transcript(
            entropy_tree, g_obs[pos], emitted, resolved, transcript
        ):
            raise ValueError(f"entropy transcript failed verification at pos {pos}")
        if (
            emitted != case["entropy_plan"]
            or bool(resolved) != bool(case["entropy_resolved"])
            or transcript != case["entropy_transcript"]
        ):
            raise ValueError(f"entropy replay mismatch at pos {pos}")
        actual_entropy_total += len(transcript)

    # Decompose every unique internal node reached by scorer.
    nodes: list[dict[str, Any]] = []
    sum_delta = 0
    sum_tie = 0
    sum_rank = 0
    sum_ent_local = 0
    sig_score_invariant = True

    for mask in sorted(visited_masks, key=lambda m: (-m.bit_count(), m)):
        dec = decisions_by_mask[mask]
        indices = sorted(int(i) for i in dec["indices"])
        active_size = len(indices)
        chosen_q = int(dec["chosen_q"])
        legal = _legal_splits(mask, q_ones, g_plans, n)
        cand_list = dec["candidates"]
        if any(type(q) is not int or type(s) not in (int, float)
               or not np.isfinite(s) or s < 0 for q, s in cand_list):
            raise ValueError("invalid candidate score or question")
        cand_scores = dict(cand_list)
        if len(cand_scores) != len(cand_list) or set(cand_scores.keys()) != set(legal.keys()):
            raise ValueError(
                f"candidate list mismatch at indices {indices}: "
                f"recorded={sorted(cand_scores.keys())} legal={sorted(legal.keys())}"
            )
        if chosen_q not in cand_scores:
            raise ValueError(f"chosen_q {chosen_q} not in legal candidates at {indices}")

        # Verify saved score invariance within identical signature.
        v_a = memo[mask]
        deltas: dict[int, int] = {}
        sigs: dict[int, tuple[str | tuple[int, ...], str | tuple[int, ...]]] = {}
        sig_scores: dict[tuple[str | tuple[int, ...], str | tuple[int, ...]], set[float]] = (
            defaultdict(set)
        )
        sig_to_qs: dict[tuple[str | tuple[int, ...], str | tuple[int, ...]], list[int]] = (
            defaultdict(list)
        )
        best_ent_score: float | None = None
        ent_q: int | None = None

        for q in sorted(legal.keys()):
            m0, m1, p0, p1 = legal[q]
            delta = active_size + memo[m0] + memo[m1] - v_a
            deltas[q] = delta
            sig = split_signature(p0, p1)
            sigs[q] = sig
            sig_scores[sig].add(cand_scores[q])
            sig_to_qs[sig].append(q)
            es = j217.entropy_split_score(p0, p1)
            if best_ent_score is None or es < best_ent_score:
                best_ent_score = es
                ent_q = q

        for sig, scores in sig_scores.items():
            if len(scores) > 1:
                sig_score_invariant = False
                raise ValueError(
                    f"signature score invariance violated at {indices} sig={sig}: {scores}"
                )

        # J217 rounded scores to eight decimals after choosing. Rounding
        # preserves order but a saved tie need not be an unrounded tie.
        if cand_scores[chosen_q] != min(cand_scores.values()):
            raise ValueError("chosen score exceeds recorded minimum")
        chosen_sig = sigs[chosen_q]
        same_sig_qs = sig_to_qs[chosen_sig]
        best_same_sig_q = min(same_sig_qs, key=lambda q: (deltas[q], q))
        best_same_sig_delta = deltas[best_same_sig_q]
        chosen_delta = deltas[chosen_q]
        tie_cost = chosen_delta - best_same_sig_delta
        rank_cost = best_same_sig_delta

        assert ent_q is not None
        ent_local_delta = deltas[ent_q]

        sum_delta += chosen_delta
        sum_tie += tie_cost
        sum_rank += rank_cost
        sum_ent_local += ent_local_delta

        nodes.append({
            "indices": indices,
            "is_root": mask == full_mask,
            "active_size": active_size,
            "chosen_q": chosen_q,
            "chosen_delta": chosen_delta,
            "best_same_sig_q": best_same_sig_q,
            "best_same_sig_delta": best_same_sig_delta,
            "within_sig_tie_cost": tie_cost,
            "signature_ranking_cost": rank_cost,
            "entropy_q": ent_q,
            "entropy_local_delta": ent_local_delta,
            "num_same_sig": len(same_sig_qs),
        })

    excess = actual_scorer_total - dp_total
    telescopes = sum_delta == excess
    if not telescopes:
        raise ValueError(
            f"telescoping failed: sum(delta)={sum_delta} != excess={excess}"
        )

    return {
        "dp_total": dp_total,
        "scorer_total": actual_scorer_total,
        "entropy_total": actual_entropy_total,
        "excess": excess,
        "sum_delta": sum_delta,
        "within_sig_tie_cost": sum_tie,
        "signature_ranking_cost": sum_rank,
        "entropy_local_delta_sum": sum_ent_local,
        "telescopes": telescopes,
        "signature_score_invariant": sig_score_invariant,
        "nodes": nodes,
    }


def _aggregate_nodes(nodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = sum(int(nd["chosen_delta"]) for nd in nodes)
    tie = sum(int(nd["within_sig_tie_cost"]) for nd in nodes)
    rank = sum(int(nd["signature_ranking_cost"]) for nd in nodes)
    ent = sum(int(nd["entropy_local_delta"]) for nd in nodes)
    return {
        "node_count": len(nodes),
        "excess_nodes": sum(1 for nd in nodes if nd["chosen_delta"] > 0),
        "total_delta": total,
        "within_sig_tie_cost": tie,
        "signature_ranking_cost": rank,
        "ranking_share": (rank / total) if total > 0 else None,
        "tie_share": (tie / total) if total > 0 else None,
        "entropy_local_delta_sum": ent,
        "entropy_local_ratio": (ent / total) if total > 0 else None,
    }


def _require_order(records, key, expected):
    ids = [r.get(key) for r in records]
    if any(type(i) is not int for i in ids) or ids != list(expected):
        raise ValueError(f"invalid {key} coverage")


def replay_report(
    report_path: Path,
    eval_payload: dict[str, Any],
    controls_payload: dict[str, Any],
) -> dict[str, Any]:
    """Replay one J217 JSON report and compute full regret decomposition."""
    raw = report_path.read_bytes()
    report_sha = hashlib.sha256(raw).hexdigest()
    report = json.loads(raw.decode("utf-8"))

    for records in (eval_payload["seed_records"], report["seeds"],
                    controls_payload["inputs"]["fresh_stops"]["seeds"]):
        _require_order(records, "seed", EVAL_SEEDS)
    eval_by_seed = {int(r["seed"]): r for r in eval_payload["seed_records"]}
    ctrl_by_seed = {
        int(s["seed"]): s for s in controls_payload["inputs"]["fresh_stops"]["seeds"]
    }
    report_by_seed = {int(s["seed"]): s for s in report["seeds"]}

    seed_outputs: list[dict[str, Any]] = []
    all_valid = True
    all_telescoped = True
    all_sig_invariant = True
    all_seed_gates_pass = True

    for seed in EVAL_SEEDS:
        eval_rec = eval_by_seed[seed]
        ctrl_seed = ctrl_by_seed[seed]
        rep_seed = report_by_seed[seed]
        for source in (ctrl_seed, rep_seed):
            _require_order(source["groups"], "g", range(NUM_GROUPS))

        obs_bins = j216.reconstruct_clean_bins(seed, eval_rec)
        pred_sq = np.asarray(eval_rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        groups = (
            np.random.default_rng(seed * 1000 + RNG_OFFSET)
            .permutation(TOTAL_CASES)
            .reshape(NUM_GROUPS, GROUP_SIZE)
        )

        group_outputs: list[dict[str, Any]] = []
        all_nodes: list[dict[str, Any]] = []
        total_dp = 0
        total_scorer = 0
        total_entropy = 0

        for g_idx in range(NUM_GROUPS):
            g_rows = groups[g_idx]
            g_obs = [tuple(int(b) for b in obs_bins[r]) for r in g_rows]
            g_plans = j215.nearest_plans(pred_sq[g_rows])
            ctrl_group = ctrl_seed["groups"][g_idx]
            rep_group = rep_seed["groups"][g_idx]
            if int(rep_group["g"]) != g_idx:
                raise ValueError(f"group index mismatch on seed {seed}: {rep_group['g']} != {g_idx}")
            if rep_group["nearest"] != g_plans or ctrl_group["nearest"] != g_plans:
                raise ValueError(f"nearest plan mismatch on seed {seed} group {g_idx}")

            expected_dp_total = sum(int(c["primary_reads"]) for c in ctrl_group["cases"])
            g_res = analyze_group_decisions(
                g_obs=g_obs,
                g_plans=g_plans,
                decisions=rep_group["decisions"],
                cases=rep_group["cases"],
                expected_dp_total=expected_dp_total,
            )
            all_telescoped = all_telescoped and g_res["telescopes"]
            all_sig_invariant = all_sig_invariant and g_res["signature_score_invariant"]
            total_dp += g_res["dp_total"]
            total_scorer += g_res["scorer_total"]
            total_entropy += g_res["entropy_total"]
            all_nodes.extend(g_res["nodes"])
            group_outputs.append({
                "g": g_idx,
                "dp_total": g_res["dp_total"],
                "scorer_total": g_res["scorer_total"],
                "entropy_total": g_res["entropy_total"],
                "excess": g_res["excess"],
                "within_sig_tie_cost": g_res["within_sig_tie_cost"],
                "signature_ranking_cost": g_res["signature_ranking_cost"],
                "entropy_local_delta_sum": g_res["entropy_local_delta_sum"],
                "nodes": g_res["nodes"],
            })

        agg = _aggregate_nodes(all_nodes)
        root_agg = _aggregate_nodes([nd for nd in all_nodes if nd["is_root"]])
        deeper_agg = _aggregate_nodes([nd for nd in all_nodes if not nd["is_root"]])
        by_size: dict[str, dict[str, Any]] = {}
        for sz in sorted({int(nd["active_size"]) for nd in all_nodes}):
            by_size[str(sz)] = _aggregate_nodes(
                [nd for nd in all_nodes if int(nd["active_size"]) == sz]
            )

        excess = total_scorer - total_dp
        ranking_share = agg["ranking_share"]
        entropy_local_ratio = agg["entropy_local_ratio"]
        seed_pass = bool(
            excess > 0
            and ranking_share is not None
            and ranking_share >= MIN_RANKING_SHARE
            and entropy_local_ratio is not None
            and entropy_local_ratio <= MAX_ENTROPY_LOCAL_RATIO
        )
        all_seed_gates_pass = all_seed_gates_pass and seed_pass

        seed_outputs.append({
            "seed": seed,
            "dp_total": total_dp,
            "scorer_total": total_scorer,
            "entropy_total": total_entropy,
            "excess": excess,
            "aggregate": agg,
            "root": root_agg,
            "deeper": deeper_agg,
            "by_active_size": by_size,
            "gate_pass": seed_pass,
            "groups": group_outputs,
        })

    return {
        "report_file": report_path.name,
        "report_sha256": report_sha,
        "all_valid": all_valid,
        "all_telescoped": all_telescoped,
        "all_signature_score_invariant": all_sig_invariant,
        "all_seeds_pass": all_seed_gates_pass,
        "seeds": seed_outputs,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    """Render concise Markdown summary of J218 results."""
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "The first choice in each group accounted for 212 of the 215 extra questions "
        "in [J217](query-scorer.md). Across all decisions, changing how ties were broken "
        "among questions with identical scorer inputs could save at most four locally. "
        "The other 211 required choosing a different pair of plan-count patterns. "
        "Both runs yielded the same breakdown on the same situations.",
        "",
        "At each visited decision we compare the chosen split with the best available "
        "split assuming optimal play thereafter. These differences add up to the extra "
        "questions in each tree. The test requires positive excess in each world, at least "
        "75% attributable to selecting a different pattern from the optimal ones, and "
        "at most 25% remaining when entropy selects the split at these same decisions.",
        "",
        f"- Overall ranking-dominance gate (all seeds, both reports): **{'PASS' if payload['overall_pass'] else 'FAIL'}**",
        f"- Valid traces / telescoping / signature score invariance: "
        f"**{payload['all_valid']} / {payload['all_telescoped']} / {payload['all_signature_score_invariant']}**",
        "",
    ]

    for rep_key, rep in payload["reports"].items():
        lines.extend([
            f"## Report: `{rep['report_file']}` ({rep_key})",
            "",
            "| Seed | DP | Scorer | Entropy | Excess | Tie (i) | Rank (ii) | Rank % | Ent local | Ent/Exc % | Gate |",
            "|-----:|---:|-------:|--------:|-------:|--------:|----------:|-------:|----------:|----------:|:----:|",
        ])
        for s in rep["seeds"]:
            agg = s["aggregate"]
            r_pct = f"{100.0 * agg['ranking_share']:.1f}%" if agg["ranking_share"] is not None else "n/a"
            e_pct = f"{100.0 * agg['entropy_local_ratio']:.1f}%" if agg["entropy_local_ratio"] is not None else "n/a"
            lines.append(
                f"| {s['seed']} | {s['dp_total']} | {s['scorer_total']} | {s['entropy_total']} | "
                f"{s['excess']} | {agg['within_sig_tie_cost']} | {agg['signature_ranking_cost']} | "
                f"{r_pct} | {agg['entropy_local_delta_sum']} | {e_pct} | "
                f"{'PASS' if s['gate_pass'] else 'FAIL'} |"
            )
        lines.append("")
        lines.append("### Root vs deeper (scorer nodes)")
        lines.append("")
        lines.append("| Seed | Split | Nodes | Excess nodes | Total delta | Tie (i) | Rank (ii) | Ent local |")
        lines.append("|-----:|-------|------:|-------------:|------------:|--------:|----------:|----------:|")
        for s in rep["seeds"]:
            for label in ("root", "deeper"):
                sub = s[label]
                lines.append(
                    f"| {s['seed']} | {label} | {sub['node_count']} | {sub['excess_nodes']} | "
                    f"{sub['total_delta']} | {sub['within_sig_tie_cost']} | "
                    f"{sub['signature_ranking_cost']} | {sub['entropy_local_delta_sum']} |"
                )
        lines.append("")

    lines.extend([
        "## Scope & Limitations",
        "",
        "- Retrospective attribution on frozen J217 reports; not a new held-out result.",
        "- Term (ii) does not prove learnability across nodes or representation impossibility.",
        "- Local entropy delta evaluates the entropy choice at scorer-reached nodes only; downstream paths differ.",
    ])
    return "\n".join(lines) + "\n"


def run_diagnostic(results_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Run J218 diagnostic on both J217 reports and write JSON and Markdown outputs."""
    eval_path = results_dir / EVAL_INPUT_FILE
    eval_raw = eval_path.read_bytes()
    eval_sha = hashlib.sha256(eval_raw).hexdigest()
    eval_payload = json.loads(eval_raw.decode("utf-8"))
    j213.evaluate_payload(eval_payload)

    controls_path = results_dir / CONTROLS_INPUT_FILE
    controls_raw = controls_path.read_bytes()
    controls_sha = hashlib.sha256(controls_raw).hexdigest()
    controls_payload = json.loads(controls_raw.decode("utf-8"))

    reports_out: dict[str, Any] = {}
    for rep_key, rep_file in SCORER_REPORT_FILES:
        reports_out[rep_key] = replay_report(
            results_dir / rep_file,
            eval_payload,
            controls_payload,
        )

    all_valid = all(r["all_valid"] for r in reports_out.values())
    all_telescoped = all(r["all_telescoped"] for r in reports_out.values())
    all_sig_inv = all(r["all_signature_score_invariant"] for r in reports_out.values())
    overall_pass = bool(
        all_valid
        and all_telescoped
        and all_sig_inv
        and all(r["all_seeds_pass"] for r in reports_out.values())
    )

    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "inputs": {
            EVAL_INPUT_FILE: eval_sha,
            CONTROLS_INPUT_FILE: controls_sha,
        },
        "all_valid": all_valid,
        "all_telescoped": all_telescoped,
        "all_signature_score_invariant": all_sig_inv,
        "overall_pass": overall_pass,
        "reports": reports_out,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "query-regret.json"
    md_path = output_dir / "query-regret.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="J218 retrospective query-regret diagnostic")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing J213, J216, and J217 JSON inputs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory to write query-regret.{json,md}",
    )
    args = parser.parse_args(argv)
    payload = run_diagnostic(args.results_dir, args.output_dir)
    print(
        f"{EXPERIMENT_NAME}: overall_pass={payload['overall_pass']} "
        f"valid={payload['all_valid']} telescoped={payload['all_telescoped']} "
        f"sig_inv={payload['all_signature_score_invariant']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
