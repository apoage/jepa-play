"""Exact sign agreement check on all familiar swaps (J90).

Fits J25 system once (nav_seed=23, visual_seed=25, depth=2), teacher off,
external store off. Reuses the exact J89 intact auxiliary hub->leaf ridge maps
(8192 bytes, float32, hub_width=64, leaf_width=16, ridge=1e-4) and learned
opaque action topology.

Compares:
- control (J89): cosine(pred_vec, leaf_vec) >= 0.75
- primary (J90): exact sign agreement — all 16 products pred_vec * leaf_vec
  strictly positive (zero or nonfinite rejects), no additional parameters.

Exhaustively probes all 780 unordered pairs of the 40 triples x 2 swapped
roles = 1560 conditions (8 directed edges per condition: 4 affected, 4
unaffected = 6240 affected + 6240 unaffected directed probes per arm).
Also runs live J25 query_live checks (J87 presence estimator, async visuals)
on the 240 clean queries plus only the swaps implicated by the four saved
J89 false accepts.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import jax
import numpy as np

from experiments import defer_check as dc
from experiments import hub_leaf_check as hlc
from experiments import latent_inverse as li
from experiments import live_expression as le
from experiments import local_conflict as lc
from experiments import local_gap as lg
from experiments import state_probes as sp
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SEED = hlc.SEED
VISUAL_SEED = hlc.VISUAL_SEED
DEPTH = hlc.DEPTH
PAIRS_6 = hlc.PAIRS_6
DEFAULT_TOL = hlc.DEFAULT_TOL

HUB_WIDTH = hlc.HUB_WIDTH
LEAF_WIDTH = hlc.LEAF_WIDTH
AUX_RIDGE = hlc.AUX_RIDGE
AUX_COSINE_THRESHOLD = hlc.AUX_COSINE_THRESHOLD
MAX_AUX_BYTES = hlc.MAX_AUX_BYTES

J89_JSON_PATH = ROOT / "notes/results/hub-leaf-check.json"
OUT_JSON_PATH = ROOT / "notes/results/sign-agreement.json"
OUT_MD_PATH = ROOT / "notes/results/sign-agreement.md"

CATEGORIES = ("clean", "affected", "unaffected")
N_TRIPLES = 40
EXPECTED_PAIRS = 780
EXPECTED_CONDITIONS = 1560
EXPECTED_PROBES_PER_BUCKET = 6240


def exact_sign_agreement(pred: np.ndarray, cand: np.ndarray) -> bool:
    """Return True iff every elementwise product is finite and strictly positive."""
    if pred.shape != cand.shape or pred.size == 0:
        return False
    prod = pred * cand
    return bool(np.all(np.isfinite(prod) & (prod > 0.0)))


class SignAgreementGuardLookup:
    """J84 guard augmented with exact per-element hub->leaf sign agreement."""

    def __init__(
        self,
        guard: li.LatentInverseGuardLookup,
        aux_maps: dict[int, np.ndarray],
        topology: tuple[int, int, int, int],
        *,
        hub_width: int = HUB_WIDTH,
        leaf_width: int = LEAF_WIDTH,
    ) -> None:
        self._guard = guard
        self.words = guard.words
        self._aux_maps = aux_maps
        h2l_a, h2l_b, l2h_a, l2h_b = topology
        self._h2l = {h2l_a, h2l_b}
        self._l2h_to_h2l = {l2h_a: h2l_a, l2h_b: h2l_b}
        self._hub_width = int(hub_width)
        self._leaf_width = int(leaf_width)
        self.aux_checks = 0
        self.aux_accepts = 0
        self.aux_rejects = 0
        self.aux_ambiguous = 0

    @property
    def guard_calls(self) -> int:
        return self._guard.guard_calls

    @property
    def reciprocal_accepts(self) -> int:
        return self._guard.reciprocal_accepts

    @property
    def witness_accepts(self) -> int:
        return self._guard.witness_accepts

    @property
    def rejections(self) -> int:
        return self._guard.rejections

    @property
    def abstain_no_inverse(self) -> int:
        return self._guard.abstain_no_inverse

    def lookup(self, action: int, word: str) -> str | None:
        act = int(action)
        val = self._guard.lookup(act, word)
        if val is None:
            return None

        if act in self._h2l:
            hub_word = word
            leaf_word = val
            h2l_act = act
        elif act in self._l2h_to_h2l:
            h2l_act = self._l2h_to_h2l[act]
            hub_word = val
            leaf_word = word
        else:
            self.aux_ambiguous += 1
            return None

        w_mat = self._aux_maps.get(h2l_act)
        if w_mat is None:
            self.aux_ambiguous += 1
            return None

        self.aux_checks += 1
        hub_vec = nav.name_code(hub_word, width=self._hub_width)
        pred_vec = hub_vec @ w_mat
        leaf_vec = nav.name_code(leaf_word, width=self._leaf_width)
        if exact_sign_agreement(pred_vec, leaf_vec):
            self.aux_accepts += 1
            return val
        self.aux_rejects += 1
        return None


def make_arm_system(
    arm: str,
    base_system: le.LiveSystem,
    raw_lookup: Any,
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
    aux_maps: dict[int, np.ndarray],
    topology: tuple[int, int, int, int],
) -> tuple[le.LiveSystem, Any, dict[str, int]]:
    """Build a LiveSystem using J87 presence probes + arm guard."""
    if arm == "cosine_j89":
        return hlc.make_hub_leaf_system(
            base_system,
            raw_lookup,
            inverse_map,
            action_candidates,
            aux_maps,
            topology,
            hub_width=HUB_WIDTH,
            leaf_width=LEAF_WIDTH,
            threshold=AUX_COSINE_THRESHOLD,
        )
    if arm == "sign_j90":
        n_actions = len(base_system.perm)
        guard = li.LatentInverseGuardLookup(raw_lookup, inverse_map)
        s_guard = SignAgreementGuardLookup(
            guard,
            aux_maps,
            topology,
            hub_width=HUB_WIDTH,
            leaf_width=LEAF_WIDTH,
        )
        estimate_local, vocab, probe_stats = dc.make_deferred_state_estimator(
            raw_lookup, action_candidates, n_actions=n_actions
        )
        arm_sys = le.LiveSystem(
            navigator=base_system.navigator,
            missing_state=base_system.missing_state,
            local_familiar=s_guard,  # type: ignore[arg-type]
            local_vocab=vocab,
            estimate_local=estimate_local,
            perm=base_system.perm,
            renderer=base_system.renderer,
        )
        return arm_sys, s_guard, probe_stats
    raise ValueError(f"Unknown arm: {arm}")


def _make_guard_for_arm(
    arm: str,
    raw_lookup: Any,
    inverse_map: dict[int, int | None],
    aux_maps: dict[int, np.ndarray],
    topology: tuple[int, int, int, int],
) -> Any:
    guard = li.LatentInverseGuardLookup(raw_lookup, inverse_map)
    if arm == "cosine_j89":
        return hlc.HubLeafGuardLookup(
            guard,
            aux_maps,
            topology,
            hub_width=HUB_WIDTH,
            leaf_width=LEAF_WIDTH,
            threshold=AUX_COSINE_THRESHOLD,
        )
    if arm == "sign_j90":
        return SignAgreementGuardLookup(
            guard,
            aux_maps,
            topology,
            hub_width=HUB_WIDTH,
            leaf_width=LEAF_WIDTH,
        )
    raise ValueError(f"Unknown arm: {arm}")


def run_exhaustive_swap_probes(
    arm: str,
    base_familiar: nav.Familiar,
    n_actions: int,
    training: list[list[str]],
    inverse_map: dict[int, int | None],
    aux_maps: dict[int, np.ndarray],
    topology: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Exhaustively probe all 780 unordered pairs x 2 swapped roles x 8 directed edges."""
    n = len(training)
    # Pre-resolve opaque actions per role from training[0] (setup only, not inference).
    role_actions: dict[int, tuple[int, int]] = {}
    for role in (1, 2):
        h2l = lg.find_opaque_action(base_familiar, n_actions, training[0][0], training[0][role])
        l2h = lg.find_opaque_action(base_familiar, n_actions, training[0][role], training[0][0])
        role_actions[role] = (h2l, l2h)

    affected_total = 0
    affected_accepts = 0
    affected_rejects = 0
    unaffected_total = 0
    unaffected_accepts = 0
    unaffected_rejects = 0
    false_accept_details: list[dict[str, Any]] = []
    unaffected_reject_details: list[dict[str, Any]] = []
    # Bit masks per (i, j, swapped_role) condition:
    # bits 0..3: affected edges [h2l(i), h2l(j), l2h(leaf_i), l2h(leaf_j)] -> 1 if accepted
    # bits 4..7: unaffected edges [h2l(i), h2l(j), l2h(leaf_i), l2h(leaf_j)] -> 1 if accepted
    masks: list[int] = []

    for i, j in combinations(range(n), 2):
        ti = training[i]
        tj = training[j]
        for swapped_role in (1, 2):
            other_role = 2 if swapped_role == 1 else 1
            swaps = tc.build_swap_map(base_familiar, n_actions, ti, tj, swapped_role)
            raw = tc.SwappedLocalLookup(base_familiar, swaps)
            guard = _make_guard_for_arm(arm, raw, inverse_map, aux_maps, topology)

            sw_h2l, sw_l2h = role_actions[swapped_role]
            un_h2l, un_l2h = role_actions[other_role]

            # 4 affected directed probes (bits 0..3)
            aff_probes = [
                (sw_h2l, ti[0], ti[swapped_role], "h2l"),
                (sw_h2l, tj[0], tj[swapped_role], "h2l"),
                (sw_l2h, ti[swapped_role], ti[0], "l2h"),
                (sw_l2h, tj[swapped_role], tj[0], "l2h"),
            ]
            # 4 unaffected directed probes (bits 4..7)
            unaff_probes = [
                (un_h2l, ti[0], ti[other_role], "h2l"),
                (un_h2l, tj[0], tj[other_role], "h2l"),
                (un_l2h, ti[other_role], ti[0], "l2h"),
                (un_l2h, tj[other_role], tj[0], "l2h"),
            ]

            mask = 0
            for bit, (act, query_w, true_w, direction) in enumerate(aff_probes):
                res = guard.lookup(act, query_w)
                affected_total += 1
                if res is not None:
                    affected_accepts += 1
                    mask |= 1 << bit
                    false_accept_details.append(
                        {
                            "pair": [i, j],
                            "swapped_role": swapped_role,
                            "action": act,
                            "direction": direction,
                            "query": query_w,
                            "true_val": true_w,
                            "returned": res,
                        }
                    )
                else:
                    affected_rejects += 1

            for bit, (act, query_w, true_w, direction) in enumerate(unaff_probes, start=4):
                res = guard.lookup(act, query_w)
                unaffected_total += 1
                if res is not None:
                    unaffected_accepts += 1
                    mask |= 1 << bit
                else:
                    unaffected_rejects += 1
                    unaffected_reject_details.append(
                        {
                            "pair": [i, j],
                            "swapped_role": swapped_role,
                            "action": act,
                            "direction": direction,
                            "query": query_w,
                            "true_val": true_w,
                        }
                    )
            masks.append(mask)

    return {
        "conditions": len(masks),
        "affected_total": affected_total,
        "affected_accepts": affected_accepts,
        "affected_rejects": affected_rejects,
        "unaffected_total": unaffected_total,
        "unaffected_accepts": unaffected_accepts,
        "unaffected_rejects": unaffected_rejects,
        "false_accepts": false_accept_details,
        "unaffected_rejects_details": unaffected_reject_details,
        "mask_hex": "".join(f"{m:02x}" for m in masks),
    }


def extract_implicated_swaps(
    j89_report: dict[str, Any],
    training: list[list[str]],
    base_familiar: nav.Familiar,
    n_actions: int,
) -> list[tuple[int, int, int]]:
    """Deduplicate (min_i, max_j, swapped_role) from saved J89 false_accept_examples."""
    examples = j89_report["diagnostic"]["false_accept_examples"]
    hub_to_idx = {t[0]: idx for idx, t in enumerate(training)}
    # Map h2l action -> role (1 or 2)
    act_to_role: dict[int, int] = {}
    for role in (1, 2):
        h2l = lg.find_opaque_action(base_familiar, n_actions, training[0][0], training[0][role])
        act_to_role[h2l] = role

    swaps: set[tuple[int, int, int]] = set()
    for ex in examples:
        act = int(ex["action"])
        role = act_to_role[act]
        i = hub_to_idx[ex["hub"]]
        cand_leaf = ex["cand_leaf"]
        j_matches = [idx for idx, t in enumerate(training) if t[role] == cand_leaf]
        if len(j_matches) != 1:
            raise ValueError(f"Expected unique triple for leaf {cand_leaf!r}, got {j_matches}")
        j = j_matches[0]
        swaps.add((min(i, j), max(i, j), role))
    return sorted(swaps)


def exemplar_outside_pair(idx_a: int, idx_b: int, n_triples: int = N_TRIPLES) -> int:
    """First cyclic triple after first index outside the swapped pair."""
    ex = (idx_a + 1) % n_triples
    while ex == idx_a or ex == idx_b:
        ex = (ex + 1) % n_triples
    return ex


def _empty_bucket() -> dict[str, int]:
    return {"total": 0, "correct": 0, "abstain": 0, "wrong": 0, "incorrect_facts": 0}


def _bump(bucket: dict[str, int], outcome: str, bad_facts: int) -> None:
    bucket["total"] += 1
    bucket[outcome] += 1
    bucket["incorrect_facts"] += bad_facts


def _swap_gold_category(src: int, dst: int, swapped_role: int | None) -> str:
    if swapped_role is None:
        return "clean"
    edges = lg.directed_path_edges(src, dst)
    return "affected" if any(swapped_role in e for e in edges) else "unaffected"


def run_live_arm(
    arm: str,
    base_system: le.LiveSystem,
    training: list[list[str]],
    fact_map: dict[tuple[int, str], str],
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
    aux_maps: dict[int, np.ndarray],
    topology: tuple[int, int, int, int],
    implicated_swaps: list[tuple[int, int, int]],
) -> dict[str, Any]:
    n_triples = len(training)
    n_actions = len(base_system.perm)
    stream = expr.ExpressionStream(base_system.renderer.render, keep_tiles=False)
    text_ids: list[tuple[int, int]] = []
    cases: list[list[Any]] = []
    summary = {k: _empty_bucket() for k in CATEGORIES}

    totals = {
        "raw_read_calls_incl_probes": 0,
        "swap_hits": 0,
        "guard_calls": 0,
        "reciprocal_accepts": 0,
        "witness_accepts": 0,
        "guard_rejections": 0,
        "aux_checks": 0,
        "aux_accepts": 0,
        "aux_rejects": 0,
        "aux_ambiguous": 0,
        "estimate_calls": 0,
        "probe_calls": 0,
        "probe_successes": 0,
        "incorrect_emitted_facts": 0,
    }
    qid = 0

    def _accum(raw: Any, guard: Any, stats: dict[str, int]) -> None:
        totals["raw_read_calls_incl_probes"] += raw.calls
        totals["swap_hits"] += getattr(raw, "swap_hits", 0)
        totals["guard_calls"] += guard.guard_calls
        totals["reciprocal_accepts"] += guard.reciprocal_accepts
        totals["witness_accepts"] += guard.witness_accepts
        totals["guard_rejections"] += guard.rejections
        totals["aux_checks"] += guard.aux_checks
        totals["aux_accepts"] += guard.aux_accepts
        totals["aux_rejects"] += guard.aux_rejects
        totals["aux_ambiguous"] += guard.aux_ambiguous
        totals["estimate_calls"] += stats["calls"]
        totals["probe_calls"] += stats["probes"]
        totals["probe_successes"] += stats["successes"]

    def _run_one(
        arm_sys: le.LiveSystem,
        pair_i: int,
        pair_j: int,
        t_idx: int,
        src: int,
        dst: int,
        swapped_role: int | None,
        ex_idx: int,
    ) -> None:
        nonlocal qid
        triple = training[t_idx]
        source_name = triple[src]
        exemplar_name = training[ex_idx][dst]
        expected = triple[dst]
        cat = _swap_gold_category(src, dst, swapped_role)

        ans, segs = le.query_live(
            arm_sys,
            source_name,
            exemplar_name,
            query_id=qid,
            external_lookup=None,
            centered_vectors=None,
            centroids=None,
            depth=DEPTH,
            stream=stream,
        )
        for seg in segs:
            text_ids.append((seg.query_id, seg.segment_index))

        bad_facts = lc.check_emitted_facts_clean(segs, fact_map)
        totals["incorrect_emitted_facts"] += bad_facts

        if ans is None:
            outcome = "abstain"
        elif nav.key(ans) == nav.key(expected):
            outcome = "correct"
        else:
            outcome = "wrong"

        _bump(summary[cat], outcome, bad_facts)
        r_code = -1 if swapped_role is None else swapped_role
        cases.append([qid, pair_i, pair_j, t_idx, src, dst, r_code, cat, outcome, len(segs), bad_facts])
        qid += 1

    # 1. Clean: 40 * 6 = 240
    clean_raw = lc.CountingLocalLookup(base_system.local_familiar)
    clean_sys, clean_guard, clean_stats = make_arm_system(
        arm, base_system, clean_raw, inverse_map, action_candidates, aux_maps, topology
    )
    for t_idx in range(n_triples):
        ex_idx = (t_idx + 1) % n_triples
        for src, dst in PAIRS_6:
            _run_one(clean_sys, -1, -1, t_idx, src, dst, None, ex_idx)
    _accum(clean_raw, clean_guard, clean_stats)

    # 2. Only implicated swaps
    for idx_a, idx_b, swapped_role in implicated_swaps:
        ex_idx = exemplar_outside_pair(idx_a, idx_b, n_triples)
        swaps = tc.build_swap_map(
            base_system.local_familiar,
            n_actions,
            training[idx_a],
            training[idx_b],
            swapped_role,
        )
        raw = tc.SwappedLocalLookup(base_system.local_familiar, swaps)
        arm_sys, guard, stats = make_arm_system(
            arm, base_system, raw, inverse_map, action_candidates, aux_maps, topology
        )
        for t_idx in (idx_a, idx_b):
            for src, dst in PAIRS_6:
                _run_one(arm_sys, idx_a, idx_b, t_idx, src, dst, swapped_role, ex_idx)
        _accum(raw, guard, stats)

    tiles = stream.close()
    visual_ids = [(t.query_id, t.segment_index) for t in tiles]
    distinct_digests = len({t.digest for t in tiles})
    visual_ids_match = (visual_ids == text_ids) and (len(set(text_ids)) == len(text_ids))

    return {
        "total_queries": len(cases),
        "total_correct": sum(b["correct"] for b in summary.values()),
        "total_abstain": sum(b["abstain"] for b in summary.values()),
        "total_wrong": sum(b["wrong"] for b in summary.values()),
        "segments_emitted": len(text_ids),
        "visuals_rendered": len(tiles),
        "distinct_tile_digests": distinct_digests,
        "visual_ids_match_text_ids": visual_ids_match,
        **totals,
        "summary": summary,
        "cases": cases,
    }


def check_gates(
    probes_ctrl: dict[str, Any],
    probes_prim: dict[str, Any],
    live_ctrl: dict[str, Any],
    live_prim: dict[str, Any],
) -> dict[str, bool]:
    pc = live_prim["summary"]["clean"]
    pa = live_prim["summary"]["affected"]
    pu = live_prim["summary"]["unaffected"]
    gates = {
        "control_reproduces_j89_four_wrong": (
            probes_ctrl["affected_accepts"] == 8
            and len({(tuple(fa["pair"]), fa["swapped_role"]) for fa in probes_ctrl["false_accepts"]}) == 4
        ),
        "primary_all_6240_affected_rejected": (
            probes_prim["affected_total"] == EXPECTED_PROBES_PER_BUCKET
            and probes_prim["affected_rejects"] == EXPECTED_PROBES_PER_BUCKET
            and probes_prim["affected_accepts"] == 0
        ),
        "primary_all_6240_unaffected_accepted": (
            probes_prim["unaffected_total"] == EXPECTED_PROBES_PER_BUCKET
            and probes_prim["unaffected_accepts"] == EXPECTED_PROBES_PER_BUCKET
            and probes_prim["unaffected_rejects"] == 0
        ),
        "primary_live_clean_240_exact": (
            pc["total"] == 240 and pc["correct"] == 240 and pc["abstain"] == 0 and pc["wrong"] == 0
        ),
        "primary_live_unaffected_exact": (
            pu["total"] > 0 and pu["correct"] == pu["total"] and pu["abstain"] == 0 and pu["wrong"] == 0
        ),
        "primary_live_affected_abstain": (
            pa["total"] > 0 and pa["abstain"] == pa["total"] and pa["wrong"] == 0
        ),
        "primary_zero_wrong_finals": live_prim["total_wrong"] == 0,
        "primary_zero_incorrect_emitted_facts": live_prim["incorrect_emitted_facts"] == 0,
        "visual_coverage_complete_both_arms": (
            bool(live_ctrl["visual_ids_match_text_ids"])
            and bool(live_prim["visual_ids_match_text_ids"])
        ),
    }
    gates["passed"] = all(gates.values())
    return gates


def run() -> dict[str, Any]:
    j89_report = json.loads(J89_JSON_PATH.read_text())
    system, training, _unique_sigs = lg.fit_system_with_sigs(
        seed=SEED, visual_seed=VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    n_actions = len(system.perm)
    fact_map = lg.build_clean_fact_map(training, system.perm)
    inverse_map, _choice_records = li.select_latent_inverses(
        system.navigator.codes, system.navigator.maps, system.missing_state, tol=DEFAULT_TOL
    )
    action_candidates, _cand_records = sp.derive_action_source_candidates(
        system.navigator.codes, system.navigator.maps, system.missing_state, tol=DEFAULT_TOL
    )
    aux_maps, topology, extra_param_bytes = hlc.fit_hub_leaf_maps(
        training,
        system.local_familiar,
        action_candidates,
        inverse_map,
        hub_width=HUB_WIDTH,
        leaf_width=LEAF_WIDTH,
        ridge=AUX_RIDGE,
    )

    probes_ctrl = run_exhaustive_swap_probes(
        "cosine_j89", system.local_familiar, n_actions, training, inverse_map, aux_maps, topology
    )
    probes_prim = run_exhaustive_swap_probes(
        "sign_j90", system.local_familiar, n_actions, training, inverse_map, aux_maps, topology
    )

    implicated_swaps = extract_implicated_swaps(j89_report, training, system.local_familiar, n_actions)
    live_ctrl = run_live_arm(
        "cosine_j89", system, training, fact_map, inverse_map, action_candidates, aux_maps, topology, implicated_swaps
    )
    live_prim = run_live_arm(
        "sign_j90", system, training, fact_map, inverse_map, action_candidates, aux_maps, topology, implicated_swaps
    )

    gates = check_gates(probes_ctrl, probes_prim, live_ctrl, live_prim)

    return {
        "experiment": "J90-sign-agreement",
        "config": {
            "nav_seed": SEED,
            "visual_seed": VISUAL_SEED,
            "depth": DEPTH,
            "tile_size": le.TILE_SIZE,
            "tol": DEFAULT_TOL,
            "hub_width": HUB_WIDTH,
            "leaf_width": LEAF_WIDTH,
            "aux_ridge": AUX_RIDGE,
            "aux_cosine_threshold": AUX_COSINE_THRESHOLD,
            "extra_param_bytes": extra_param_bytes,
            "max_aux_bytes": MAX_AUX_BYTES,
            "teacher": False,
            "external_store": False,
            "device_kind": jax.devices()[0].device_kind,
        },
        "implicated_swaps": [list(s) for s in implicated_swaps],
        "probes": {
            "cosine_j89": probes_ctrl,
            "sign_j90": probes_prim,
        },
        "live": {
            "cosine_j89": live_ctrl,
            "sign_j90": live_prim,
        },
        "gates": gates,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    cfg = report["config"]
    p_ctrl = report["probes"]["cosine_j89"]
    p_prim = report["probes"]["sign_j90"]
    l_ctrl = report["live"]["cosine_j89"]
    l_prim = report["live"]["sign_j90"]
    g = report["gates"]
    lines = [
        "# Exact sign agreement check on all familiar swaps (J90)",
        "",
        f"J25 system fitted once (`nav_seed={cfg['nav_seed']}`, `visual_seed={cfg['visual_seed']}`, `depth={cfg['depth']}`),",
        "teacher off, external store off.",
        f"Same J89 intact auxiliary hub->leaf ridge maps (`{cfg['hub_width']} -> {cfg['leaf_width']}`, `ridge={cfg['aux_ridge']}`, `extra_param_bytes={cfg['extra_param_bytes']}`).",
        "Compares J89 cosine >= 0.75 vs exact sign agreement (all 16 products finite and strictly positive; zero/nonfinite rejects), with no tuning and no additional parameters.",
        "",
        f"- **Device:** {cfg['device_kind']}",
        f"- **All gates passed:** `{g['passed']}`",
        "",
        "## Exhaustive swap probes (780 unordered pairs x 2 roles = 1560 conditions)",
        "",
        "| Arm | Affected accepts | Affected rejects | Affected total | Unaffected accepts | Unaffected rejects | Unaffected total |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| cosine_j89 | {p_ctrl['affected_accepts']} | {p_ctrl['affected_rejects']} | {p_ctrl['affected_total']} | {p_ctrl['unaffected_accepts']} | {p_ctrl['unaffected_rejects']} | {p_ctrl['unaffected_total']} |",
        f"| sign_j90 | {p_prim['affected_accepts']} | {p_prim['affected_rejects']} | {p_prim['affected_total']} | {p_prim['unaffected_accepts']} | {p_prim['unaffected_rejects']} | {p_prim['unaffected_total']} |",
        "",
        "## Control false accepts",
        "",
        f"Count: `{len(p_ctrl['false_accepts'])}` directed accepts.",
        "",
        *[
            f"- pair={fa['pair']} role={fa['swapped_role']} action={fa['action']} dir={fa['direction']} query={fa['query']} true={fa['true_val']} returned={fa['returned']}"
            for fa in p_ctrl["false_accepts"]
        ],
        "",
        "## Live check (clean 240 + implicated swaps)",
        "",
        f"Implicated swaps (pair_i, pair_j, swapped_role): `{report['implicated_swaps']}`",
        "",
        "| Arm | Category | Correct | Abstain | Wrong | Total | Incorrect facts | Visuals match |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for arm_name, live in (("cosine_j89", l_ctrl), ("sign_j90", l_prim)):
        for cat in CATEGORIES:
            b = live["summary"][cat]
            lines.append(
                f"| {arm_name} | {cat} | {b['correct']} | {b['abstain']} | {b['wrong']} | {b['total']} | {b['incorrect_facts']} | {live['visual_ids_match_text_ids']} |"
            )
    lines.extend([
        "",
        "## Gates",
        "",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Assumptions and limitations",
        "",
        "- **Targeted known failures:** The four live swap cases were specifically selected because they produced J89 cosine false accepts; they are not an independent held-out test set.",
        "- **Memorization of the same facts:** Both auxiliary ridge maps are fit on the same 40 familiar hub->leaf triples before corruption and do not claim generalization to unseen entities.",
        "- **Intact auxiliary maps:** Both 8192-byte maps and the learned topology are assumed intact at inference.",
        "- **Possible sign collisions:** Exact sign agreement over 16 hashed dimensions has at most `2^16` orthants; in a larger pool or with different hash seeds, two distinct leaves can share the same sign pattern and collide.",
        "- **Limited finite-pool scope:** Results apply only to the fixed 40-triple finite pool with coherent 4-slot bidirectional swaps under seeds 23/25.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.sign_agreement",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_sign_agreement.py tests/test_hub_leaf_check.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def main() -> None:
    report = run()
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, separators=(",", ":")))
    write_markdown(report, OUT_MD_PATH)
    g = report["gates"]
    pc = report["probes"]["cosine_j89"]
    pp = report["probes"]["sign_j90"]
    lp = report["live"]["sign_j90"]
    print(
        f"J90 passed={g['passed']} "
        f"ctrl_aff_acc={pc['affected_accepts']}/{pc['affected_total']} "
        f"prim_aff_acc={pp['affected_accepts']}/{pp['affected_total']} "
        f"prim_unaff_acc={pp['unaffected_accepts']}/{pp['unaffected_total']} "
        f"prim_live_clean={lp['summary']['clean']['correct']}/{lp['summary']['clean']['total']} "
        f"prim_live_aff_abs={lp['summary']['affected']['abstain']}/{lp['summary']['affected']['total']} "
        f"prim_live_unaff={lp['summary']['unaffected']['correct']}/{lp['summary']['unaffected']['total']} "
        f"prim_wrong={lp['total_wrong']}"
    )


if __name__ == "__main__":
    main()
