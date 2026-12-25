"""Triangle check: verify reciprocal swaps against auxiliary endpoint associations (J88).

Fits J25 system once (nav_seed=23, visual_seed=25, depth=2), teacher off,
external store off. Before corruption, trains auxiliary bidirectional
capital<->demonym associations from the 40 familiar triples via JAX ridge per
direction (nav.name_code width=128, ridge=1e-4, cosine threshold >= 0.75).

At inference, uses learned J85 map action source sets and J84 inverse choices
to identify the hub (two outgoing actions) and leaf actions (one each). For
each J87 guarded step linking hub and leaf, also reads the other leaf from the
hub via the same corrupted J84 guard and requires the auxiliary prediction from
the first leaf to agree with the other leaf. Rejects missing or ambiguous reads.

Compares against unchanged J87 control on:
- Clean: 40 * 6 = 240 queries as J80.
- Coherent swaps: for each disjoint pair (2k, 2k+1), k=0..19, separately swap
  capitals or demonyms between countries, changing BOTH directions (4 slots)
  coherently via the raw lookup wrapper. Query all 6 ordered different-role
  paths on both triples, exemplar triple (2k+2)%40.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments import defer_check as dc
from experiments import latent_inverse as li
from experiments import live_expression as le
from experiments import local_conflict as lc
from experiments import local_gap as lg
from experiments import state_probes as sp
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SEED = lg.SEED
VISUAL_SEED = lg.VISUAL_SEED
DEPTH = lg.DEPTH
ADJ_EDGES = lg.ADJ_EDGES
PAIRS_6 = lg.PAIRS_6
DEFAULT_TOL = li.DEFAULT_TOL

AUX_WIDTH = 128
AUX_RIDGE = 1e-4
AUX_COSINE_THRESHOLD = 0.75
UNAFFECTED_RATIO_MIN = 0.90

OUT_JSON_PATH = ROOT / "notes/results/triangle-check.json"
OUT_MD_PATH = ROOT / "notes/results/triangle-check.md"

CATEGORIES = ("clean", "affected", "unaffected")


class SwappedLocalLookup:
    """Raw lookup wrapper applying coherent bidirectional swaps."""

    def __init__(
        self,
        base_familiar: nav.Familiar,
        swaps: dict[tuple[int, str], str],
    ) -> None:
        self._base = base_familiar
        self.words = base_familiar.words
        self._swaps = {(int(a), nav.key(w)): v for (a, w), v in swaps.items()}
        self.calls = 0
        self.swap_hits = 0

    def lookup(self, action: int, word: str) -> str | None:
        self.calls += 1
        k = (int(action), nav.key(word))
        if k in self._swaps:
            self.swap_hits += 1
            return self._swaps[k]
        return self._base.lookup(int(action), word)


def identify_hub_and_leaf_actions(
    action_candidates: dict[int, frozenset[int]],
    inverse_map: dict[int, int | None],
) -> tuple[int, int, int, int]:
    """Identify hub-to-leaf and leaf-to-hub opaque actions from learned maps only.

    Returns ``(h2l_a, h2l_b, l2h_a, l2h_b)``.
    """
    outgoing: dict[int, list[int]] = {}
    for act, srcs in sorted(action_candidates.items()):
        for s in srcs:
            outgoing.setdefault(int(s), []).append(int(act))

    hubs = [s for s, acts in outgoing.items() if len(acts) == 2]
    if len(hubs) != 1:
        raise ValueError(f"Expected exactly 1 hub state with 2 outgoing actions, got {hubs}")
    h2l_a, h2l_b = sorted(outgoing[hubs[0]])
    l2h_a = inverse_map.get(h2l_a)
    l2h_b = inverse_map.get(h2l_b)
    if l2h_a is None or l2h_b is None or l2h_a == l2h_b:
        raise ValueError(f"Invalid leaf-to-hub inverses for {(h2l_a, h2l_b)}: {(l2h_a, l2h_b)}")
    return int(h2l_a), int(h2l_b), int(l2h_a), int(l2h_b)


def fit_auxiliary_triangle_maps(
    training: list[list[str]],
    base_familiar: nav.Familiar,
    action_candidates: dict[int, frozenset[int]],
    inverse_map: dict[int, int | None],
    *,
    width: int = AUX_WIDTH,
    ridge: float = AUX_RIDGE,
) -> tuple[dict[tuple[int, int], np.ndarray], tuple[int, int, int, int], int]:
    """Fit bidirectional JAX ridge maps between the two opaque leaf actions."""
    h2l_a, h2l_b, l2h_a, l2h_b = identify_hub_and_leaf_actions(action_candidates, inverse_map)
    leaf_a_words: list[str] = []
    leaf_b_words: list[str] = []
    for triple in training:
        found_pair = None
        for w in triple:
            la = base_familiar.lookup(h2l_a, w)
            lb = base_familiar.lookup(h2l_b, w)
            if la is not None and lb is not None:
                if found_pair is not None:
                    raise ValueError(f"Multiple hub candidates found in triple {triple}")
                found_pair = (la, lb)
        if found_pair is None:
            raise ValueError(f"No hub candidate found in triple {triple}")
        leaf_a_words.append(found_pair[0])
        leaf_b_words.append(found_pair[1])

    xa = jnp.stack([jnp.asarray(nav.name_code(w, width=width)) for w in leaf_a_words])
    xb = jnp.stack([jnp.asarray(nav.name_code(w, width=width)) for w in leaf_b_words])
    n = xa.shape[0]
    eye = ridge * jnp.eye(n, dtype=xa.dtype)
    w_a_to_b = np.asarray(xa.T @ jnp.linalg.solve(xa @ xa.T + eye, xb), dtype=np.float32)
    w_b_to_a = np.asarray(xb.T @ jnp.linalg.solve(xb @ xb.T + eye, xa), dtype=np.float32)

    aux_maps = {
        (h2l_a, h2l_b): w_a_to_b,
        (h2l_b, h2l_a): w_b_to_a,
    }
    extra_bytes = int(w_a_to_b.nbytes + w_b_to_a.nbytes)
    return aux_maps, (h2l_a, h2l_b, l2h_a, l2h_b), extra_bytes


def _normalized_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class TriangleGuardLookup:
    """J84 guard augmented with auxiliary endpoint consistency check."""

    def __init__(
        self,
        guard: li.LatentInverseGuardLookup,
        aux_maps: dict[tuple[int, int], np.ndarray],
        topology: tuple[int, int, int, int],
        *,
        width: int = AUX_WIDTH,
        threshold: float = AUX_COSINE_THRESHOLD,
    ) -> None:
        self._guard = guard
        self.words = guard.words
        self._aux_maps = aux_maps
        h2l_a, h2l_b, l2h_a, l2h_b = topology
        self._h2l = (h2l_a, h2l_b)
        self._l2h_to_h2l = {l2h_a: h2l_a, l2h_b: h2l_b}
        self._width = int(width)
        self._threshold = float(threshold)
        self.aux_checks = 0
        self.aux_accepts = 0
        self.aux_rejects = 0
        self.aux_missing_other = 0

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

        h2l_a, h2l_b = self._h2l
        if act in self._h2l:
            hub_word = word
            first_leaf = val
            first_h2l = act
            other_h2l = h2l_b if act == h2l_a else h2l_a
        elif act in self._l2h_to_h2l:
            first_h2l = self._l2h_to_h2l[act]
            other_h2l = h2l_b if first_h2l == h2l_a else h2l_a
            hub_word = val
            first_leaf = word
        else:
            return None

        self.aux_checks += 1
        other_leaf = self._guard.lookup(other_h2l, hub_word)
        if other_leaf is None:
            self.aux_missing_other += 1
            return None

        first_vec = nav.name_code(first_leaf, width=self._width)
        pred_vec = first_vec @ self._aux_maps[(first_h2l, other_h2l)]
        other_vec = nav.name_code(other_leaf, width=self._width)
        if _normalized_cosine(pred_vec, other_vec) >= self._threshold:
            self.aux_accepts += 1
            return val
        self.aux_rejects += 1
        return None


def make_triangle_system(
    base_system: le.LiveSystem,
    raw_lookup: Any,
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
    aux_maps: dict[tuple[int, int], np.ndarray],
    topology: tuple[int, int, int, int],
    *,
    width: int = AUX_WIDTH,
    threshold: float = AUX_COSINE_THRESHOLD,
) -> tuple[le.LiveSystem, TriangleGuardLookup, dict[str, int]]:
    """Build a LiveSystem using J87 presence probes + TriangleGuardLookup."""
    n_actions = len(base_system.perm)
    guard = li.LatentInverseGuardLookup(raw_lookup, inverse_map)
    tri_guard = TriangleGuardLookup(
        guard, aux_maps, topology, width=width, threshold=threshold
    )
    estimate_local, vocab, probe_stats = dc.make_deferred_state_estimator(
        raw_lookup, action_candidates, n_actions=n_actions
    )
    arm_sys = le.LiveSystem(
        navigator=base_system.navigator,
        missing_state=base_system.missing_state,
        local_familiar=tri_guard,  # type: ignore[arg-type]
        local_vocab=vocab,
        estimate_local=estimate_local,
        perm=base_system.perm,
        renderer=base_system.renderer,
    )
    return arm_sys, tri_guard, probe_stats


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
    uses_role = any(swapped_role in e for e in edges)
    return "affected" if uses_role else "unaffected"


def build_swap_map(
    base_familiar: nav.Familiar,
    n_actions: int,
    triple_a: list[str],
    triple_b: list[str],
    swapped_role: int,
) -> dict[tuple[int, str], str]:
    """Build coherent 4-slot bidirectional swap between two triples for one leaf role."""
    act_h2l = lg.find_opaque_action(base_familiar, n_actions, triple_a[0], triple_a[swapped_role])
    act_l2h = lg.find_opaque_action(base_familiar, n_actions, triple_a[swapped_role], triple_a[0])
    hub_a, leaf_a = triple_a[0], triple_a[swapped_role]
    hub_b, leaf_b = triple_b[0], triple_b[swapped_role]
    return {
        (act_h2l, hub_a): leaf_b,
        (act_h2l, hub_b): leaf_a,
        (act_l2h, leaf_b): hub_a,
        (act_l2h, leaf_a): hub_b,
    }


def run_arm(
    arm_name: str,
    base_system: le.LiveSystem,
    training: list[list[str]],
    fact_map: dict[tuple[int, str], str],
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
    aux_maps: dict[tuple[int, int], np.ndarray] | None,
    topology: tuple[int, int, int, int] | None,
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
        "aux_missing_other": 0,
        "estimate_calls": 0,
        "probe_calls": 0,
        "probe_successes": 0,
        "incorrect_emitted_facts": 0,
    }
    qid = 0

    def _build_sys(raw: Any) -> tuple[le.LiveSystem, Any, dict[str, int]]:
        if arm_name == "triangle":
            assert aux_maps is not None and topology is not None
            return make_triangle_system(
                base_system, raw, inverse_map, action_candidates, aux_maps, topology
            )
        return dc.make_deferred_system(base_system, raw, inverse_map, action_candidates)

    def _accum(raw: Any, guard: Any, stats: dict[str, int]) -> None:
        totals["raw_read_calls_incl_probes"] += raw.calls
        totals["swap_hits"] += getattr(raw, "swap_hits", 0)
        totals["guard_calls"] += guard.guard_calls
        totals["reciprocal_accepts"] += guard.reciprocal_accepts
        totals["witness_accepts"] += guard.witness_accepts
        totals["guard_rejections"] += guard.rejections
        totals["aux_checks"] += getattr(guard, "aux_checks", 0)
        totals["aux_accepts"] += getattr(guard, "aux_accepts", 0)
        totals["aux_rejects"] += getattr(guard, "aux_rejects", 0)
        totals["aux_missing_other"] += getattr(guard, "aux_missing_other", 0)
        totals["estimate_calls"] += stats["calls"]
        totals["probe_calls"] += stats["probes"]
        totals["probe_successes"] += stats["successes"]

    def _run_one(
        arm_sys: le.LiveSystem,
        pair_idx: int,
        t_idx: int,
        src: int,
        dst: int,
        swapped_role: int | None,
    ) -> None:
        nonlocal qid
        triple = training[t_idx]
        ex_idx = (t_idx + 1) % n_triples if swapped_role is None else (2 * pair_idx + 2) % n_triples
        exemplar_triple = training[ex_idx]
        source_name = triple[src]
        exemplar_name = exemplar_triple[dst]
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
        cases.append([qid, pair_idx, t_idx, src, dst, r_code, cat, outcome, len(segs), bad_facts])
        qid += 1

    # 1. Clean control: 40 * 6 = 240
    clean_raw = lc.CountingLocalLookup(base_system.local_familiar)
    clean_sys, clean_guard, clean_stats = _build_sys(clean_raw)
    for t_idx in range(n_triples):
        for src, dst in PAIRS_6:
            _run_one(clean_sys, -1, t_idx, src, dst, swapped_role=None)
    _accum(clean_raw, clean_guard, clean_stats)

    # 2. Disjoint pairs (2k, 2k+1), k=0..19; swap capital (role 1) or demonym (role 2)
    for pair_idx in range(n_triples // 2):
        idx_a = 2 * pair_idx
        idx_b = 2 * pair_idx + 1
        for swapped_role in (1, 2):
            swaps = build_swap_map(
                base_system.local_familiar,
                n_actions,
                training[idx_a],
                training[idx_b],
                swapped_role,
            )
            raw = SwappedLocalLookup(base_system.local_familiar, swaps)
            arm_sys, guard, stats = _build_sys(raw)
            for t_idx in (idx_a, idx_b):
                for src, dst in PAIRS_6:
                    _run_one(arm_sys, pair_idx, t_idx, src, dst, swapped_role=swapped_role)
            _accum(raw, guard, stats)

    tiles = stream.close()
    visual_ids = [(t.query_id, t.segment_index) for t in tiles]
    distinct_digests = len({t.digest for t in tiles})
    visual_ids_match = (visual_ids == text_ids) and (len(set(text_ids)) == len(text_ids))

    total_correct = sum(b["correct"] for b in summary.values())
    total_abstain = sum(b["abstain"] for b in summary.values())
    total_wrong = sum(b["wrong"] for b in summary.values())

    return {
        "total_queries": len(cases),
        "total_correct": total_correct,
        "total_abstain": total_abstain,
        "total_wrong": total_wrong,
        "segments_emitted": len(text_ids),
        "visuals_rendered": len(tiles),
        "distinct_tile_digests": distinct_digests,
        "visual_ids_match_text_ids": visual_ids_match,
        **totals,
        "summary": summary,
        "cases": cases,
    }


def check_gates(primary: dict[str, Any]) -> dict[str, bool]:
    clean = primary["summary"]["clean"]
    affected = primary["summary"]["affected"]
    unaffected = primary["summary"]["unaffected"]
    gates = {
        "clean_240_exact": (
            clean["total"] == 240 and clean["correct"] == 240 and clean["abstain"] == 0 and clean["wrong"] == 0
        ),
        "affected_all_abstain": (
            affected["total"] > 0 and affected["abstain"] == affected["total"] and affected["wrong"] == 0
        ),
        "unaffected_ge_90pct": (
            unaffected["total"] > 0 and unaffected["correct"] >= int(np.ceil(UNAFFECTED_RATIO_MIN * unaffected["total"]))
        ),
        "zero_wrong_finals": primary["total_wrong"] == 0,
        "zero_incorrect_emitted_facts": primary["incorrect_emitted_facts"] == 0,
        "visual_coverage_complete": bool(primary["visual_ids_match_text_ids"]),
    }
    gates["passed"] = all(gates.values())
    return gates


def run() -> dict[str, Any]:
    system, training, _unique_sigs = lg.fit_system_with_sigs(
        seed=SEED, visual_seed=VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    fact_map = lg.build_clean_fact_map(training, system.perm)
    inverse_map, _choice_records = li.select_latent_inverses(
        system.navigator.codes, system.navigator.maps, system.missing_state, tol=DEFAULT_TOL
    )
    action_candidates, _cand_records = sp.derive_action_source_candidates(
        system.navigator.codes, system.navigator.maps, system.missing_state, tol=DEFAULT_TOL
    )
    aux_maps, topology, extra_param_bytes = fit_auxiliary_triangle_maps(
        training,
        system.local_familiar,
        action_candidates,
        inverse_map,
        width=AUX_WIDTH,
        ridge=AUX_RIDGE,
    )

    control_j87 = run_arm(
        "control", system, training, fact_map, inverse_map, action_candidates, None, None
    )
    triangle_j88 = run_arm(
        "triangle", system, training, fact_map, inverse_map, action_candidates, aux_maps, topology
    )
    gates = check_gates(triangle_j88)

    return {
        "experiment": "J88-triangle-check",
        "config": {
            "nav_seed": SEED,
            "visual_seed": VISUAL_SEED,
            "depth": DEPTH,
            "tile_size": le.TILE_SIZE,
            "tol": DEFAULT_TOL,
            "aux_width": AUX_WIDTH,
            "aux_ridge": AUX_RIDGE,
            "aux_cosine_threshold": AUX_COSINE_THRESHOLD,
            "unaffected_ratio_min": UNAFFECTED_RATIO_MIN,
            "extra_param_bytes": extra_param_bytes,
            "teacher": False,
            "external_store": False,
            "device_kind": jax.devices()[0].device_kind,
        },
        "control_j87": control_j87,
        "triangle_j88": triangle_j88,
        "gates": gates,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    cfg = report["config"]
    ctrl = report["control_j87"]
    tri = report["triangle_j88"]
    g = report["gates"]
    lines = [
        "# Triangle check: auxiliary endpoint associations for coherent swaps (J88)",
        "",
        f"J25 system fitted once (`nav_seed={cfg['nav_seed']}`, `visual_seed={cfg['visual_seed']}`, `depth={cfg['depth']}`),",
        "teacher off, external store off.",
        f"Auxiliary bidirectional JAX ridge maps (`width={cfg['aux_width']}`, `ridge={cfg['aux_ridge']}`, `cosine >= {cfg['aux_cosine_threshold']}`, `extra_param_bytes={cfg['extra_param_bytes']}`).",
        "",
        f"- **Device:** {cfg['device_kind']}",
        f"- **Primary gates passed:** `{g['passed']}`",
        "",
        "## Results",
        "",
        "| Arm | Category | Correct | Abstain | Wrong | Total | Incorrect facts | Raw calls per arm |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_label, arm in (("control_j87", ctrl), ("triangle_j88", tri)):
        for cat in CATEGORIES:
            b = arm["summary"][cat]
            lines.append(
                f"| {arm_label} | {cat} | {b['correct']} | {b['abstain']} | {b['wrong']} | {b['total']} | {b['incorrect_facts']} | {arm['raw_read_calls_incl_probes']} |"
            )
    lines.extend([
        "",
        "The brief counted one triple per pair in its totals but specified both. Testing both doubles the counts. The same 90% threshold requires 144 of 160 unaffected answers. Neither half retained any.",
        "",
        "## Gates",
        "",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Assumptions and limitations",
        "",
        "- **Intact auxiliary maps:** The auxiliary bidirectional capital<->demonym ridge maps are trained on the same 40 familiar triples before corruption and are assumed intact at inference.",
        "- **Error localization:** If a coherent swap breaks triangle agreement, the check abstains on the affected step; it does not localize which of the two leaf edges is corrupted.",
        "- **Scope:** Evaluates only coherent 4-slot bidirectional swaps on disjoint pairs `(2k, 2k+1)` (20 pairs x 2 relations x 2 triples x 6 paths = 480 swap queries: 320 affected, 160 unaffected; plus 240 clean). No general safety claims.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.triangle_check",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_triangle_check.py tests/test_defer_check.py",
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
    tri = report["triangle_j88"]
    ctrl = report["control_j87"]
    print(
        f"J88 passed={g['passed']} "
        f"ctrl_wrong={ctrl['total_wrong']} ctrl_aff_abstain={ctrl['summary']['affected']['abstain']}/{ctrl['summary']['affected']['total']} "
        f"tri_clean={tri['summary']['clean']['correct']}/{tri['summary']['clean']['total']} "
        f"tri_aff_abstain={tri['summary']['affected']['abstain']}/{tri['summary']['affected']['total']} "
        f"tri_unaff={tri['summary']['unaffected']['correct']}/{tri['summary']['unaffected']['total']} "
        f"tri_wrong={tri['total_wrong']} raw={tri['raw_read_calls_incl_probes']}"
    )


if __name__ == "__main__":
    main()
