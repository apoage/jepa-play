"""Hub-to-leaf check: localize coherent swaps with compact per-relation maps (J89).

Fits J25 system once (nav_seed=23, visual_seed=25, depth=2), teacher off,
external store off. Before corruption, trains two float32 JAX ridge maps
(ridge=1e-4, 40 examples each) per opaque hub->leaf action from
nav.name_code(hub, 64) to nav.name_code(leaf, 16), totaling 8192 bytes.

At inference, after the J84 guard returns a value in either direction, uses
the learned J88 opaque action topology to identify (hub, leaf, h2l_action) and
accepts iff cosine(predicted_leaf_code, candidate_leaf_code) >= 0.75. Does NOT
read the other leaf. Compares against saved J88 both arms by case identity.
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
from experiments import triangle_check as tc
from jepa_play import expression as expr
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
SEED = lg.SEED
VISUAL_SEED = lg.VISUAL_SEED
DEPTH = lg.DEPTH
PAIRS_6 = lg.PAIRS_6
DEFAULT_TOL = li.DEFAULT_TOL

HUB_WIDTH = 64
LEAF_WIDTH = 16
AUX_RIDGE = 1e-4
AUX_COSINE_THRESHOLD = 0.75
MAX_AUX_BYTES = 8192
UNAFFECTED_MIN_CORRECT = 144

J88_JSON_PATH = ROOT / "notes/results/triangle-check.json"
OUT_JSON_PATH = ROOT / "notes/results/hub-leaf-check.json"
OUT_MD_PATH = ROOT / "notes/results/hub-leaf-check.md"

CATEGORIES = ("clean", "affected", "unaffected")


def fit_hub_leaf_maps(
    training: list[list[str]],
    base_familiar: nav.Familiar,
    action_candidates: dict[int, frozenset[int]],
    inverse_map: dict[int, int | None],
    *,
    hub_width: int = HUB_WIDTH,
    leaf_width: int = LEAF_WIDTH,
    ridge: float = AUX_RIDGE,
) -> tuple[dict[int, np.ndarray], tuple[int, int, int, int], int]:
    """Fit one float32 JAX ridge map per opaque hub->leaf action."""
    h2l_a, h2l_b, l2h_a, l2h_b = tc.identify_hub_and_leaf_actions(
        action_candidates, inverse_map
    )
    hub_words: list[str] = []
    leaf_words: dict[int, list[str]] = {h2l_a: [], h2l_b: []}
    for triple in training:
        found = None
        for w in triple:
            la = base_familiar.lookup(h2l_a, w)
            lb = base_familiar.lookup(h2l_b, w)
            if la is not None and lb is not None:
                if found is not None:
                    raise ValueError(f"Multiple hub candidates in triple {triple}")
                found = (w, la, lb)
        if found is None:
            raise ValueError(f"No hub candidate in triple {triple}")
        hub_words.append(found[0])
        leaf_words[h2l_a].append(found[1])
        leaf_words[h2l_b].append(found[2])

    x_hub = jnp.stack([jnp.asarray(nav.name_code(w, width=hub_width)) for w in hub_words])
    n = x_hub.shape[0]
    gram_inv = x_hub.T @ jnp.linalg.solve(
        x_hub @ x_hub.T + ridge * jnp.eye(n, dtype=x_hub.dtype),
        jnp.eye(n, dtype=x_hub.dtype),
    )

    aux_maps: dict[int, np.ndarray] = {}
    extra_bytes = 0
    for act in (h2l_a, h2l_b):
        y_leaf = jnp.stack(
            [jnp.asarray(nav.name_code(w, width=leaf_width)) for w in leaf_words[act]]
        )
        w_mat = np.asarray(gram_inv @ y_leaf, dtype=np.float32)
        aux_maps[act] = w_mat
        extra_bytes += int(w_mat.nbytes)

    return aux_maps, (h2l_a, h2l_b, l2h_a, l2h_b), extra_bytes


def _normalized_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class HubLeafGuardLookup:
    """J84 guard augmented with direct per-relation hub->leaf cosine check."""

    def __init__(
        self,
        guard: li.LatentInverseGuardLookup,
        aux_maps: dict[int, np.ndarray],
        topology: tuple[int, int, int, int],
        *,
        hub_width: int = HUB_WIDTH,
        leaf_width: int = LEAF_WIDTH,
        threshold: float = AUX_COSINE_THRESHOLD,
    ) -> None:
        self._guard = guard
        self.words = guard.words
        self._aux_maps = aux_maps
        h2l_a, h2l_b, l2h_a, l2h_b = topology
        self._h2l = {h2l_a, h2l_b}
        self._l2h_to_h2l = {l2h_a: h2l_a, l2h_b: h2l_b}
        self._hub_width = int(hub_width)
        self._leaf_width = int(leaf_width)
        self._threshold = float(threshold)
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
        if _normalized_cosine(pred_vec, leaf_vec) >= self._threshold:
            self.aux_accepts += 1
            return val
        self.aux_rejects += 1
        return None


def make_hub_leaf_system(
    base_system: le.LiveSystem,
    raw_lookup: Any,
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
    aux_maps: dict[int, np.ndarray],
    topology: tuple[int, int, int, int],
    *,
    hub_width: int = HUB_WIDTH,
    leaf_width: int = LEAF_WIDTH,
    threshold: float = AUX_COSINE_THRESHOLD,
) -> tuple[le.LiveSystem, HubLeafGuardLookup, dict[str, int]]:
    """Build a LiveSystem using J87 presence probes + HubLeafGuardLookup."""
    n_actions = len(base_system.perm)
    guard = li.LatentInverseGuardLookup(raw_lookup, inverse_map)
    hl_guard = HubLeafGuardLookup(
        guard,
        aux_maps,
        topology,
        hub_width=hub_width,
        leaf_width=leaf_width,
        threshold=threshold,
    )
    estimate_local, vocab, probe_stats = dc.make_deferred_state_estimator(
        raw_lookup, action_candidates, n_actions=n_actions
    )
    arm_sys = le.LiveSystem(
        navigator=base_system.navigator,
        missing_state=base_system.missing_state,
        local_familiar=hl_guard,  # type: ignore[arg-type]
        local_vocab=vocab,
        estimate_local=estimate_local,
        perm=base_system.perm,
        renderer=base_system.renderer,
    )
    return arm_sys, hl_guard, probe_stats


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


def run_hub_leaf_arm(
    base_system: le.LiveSystem,
    training: list[list[str]],
    fact_map: dict[tuple[int, str], str],
    inverse_map: dict[int, int | None],
    action_candidates: dict[int, frozenset[int]],
    aux_maps: dict[int, np.ndarray],
    topology: tuple[int, int, int, int],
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

    def _accum(raw: Any, guard: HubLeafGuardLookup, stats: dict[str, int]) -> None:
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
        pair_idx: int,
        t_idx: int,
        src: int,
        dst: int,
        swapped_role: int | None,
    ) -> None:
        nonlocal qid
        triple = training[t_idx]
        ex_idx = (
            (t_idx + 1) % n_triples
            if swapped_role is None
            else (2 * pair_idx + 2) % n_triples
        )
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
        cases.append([qid, pair_idx, t_idx, src, dst, r_code, cat, outcome, len(segs), bad_facts])
        qid += 1

    # 1. Clean control: 40 * 6 = 240
    clean_raw = lc.CountingLocalLookup(base_system.local_familiar)
    clean_sys, clean_guard, clean_stats = make_hub_leaf_system(
        base_system, clean_raw, inverse_map, action_candidates, aux_maps, topology
    )
    for t_idx in range(n_triples):
        for src, dst in PAIRS_6:
            _run_one(clean_sys, -1, t_idx, src, dst, swapped_role=None)
    _accum(clean_raw, clean_guard, clean_stats)

    # 2. Disjoint pairs (2k, 2k+1), k=0..19; swap capital (1) or demonym (2)
    for pair_idx in range(n_triples // 2):
        idx_a = 2 * pair_idx
        idx_b = 2 * pair_idx + 1
        for swapped_role in (1, 2):
            swaps = tc.build_swap_map(
                base_system.local_familiar,
                n_actions,
                training[idx_a],
                training[idx_b],
                swapped_role,
            )
            raw = tc.SwappedLocalLookup(base_system.local_familiar, swaps)
            arm_sys, guard, stats = make_hub_leaf_system(
                base_system, raw, inverse_map, action_candidates, aux_maps, topology
            )
            for t_idx in (idx_a, idx_b):
                for src, dst in PAIRS_6:
                    _run_one(arm_sys, pair_idx, t_idx, src, dst, swapped_role=swapped_role)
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


def compute_diagnostic(
    training: list[list[str]],
    base_familiar: nav.Familiar,
    aux_maps: dict[int, np.ndarray],
    topology: tuple[int, int, int, int],
    *,
    hub_width: int = HUB_WIDTH,
    leaf_width: int = LEAF_WIDTH,
    threshold: float = AUX_COSINE_THRESHOLD,
) -> dict[str, Any]:
    """Post-freeze diagnostic: acceptance on all 80 true and 3120 wrong same-role destinations."""
    h2l_a, h2l_b, _l2h_a, _l2h_b = topology
    true_total = 0
    true_accept = 0
    wrong_total = 0
    wrong_accept = 0
    max_wrong_cos = -1.0
    false_accept_examples: list[dict[str, Any]] = []

    for act in (h2l_a, h2l_b):
        w_mat = aux_maps[act]
        hubs = [t[0] for t in training]
        leaves = [base_familiar.lookup(act, h) for h in hubs]
        if any(lf is None for lf in leaves):
            raise ValueError(f"Missing leaf for action {act}")
        leaf_strs = [str(lf) for lf in leaves]
        for i, hub_word in enumerate(hubs):
            pred = nav.name_code(hub_word, width=hub_width) @ w_mat
            for j, cand_leaf in enumerate(leaf_strs):
                cos = _normalized_cosine(pred, nav.name_code(cand_leaf, width=leaf_width))
                accepted = cos >= threshold
                if i == j:
                    true_total += 1
                    if accepted:
                        true_accept += 1
                else:
                    wrong_total += 1
                    if cos > max_wrong_cos:
                        max_wrong_cos = cos
                    if accepted:
                        wrong_accept += 1
                        if len(false_accept_examples) < 20:
                            false_accept_examples.append(
                                {
                                    "action": act,
                                    "hub": hub_word,
                                    "true_leaf": leaf_strs[i],
                                    "cand_leaf": cand_leaf,
                                    "cosine": round(cos, 6),
                                }
                            )

    return {
        "true_total": true_total,
        "true_accept": true_accept,
        "wrong_total": wrong_total,
        "wrong_accept": wrong_accept,
        "max_wrong_cosine": round(max_wrong_cos, 6),
        "false_accept_examples": false_accept_examples,
    }


def paired_comparison(
    hub_leaf: dict[str, Any],
    j88_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare hub_leaf outcomes against saved J88 both arms by case identity."""
    hl_by_id = {tuple(row[1:6]): row[7] for row in hub_leaf["cases"]}
    out: dict[str, Any] = {}
    for arm_key in ("control_j87", "triangle_j88"):
        arm_by_id = {tuple(row[1:6]): row[7] for row in j88_report[arm_key]["cases"]}
        if set(hl_by_id.keys()) != set(arm_by_id.keys()):
            raise ValueError(f"Case identity mismatch vs {arm_key}")
        transitions: dict[str, int] = {}
        for ident, other_out in arm_by_id.items():
            hl_out = hl_by_id[ident]
            key = f"{other_out}_to_{hl_out}"
            transitions[key] = transitions.get(key, 0) + 1
        out[arm_key] = {
            "matched_cases": len(hl_by_id),
            "transitions": dict(sorted(transitions.items())),
        }
    return out


def check_gates(primary: dict[str, Any], extra_param_bytes: int) -> dict[str, bool]:
    clean = primary["summary"]["clean"]
    affected = primary["summary"]["affected"]
    unaffected = primary["summary"]["unaffected"]
    gates = {
        "clean_240_exact": (
            clean["total"] == 240
            and clean["correct"] == 240
            and clean["abstain"] == 0
            and clean["wrong"] == 0
        ),
        "affected_all_abstain": (
            affected["total"] == 320
            and affected["abstain"] == 320
            and affected["wrong"] == 0
        ),
        "unaffected_ge_144": (
            unaffected["total"] == 160 and unaffected["correct"] >= UNAFFECTED_MIN_CORRECT
        ),
        "zero_wrong_finals": primary["total_wrong"] == 0,
        "zero_incorrect_emitted_facts": primary["incorrect_emitted_facts"] == 0,
        "visual_coverage_complete": bool(primary["visual_ids_match_text_ids"]),
        "aux_bytes_le_8192": extra_param_bytes <= MAX_AUX_BYTES,
    }
    gates["passed"] = all(gates.values())
    return gates


def run() -> dict[str, Any]:
    j88_report = json.loads(J88_JSON_PATH.read_text())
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
    aux_maps, topology, extra_param_bytes = fit_hub_leaf_maps(
        training,
        system.local_familiar,
        action_candidates,
        inverse_map,
        hub_width=HUB_WIDTH,
        leaf_width=LEAF_WIDTH,
        ridge=AUX_RIDGE,
    )

    hub_leaf_j89 = run_hub_leaf_arm(
        system, training, fact_map, inverse_map, action_candidates, aux_maps, topology
    )
    gates = check_gates(hub_leaf_j89, extra_param_bytes)
    paired = paired_comparison(hub_leaf_j89, j88_report)
    diagnostic = compute_diagnostic(
        training,
        system.local_familiar,
        aux_maps,
        topology,
        hub_width=HUB_WIDTH,
        leaf_width=LEAF_WIDTH,
        threshold=AUX_COSINE_THRESHOLD,
    )

    return {
        "experiment": "J89-hub-leaf-check",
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
            "unaffected_min_correct": UNAFFECTED_MIN_CORRECT,
            "extra_param_bytes": extra_param_bytes,
            "max_aux_bytes": MAX_AUX_BYTES,
            "teacher": False,
            "external_store": False,
            "device_kind": jax.devices()[0].device_kind,
        },
        "hub_leaf_j89": hub_leaf_j89,
        "paired_vs_j88": paired,
        "diagnostic": diagnostic,
        "gates": gates,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    cfg = report["config"]
    hl = report["hub_leaf_j89"]
    g = report["gates"]
    diag = report["diagnostic"]
    paired = report["paired_vs_j88"]
    lines = [
        "# Hub-to-leaf check: compact per-relation maps for swap localization (J89)",
        "",
        f"J25 system fitted once (`nav_seed={cfg['nav_seed']}`, `visual_seed={cfg['visual_seed']}`, `depth={cfg['depth']}`),",
        "teacher off, external store off.",
        f"Two float32 JAX ridge maps (`{cfg['hub_width']} -> {cfg['leaf_width']}`, `ridge={cfg['aux_ridge']}`, `cosine >= {cfg['aux_cosine_threshold']}`, `extra_param_bytes={cfg['extra_param_bytes']}`).",
        "",
        f"- **Device:** {cfg['device_kind']}",
        f"- **Primary gates passed:** `{g['passed']}`",
        "",
        "## Results",
        "",
        "| Category | Correct | Abstain | Wrong | Total | Incorrect facts | Raw calls (arm) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat in CATEGORIES:
        b = hl["summary"][cat]
        lines.append(
            f"| {cat} | {b['correct']} | {b['abstain']} | {b['wrong']} | {b['total']} | {b['incorrect_facts']} | {hl['raw_read_calls_incl_probes']} |"
        )
    lines.extend([
        "",
        "## Paired comparison vs saved J88",
        "",
        f"- `control_j87`: matched={paired['control_j87']['matched_cases']}, transitions={paired['control_j87']['transitions']}",
        f"- `triangle_j88`: matched={paired['triangle_j88']['matched_cases']}, transitions={paired['triangle_j88']['transitions']}",
        "",
        "## Gates",
        "",
        *[f"- `{k}`: `{v}`" for k, v in g.items()],
        "",
        "## Mandatory diagnostic (not a gate)",
        "",
        f"- True destinations accepted: `{diag['true_accept']}/{diag['true_total']}`",
        f"- Wrong same-role destinations accepted: `{diag['wrong_accept']}/{diag['wrong_total']}`",
        f"- Max wrong cosine: `{diag['max_wrong_cosine']}`",
        f"- False accept examples: `{len(diag['false_accept_examples'])}`",
        "",
        "## Assumptions and limitations",
        "",
        "- **Learned redundancy intact:** Both compact ridge maps are fit on clean data before corruption and assumed intact at inference.",
        "- **Memorization:** Each map memorizes the same 40 hub->leaf facts per relation; there is no generalization claim to unseen entities.",
        "- **Simulated post-fit errors:** Evaluates only coherent 4-slot bidirectional swaps applied after fitting.",
        "- **No safety guarantees:** Acceptance depends on cosine >= 0.75 over fixed 16-d hashed leaf codes; no general robustness or safety guarantee.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.hub_leaf_check",
        "JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_hub_leaf_check.py tests/test_triangle_check.py",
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
    hl = report["hub_leaf_j89"]
    d = report["diagnostic"]
    print(
        f"J89 passed={g['passed']} "
        f"clean={hl['summary']['clean']['correct']}/{hl['summary']['clean']['total']} "
        f"aff_abstain={hl['summary']['affected']['abstain']}/{hl['summary']['affected']['total']} "
        f"unaff={hl['summary']['unaffected']['correct']}/{hl['summary']['unaffected']['total']} "
        f"wrong={hl['total_wrong']} bytes={report['config']['extra_param_bytes']} "
        f"diag_true={d['true_accept']}/{d['true_total']} diag_wrong={d['wrong_accept']}/{d['wrong_total']} "
        f"max_wrong_cos={d['max_wrong_cosine']} raw={hl['raw_read_calls_incl_probes']}"
    )


if __name__ == "__main__":
    main()
