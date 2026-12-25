from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import shrinking_pool as s103
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
J102_JSON_PATH = ROOT / "notes/results/coherent-store.json"
J103_JSON_PATH = ROOT / "notes/results/shrinking-pool.json"


def test_synthetic_orphan_promotion() -> None:
    """Deleting a link can promote a surviving off-diagonal pair to mutual strict top-1."""
    inverse_map = {1: 2, 2: 1}
    # Link 0 (S0->D0) blocks S1->D2 and S2->D1? Construct explicitly:
    # S0 ~ D0 (1.0), S0 ~ D1 (0.9), S1 ~ D0 (0.9), S1 ~ D1 (0.8), S2 ~ D2 (1.0).
    # Wait: in full pool, S1's best is D0, D1's best is S0.
    # Delete link 0 (S0->D0): surviving are S1->D1, S2->D2.
    # Better: use 3 links so off-diagonal (S1, D2) becomes mutual top-1 after deleting (S0, D0):
    # S1 prefers D0 (0.95) > D2 (0.80) > D1 (0.10)
    # D2 prefers S0 (0.95) > S1 (0.80) > S2 (0.10)
    # In full pool, (S1, D2) is NOT mutual top-1 because S0 and D0 beat each other.
    # After deleting link 0 (S0->D0), S1's best is D2 and D2's best is S1 -> FALSE MATCH!
    decisions = [
        {"pair": ["S0", "D0"], "action": 1},
        {"pair": ["S1", "D1"], "action": 1},
        {"pair": ["S2", "D2"], "action": 1},
    ]
    by_key = {
        nav.key("S0"): np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        nav.key("D0"): np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        nav.key("S1"): np.array([0.95, 0.3122498999199199, 0.0, 0.0], dtype=np.float64),
        nav.key("D2"): np.array([0.95, 0.0, 0.3122498999199199, 0.0], dtype=np.float64),
        nav.key("S2"): np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        nav.key("D1"): np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
    }
    suite = s103.evaluate_shrinking_pool_suite(decisions, inverse_map, [1], by_key, {})
    del0 = suite["deletions"][0]
    assert del0["deleted_id"] == 0
    assert [1, 2] in del0["primary_false_ids"]
    assert [1, 2] not in del0["control_false_ids"]
    assert suite["gates"]["primary_zero_false_retained"] is False
    assert suite["gates"]["passed"] is False


def test_synthetic_ties_abstain() -> None:
    inverse_map = {1: 2, 2: 1}
    decisions = [
        {"pair": ["S0", "D0"], "action": 1},
        {"pair": ["S1", "D1"], "action": 1},
        {"pair": ["S2", "D2"], "action": 1},
    ]
    # All sources and dests identical -> exact ties everywhere after any deletion.
    vec = np.array([1.0, 0.0], dtype=np.float64)
    by_key = {
        nav.key(name): vec
        for name in ("S0", "D0", "S1", "D1", "S2", "D2")
    }
    suite = s103.evaluate_shrinking_pool_suite(decisions, inverse_map, [1], by_key, {})
    assert suite["summary"]["primary_clean_retained"] == 0
    assert suite["summary"]["primary_false_retained"] == 0
    assert suite["summary"]["control_clean_retained"] == 0
    assert suite["summary"]["control_false_retained"] == 0
    assert suite["summary"]["all_order_invariant"] is True
    assert suite["summary"]["explicit_swap_matches"] == 3


def test_synthetic_isolation_across_actions() -> None:
    """Deleting a link in action 1 does not alter action 3's pool."""
    inverse_map = {1: 2, 2: 1, 3: 4, 4: 3}
    decisions = [
        {"pair": ["A0", "B0"], "action": 1},
        {"pair": ["A1", "B1"], "action": 1},
        {"pair": ["A2", "B2"], "action": 1},
        {"pair": ["C0", "D0"], "action": 3},
        {"pair": ["C1", "D1"], "action": 3},
    ]
    by_key = {
        nav.key("A0"): np.array([1.0, 0.0, 0.0], dtype=np.float64),
        nav.key("B0"): np.array([1.0, 0.0, 0.0], dtype=np.float64),
        nav.key("A1"): np.array([0.8, 0.6, 0.0], dtype=np.float64),
        nav.key("B2"): np.array([0.8, 0.6, 0.0], dtype=np.float64),
        nav.key("A2"): np.array([0.0, 0.0, 1.0], dtype=np.float64),
        nav.key("B1"): np.array([0.0, 0.0, 1.0], dtype=np.float64),
        nav.key("C0"): np.array([1.0, 0.0, 0.0], dtype=np.float64),
        nav.key("D0"): np.array([1.0, 0.0, 0.0], dtype=np.float64),
        nav.key("C1"): np.array([0.0, 1.0, 0.0], dtype=np.float64),
        nav.key("D1"): np.array([0.0, 1.0, 0.0], dtype=np.float64),
    }
    suite = s103.evaluate_shrinking_pool_suite(decisions, inverse_map, [1, 3], by_key, {})
    assert suite["by_action"]["1"]["primary_false_retained"] >= 1
    assert suite["by_action"]["3"]["primary_false_retained"] == 0
    assert suite["by_action"]["3"]["primary_clean_retained"] == 2


def test_reconstruct_saved_j103_from_j102_without_data() -> None:
    raw = J103_JSON_PATH.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) < s103.MAX_JSON_BYTES
    assert "/home/" not in raw
    assert "/run/" not in raw

    j103 = json.loads(raw)
    j102 = json.loads(J102_JSON_PATH.read_text(encoding="utf-8"))

    links = j102["clean_links"]
    assert len(links) == 83
    assert len(j103["deletions"]) == 83

    def strict_best(vals: np.ndarray) -> int | None:
        assert np.isfinite(vals).all()
        mx = float(vals.max())
        hits = np.flatnonzero(vals == mx)
        return int(hits[0]) if len(hits) == 1 else None

    # Precompute full-pool mutual top-1 sets from J102 saved sim_matrix.
    full_mut: dict[int, set[tuple[str, str]]] = {}
    action_mats: dict[int, tuple[list[str], list[str], np.ndarray, dict[str, int], dict[str, int]]] = {}
    for a_str, c in j102["coherence"].items():
        a = int(a_str)
        srcs = c["sources"]
        dsts = c["dests"]
        mat = np.asarray(c["sim_matrix"], dtype=np.float64)
        src_idx = {k: idx for idx, k in enumerate(srcs)}
        dst_idx = {k: idx for idx, k in enumerate(dsts)}
        action_mats[a] = (srcs, dsts, mat, src_idx, dst_idx)

        fwd = [strict_best(mat[i, :]) for i in range(len(srcs))]
        bwd = [strict_best(mat[:, j]) for j in range(len(dsts))]
        s: set[tuple[str, str]] = set()
        for i, sk in enumerate(srcs):
            jb = fwd[i]
            if jb is not None and bwd[jb] == i:
                s.add((sk, dsts[jb]))
        full_mut[a] = s

    tot_clean_opp = 0
    tot_false_opp = 0
    tot_pri_clean = 0
    tot_pri_false = 0
    tot_ctrl_clean = 0
    tot_ctrl_false = 0
    tot_swaps_ok = 0

    for del_id, rec in enumerate(j103["deletions"]):
        assert rec["deleted_id"] == del_id
        a = int(links[del_id]["action"])
        assert rec["action"] == a
        surv = [l for l in links if l["action"] == a and l["id"] != del_id]
        srcs, dsts, mat, src_idx, dst_idx = action_mats[a]

        surv_srcs = sorted({nav.key(l["pair"][0]) for l in surv})
        surv_dsts = sorted({nav.key(l["pair"][1]) for l in surv})
        r_idx = [src_idx[k] for k in surv_srcs]
        c_idx = [dst_idx[k] for k in surv_dsts]
        sub = mat[np.ix_(r_idx, c_idx)]

        fwd = [strict_best(sub[i, :]) for i in range(len(surv_srcs))]
        bwd = [strict_best(sub[:, j]) for j in range(len(surv_dsts))]
        pri_mut: set[tuple[str, str]] = set()
        for i, sk in enumerate(surv_srcs):
            jb = fwd[i]
            if jb is not None and bwd[jb] == i:
                pri_mut.add((sk, surv_dsts[jb]))

        surv_src_set = set(surv_srcs)
        surv_dst_set = set(surv_dsts)
        ctrl_mut = {
            (sk, dk)
            for (sk, dk) in full_mut[a]
            if sk in surv_src_set and dk in surv_dst_set
        }

        pri_clean: list[int] = []
        ctrl_clean: list[int] = []
        pri_false: list[list[int]] = []
        ctrl_false: list[list[int]] = []
        for li in surv:
            sk = nav.key(li["pair"][0])
            dk = nav.key(li["pair"][1])
            if (sk, dk) in pri_mut:
                pri_clean.append(li["id"])
            if (sk, dk) in ctrl_mut:
                ctrl_clean.append(li["id"])
            for lj in surv:
                if li["id"] == lj["id"]:
                    continue
                djk = nav.key(lj["pair"][1])
                if (sk, djk) in pri_mut:
                    pri_false.append([li["id"], lj["id"]])
                if (sk, djk) in ctrl_mut:
                    ctrl_false.append([li["id"], lj["id"]])

        assert rec["clean_opportunities"] == len(surv)
        assert rec["false_opportunities"] == len(surv) * (len(surv) - 1)
        assert rec["primary_clean_ids"] == pri_clean
        assert rec["primary_false_ids"] == pri_false
        assert rec["control_clean_ids"] == ctrl_clean
        assert rec["control_false_ids"] == ctrl_false
        assert rec["explicit_swap_match"] is True
        assert rec["order_invariant"] is True

        tot_clean_opp += len(surv)
        tot_false_opp += len(surv) * (len(surv) - 1)
        tot_pri_clean += len(pri_clean)
        tot_pri_false += len(pri_false)
        tot_ctrl_clean += len(ctrl_clean)
        tot_ctrl_false += len(ctrl_false)
        tot_swaps_ok += int(rec["explicit_swap_match"])

    s = j103["summary"]
    assert s["deletions"] == 83
    assert s["clean_opportunities"] == tot_clean_opp == 3374
    assert s["false_opportunities"] == tot_false_opp == 134298
    assert s["primary_clean_retained"] == tot_pri_clean
    assert s["primary_false_retained"] == tot_pri_false
    assert s["control_clean_retained"] == tot_ctrl_clean
    assert s["control_false_retained"] == tot_ctrl_false
    assert s["explicit_swap_checks"] == 83
    assert s["explicit_swap_matches"] == tot_swaps_ok == 83
    assert s["all_order_invariant"] is True

    g = j103["gates"]
    expected_gates = {
        "primary_zero_false_retained": tot_pri_false == 0 and tot_false_opp == 134298,
        "primary_clean_ge_control": tot_pri_clean >= tot_ctrl_clean,
        "control_zero_false_retained": tot_ctrl_false == 0,
        "all_explicit_swaps_match": tot_swaps_ok == 83,
        "order_invariant": True,
    }
    expected_gates["passed"] = all(expected_gates.values())
    assert g == expected_gates
