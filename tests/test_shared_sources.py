from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import shared_sources as s105
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
J102_JSON_PATH = ROOT / "notes/results/coherent-store.json"
J103_JSON_PATH = ROOT / "notes/results/shrinking-pool.json"
J105_JSON_PATH = ROOT / "notes/results/shared-sources.json"


def test_synthetic_cross_action_competition_blocks_false_match() -> None:
    """A surviving source in action 3 can outcompete a false reverse match in action 1."""
    inverse_map = {1: 2, 2: 1, 3: 4, 4: 3}
    # In action 1, deleting link 0 (S0->D0) would promote (S1, D2) to mutual
    # strict top-1 within action 1 alone. Action 3 holds X0, which is even
    # closer to D2 than S1 is, blocking the reverse match in primary.
    decisions = [
        {"pair": ["S0", "D0"], "action": 1},
        {"pair": ["S1", "D1"], "action": 1},
        {"pair": ["S2", "D2"], "action": 1},
        {"pair": ["X0", "Y0"], "action": 3},
    ]
    by_key = {
        nav.key("S0"): np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        nav.key("D0"): np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        nav.key("S1"): np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float64),
        nav.key("D2"): np.array([0.8, 0.0, 0.6, 0.0], dtype=np.float64),
        nav.key("S2"): np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        nav.key("D1"): np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        nav.key("X0"): np.array([0.9, 0.0, 0.4358898943540673, 0.0], dtype=np.float64),
        nav.key("Y0"): np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64),
    }
    suite = s105.evaluate_shared_sources_suite(decisions, inverse_map, [1, 3], by_key, {})
    del0 = suite["deletions"][0]
    assert del0["deleted_id"] == 0
    assert [1, 2] in del0["control_false_ids"]
    assert [1, 2] not in del0["primary_false_ids"]
    assert suite["summary"]["all_order_invariant"] is True
    assert suite["summary"]["full_static_coverage"] is True


def test_synthetic_ties_abstain() -> None:
    inverse_map = {1: 2, 2: 1, 3: 4, 4: 3}
    decisions = [
        {"pair": ["S0", "D0"], "action": 1},
        {"pair": ["S1", "D1"], "action": 1},
        {"pair": ["S2", "D2"], "action": 1},
        {"pair": ["X0", "Y0"], "action": 3},
        {"pair": ["X1", "Y1"], "action": 3},
        {"pair": ["X2", "Y2"], "action": 3},
    ]
    vec = np.array([1.0, 0.0], dtype=np.float64)
    by_key = {
        nav.key(name): vec
        for name in ("S0", "D0", "S1", "D1", "S2", "D2", "X0", "Y0", "X1", "Y1", "X2", "Y2")
    }
    suite = s105.evaluate_shared_sources_suite(decisions, inverse_map, [1, 3], by_key, {})
    assert suite["summary"]["primary_clean_retained"] == 0
    assert suite["summary"]["primary_false_retained"] == 0
    assert suite["summary"]["control_clean_retained"] == 0
    assert suite["summary"]["control_false_retained"] == 0
    assert suite["summary"]["all_order_invariant"] is True
    assert suite["summary"]["full_static_coverage"] is True


def test_synthetic_isolation_across_actions() -> None:
    """Deleting a link in action 1 does not alter action 3's orthogonal links."""
    inverse_map = {1: 2, 2: 1, 3: 4, 4: 3}
    decisions = [
        {"pair": ["A0", "B0"], "action": 1},
        {"pair": ["A1", "B1"], "action": 1},
        {"pair": ["A2", "B2"], "action": 1},
        {"pair": ["C0", "D0"], "action": 3},
        {"pair": ["C1", "D1"], "action": 3},
    ]
    by_key = {
        nav.key("A0"): np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        nav.key("B0"): np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        nav.key("A1"): np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float64),
        nav.key("B2"): np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float64),
        nav.key("A2"): np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64),
        nav.key("B1"): np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64),
        nav.key("C0"): np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        nav.key("D0"): np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        nav.key("C1"): np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        nav.key("D1"): np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64),
    }
    suite = s105.evaluate_shared_sources_suite(decisions, inverse_map, [1, 3], by_key, {})
    assert suite["by_action"]["1"]["control_false_retained"] >= 1
    assert suite["by_action"]["3"]["primary_false_retained"] == 0
    assert suite["by_action"]["3"]["control_false_retained"] == 0


def test_reconstruct_saved_j105_from_audit_matrices_and_j103_without_data() -> None:
    raw = J105_JSON_PATH.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) < s105.MAX_JSON_BYTES
    assert "/home/" not in raw
    assert "/run/" not in raw

    j105 = json.loads(raw)
    j103 = json.loads(J103_JSON_PATH.read_text(encoding="utf-8"))
    j102 = json.loads(J102_JSON_PATH.read_text(encoding="utf-8"))

    links = j102["clean_links"]
    assert len(links) == 83
    assert len(j105["deletions"]) == 83
    assert len(j103["deletions"]) == 83

    def strict_best(vals: np.ndarray) -> int | None:
        assert np.isfinite(vals).all()
        mx = float(vals.max())
        hits = np.flatnonzero(vals == mx)
        return int(hits[0]) if len(hits) == 1 else None

    audit_mats: dict[int, tuple[list[str], list[str], np.ndarray, dict[str, int], dict[str, int]]] = {}
    for a_str, m in j105["audit_matrices"].items():
        a = int(a_str)
        srcs = m["shared_sources"]
        dsts = m["dests"]
        mat = np.asarray(m["sim_matrix"], dtype=np.float64)
        assert mat.shape == (len(srcs), len(dsts))
        audit_mats[a] = (
            srcs,
            dsts,
            mat,
            {k: idx for idx, k in enumerate(srcs)},
            {k: idx for idx, k in enumerate(dsts)},
        )

    tot_clean_opp = 0
    tot_false_opp = 0
    tot_pri_clean = 0
    tot_pri_false = 0
    tot_ctrl_clean = 0
    tot_ctrl_false = 0

    for del_id, (rec, j103_rec) in enumerate(zip(j105["deletions"], j103["deletions"])):
        assert rec["deleted_id"] == del_id
        assert rec["deleted_id"] == j103_rec["deleted_id"]
        a = int(links[del_id]["action"])
        assert rec["action"] == a
        assert rec["action"] == j103_rec["action"]

        surv_all = [l for l in links if l["id"] != del_id]
        surv_act = [l for l in surv_all if l["action"] == a]

        srcs, dsts, mat, src_idx, dst_idx = audit_mats[a]
        surv_shared_srcs = sorted({nav.key(l["pair"][0]) for l in surv_all})
        surv_act_srcs = sorted({nav.key(l["pair"][0]) for l in surv_act})
        surv_dsts = sorted({nav.key(l["pair"][1]) for l in surv_act})

        # Primary: shared sources x action dests
        r_shared = [src_idx[k] for k in surv_shared_srcs]
        c_dst = [dst_idx[k] for k in surv_dsts]
        sub_pri = mat[np.ix_(r_shared, c_dst)]
        bwd_pri = [strict_best(sub_pri[:, j]) for j in range(len(surv_dsts))]
        shared_pos = {k: idx for idx, k in enumerate(surv_shared_srcs)}

        pri_mut: set[tuple[str, str]] = set()
        for sk in surv_act_srcs:
            i_sh = shared_pos[sk]
            jb = strict_best(sub_pri[i_sh, :])
            if jb is not None and bwd_pri[jb] == i_sh:
                pri_mut.add((sk, surv_dsts[jb]))

        # Control: action sources x action dests
        r_act = [src_idx[k] for k in surv_act_srcs]
        sub_ctrl = mat[np.ix_(r_act, c_dst)]
        bwd_ctrl = [strict_best(sub_ctrl[:, j]) for j in range(len(surv_dsts))]
        ctrl_mut: set[tuple[str, str]] = set()
        for i, sk in enumerate(surv_act_srcs):
            jb = strict_best(sub_ctrl[i, :])
            if jb is not None and bwd_ctrl[jb] == i:
                ctrl_mut.add((sk, surv_dsts[jb]))

        pri_clean: list[int] = []
        ctrl_clean: list[int] = []
        pri_false: list[list[int]] = []
        ctrl_false: list[list[int]] = []
        for li in surv_act:
            sk = nav.key(li["pair"][0])
            dk = nav.key(li["pair"][1])
            if (sk, dk) in pri_mut:
                pri_clean.append(li["id"])
            if (sk, dk) in ctrl_mut:
                ctrl_clean.append(li["id"])
            for lj in surv_act:
                if li["id"] == lj["id"]:
                    continue
                djk = nav.key(lj["pair"][1])
                if (sk, djk) in pri_mut:
                    pri_false.append([li["id"], lj["id"]])
                if (sk, djk) in ctrl_mut:
                    ctrl_false.append([li["id"], lj["id"]])

        assert rec["clean_opportunities"] == len(surv_act)
        assert rec["false_opportunities"] == len(surv_act) * (len(surv_act) - 1)
        assert rec["primary_clean_ids"] == pri_clean
        assert rec["primary_false_ids"] == pri_false
        assert rec["control_clean_ids"] == ctrl_clean
        assert rec["control_false_ids"] == ctrl_false
        # Direct comparison to saved J103 IDs.
        assert rec["control_clean_ids"] == j103_rec["primary_clean_ids"]
        assert rec["control_false_ids"] == j103_rec["primary_false_ids"]
        assert rec["order_invariant"] is True

        tot_clean_opp += len(surv_act)
        tot_false_opp += len(surv_act) * (len(surv_act) - 1)
        tot_pri_clean += len(pri_clean)
        tot_pri_false += len(pri_false)
        tot_ctrl_clean += len(ctrl_clean)
        tot_ctrl_false += len(ctrl_false)

    s = j105["summary"]
    assert s["deletions"] == 83
    assert s["clean_opportunities"] == tot_clean_opp == 3374
    assert s["false_opportunities"] == tot_false_opp == 134298
    assert s["primary_clean_retained"] == tot_pri_clean
    assert s["primary_false_retained"] == tot_pri_false
    assert s["control_clean_retained"] == tot_ctrl_clean
    assert s["control_false_retained"] == tot_ctrl_false
    assert s["primary_clean_cost_vs_control"] == tot_ctrl_clean - tot_pri_clean
    assert s["all_order_invariant"] is True
    assert s["full_static_coverage"] is True

    g = j105["gates"]
    expected_gates = {
        "primary_zero_false_retained": tot_pri_false == 0 and tot_false_opp == 134298,
        "primary_clean_ge_2400": tot_pri_clean >= 2400 and tot_clean_opp == 3374,
        "order_invariant": True,
        "full_static_coverage": True,
        "j103_baseline_reproduced": True,
    }
    expected_gates["passed"] = all(expected_gates.values())
    assert g == expected_gates
