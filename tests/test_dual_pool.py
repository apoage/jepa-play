from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import dual_pool as d104
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
J102_JSON_PATH = ROOT / "notes/results/coherent-store.json"
J103_JSON_PATH = ROOT / "notes/results/shrinking-pool.json"
J104_JSON_PATH = ROOT / "notes/results/dual-pool.json"


def test_synthetic_disagreement_vetoes_false_match() -> None:
    """Alternate view disagreeing with first view vetoes a false mutual top-1 match."""
    inverse_map = {1: 2, 2: 1}
    decisions = [
        {"pair": ["S0", "D0"], "action": 1},
        {"pair": ["S1", "D1"], "action": 1},
        {"pair": ["S2", "D2"], "action": 1},
    ]
    # First view: after deleting link 0, (S1, D2) becomes a false mutual top-1 match.
    first_by_key = {
        nav.key("S0"): np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        nav.key("D0"): np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        nav.key("S1"): np.array([0.95, 0.3122498999199199, 0.0, 0.0], dtype=np.float64),
        nav.key("D2"): np.array([0.95, 0.0, 0.3122498999199199, 0.0], dtype=np.float64),
        nav.key("S2"): np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        nav.key("D1"): np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
    }
    # Alternate view: clean diagonal identity vectors -> rejects (S1, D2).
    alt_by_key = {
        nav.key("S0"): np.array([1.0, 0.0, 0.0], dtype=np.float64),
        nav.key("D0"): np.array([1.0, 0.0, 0.0], dtype=np.float64),
        nav.key("S1"): np.array([0.0, 1.0, 0.0], dtype=np.float64),
        nav.key("D1"): np.array([0.0, 1.0, 0.0], dtype=np.float64),
        nav.key("S2"): np.array([0.0, 0.0, 1.0], dtype=np.float64),
        nav.key("D2"): np.array([0.0, 0.0, 1.0], dtype=np.float64),
    }
    suite = d104.evaluate_dual_pool_suite(
        decisions, inverse_map, [1], first_by_key, {}, alt_by_key, {}
    )
    del0 = suite["deletions"][0]
    assert [1, 2] in del0["first_false_ids"]
    assert [1, 2] not in del0["alt_false_ids"]
    assert [1, 2] not in del0["primary_false_ids"]
    assert suite["summary"]["primary_false_retained"] == 0
    assert suite["summary"]["first_false_retained"] >= 1


def test_synthetic_ties_abstain() -> None:
    inverse_map = {1: 2, 2: 1}
    decisions = [
        {"pair": ["S0", "D0"], "action": 1},
        {"pair": ["S1", "D1"], "action": 1},
        {"pair": ["S2", "D2"], "action": 1},
    ]
    vec = np.array([1.0, 0.0], dtype=np.float64)
    by_key = {nav.key(name): vec for name in ("S0", "D0", "S1", "D1", "S2", "D2")}
    suite = d104.evaluate_dual_pool_suite(
        decisions, inverse_map, [1], by_key, {}, by_key, {}
    )
    assert suite["summary"]["first_clean_retained"] == 0
    assert suite["summary"]["first_false_retained"] == 0
    assert suite["summary"]["alt_clean_retained"] == 0
    assert suite["summary"]["alt_false_retained"] == 0
    assert suite["summary"]["primary_clean_retained"] == 0
    assert suite["summary"]["primary_false_retained"] == 0
    assert suite["summary"]["all_order_invariant"] is True


def test_synthetic_isolation_across_actions() -> None:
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
    suite = d104.evaluate_dual_pool_suite(
        decisions, inverse_map, [1, 3], by_key, {}, by_key, {}
    )
    assert suite["by_action"]["1"]["primary_false_retained"] >= 1
    assert suite["by_action"]["3"]["primary_false_retained"] == 0
    assert suite["by_action"]["3"]["primary_clean_retained"] == 2


def test_reconstruct_saved_j104_from_j102_j103_without_data() -> None:
    raw = J104_JSON_PATH.read_text(encoding="utf-8")
    assert len(raw.encode("utf-8")) < d104.MAX_JSON_BYTES
    assert "/home/" not in raw
    assert "/run/" not in raw

    j104 = json.loads(raw)
    j103 = json.loads(J103_JSON_PATH.read_text(encoding="utf-8"))
    j102 = json.loads(J102_JSON_PATH.read_text(encoding="utf-8"))

    links = j102["clean_links"]
    assert len(links) == 83
    assert len(j103["deletions"]) == 83
    assert len(j104["deletions"]) == 83

    def strict_best(vals: np.ndarray) -> int | None:
        assert np.isfinite(vals).all()
        mx = float(vals.max())
        hits = np.flatnonzero(vals == mx)
        return int(hits[0]) if len(hits) == 1 else None

    def load_mats(coh_dict: dict) -> dict[int, tuple[list[str], list[str], np.ndarray, dict[str, int], dict[str, int]]]:
        out = {}
        for a_str, c in coh_dict.items():
            a = int(a_str)
            srcs = c["sources"]
            dsts = c["dests"]
            mat = np.asarray(c["sim_matrix"], dtype=np.float64)
            out[a] = (
                srcs,
                dsts,
                mat,
                {k: i for i, k in enumerate(srcs)},
                {k: i for i, k in enumerate(dsts)},
            )
        return out

    def mutual_on_surv(
        mats: dict[int, tuple[list[str], list[str], np.ndarray, dict[str, int], dict[str, int]]],
        a: int,
        surv_srcs: list[str],
        surv_dsts: list[str],
    ) -> set[tuple[str, str]]:
        _srcs, _dsts, mat, src_idx, dst_idx = mats[a]
        sub = mat[np.ix_([src_idx[k] for k in surv_srcs], [dst_idx[k] for k in surv_dsts])]
        fwd = [strict_best(sub[i, :]) for i in range(len(surv_srcs))]
        bwd = [strict_best(sub[:, j]) for j in range(len(surv_dsts))]
        mut: set[tuple[str, str]] = set()
        for i, sk in enumerate(surv_srcs):
            jb = fwd[i]
            if jb is not None and bwd[jb] == i:
                mut.add((sk, surv_dsts[jb]))
        return mut

    first_mats = load_mats(j102["coherence"])
    alt_mats = load_mats(j104["alt_coherence"])

    tot_clean_opp = 0
    tot_false_opp = 0
    tot_first_clean = 0
    tot_first_false = 0
    tot_alt_clean = 0
    tot_alt_false = 0
    tot_pri_clean = 0
    tot_pri_false = 0

    for del_id, rec in enumerate(j104["deletions"]):
        ref = j103["deletions"][del_id]
        assert rec["deleted_id"] == del_id
        a = int(links[del_id]["action"])
        assert rec["action"] == a == int(ref["action"])

        surv = [l for l in links if l["action"] == a and l["id"] != del_id]
        surv_srcs = sorted({nav.key(l["pair"][0]) for l in surv})
        surv_dsts = sorted({nav.key(l["pair"][1]) for l in surv})

        first_mut = mutual_on_surv(first_mats, a, surv_srcs, surv_dsts)
        alt_mut = mutual_on_surv(alt_mats, a, surv_srcs, surv_dsts)
        pri_mut = first_mut & alt_mut

        f_clean, a_clean, p_clean = [], [], []
        f_false, a_false, p_false = [], [], []
        for li in surv:
            sk = nav.key(li["pair"][0])
            dk = nav.key(li["pair"][1])
            if (sk, dk) in first_mut:
                f_clean.append(li["id"])
            if (sk, dk) in alt_mut:
                a_clean.append(li["id"])
            if (sk, dk) in pri_mut:
                p_clean.append(li["id"])
            for lj in surv:
                if li["id"] == lj["id"]:
                    continue
                djk = nav.key(lj["pair"][1])
                if (sk, djk) in first_mut:
                    f_false.append([li["id"], lj["id"]])
                if (sk, djk) in alt_mut:
                    a_false.append([li["id"], lj["id"]])
                if (sk, djk) in pri_mut:
                    p_false.append([li["id"], lj["id"]])

        assert rec["clean_opportunities"] == len(surv)
        assert rec["false_opportunities"] == len(surv) * (len(surv) - 1)
        assert rec["first_clean_ids"] == f_clean == ref["primary_clean_ids"]
        assert rec["first_false_ids"] == f_false == ref["primary_false_ids"]
        assert rec["alt_clean_ids"] == a_clean
        assert rec["alt_false_ids"] == a_false
        assert rec["primary_clean_ids"] == p_clean
        assert rec["primary_false_ids"] == p_false
        assert rec["order_invariant"] is True

        tot_clean_opp += len(surv)
        tot_false_opp += len(surv) * (len(surv) - 1)
        tot_first_clean += len(f_clean)
        tot_first_false += len(f_false)
        tot_alt_clean += len(a_clean)
        tot_alt_false += len(a_false)
        tot_pri_clean += len(p_clean)
        tot_pri_false += len(p_false)

    s = j104["summary"]
    assert s["deletions"] == 83
    assert s["clean_opportunities"] == tot_clean_opp == 3374
    assert s["false_opportunities"] == tot_false_opp == 134298
    assert s["first_clean_retained"] == tot_first_clean
    assert s["first_false_retained"] == tot_first_false
    assert s["alt_clean_retained"] == tot_alt_clean
    assert s["alt_false_retained"] == tot_alt_false
    assert s["primary_clean_retained"] == tot_pri_clean
    assert s["primary_false_retained"] == tot_pri_false
    assert s["all_order_invariant"] is True
    assert s["full_static_coverage"] is True
    assert s["first_matches_j103_baseline"] is True

    g = j104["gates"]
    expected_gates = {
        "primary_zero_false_retained": tot_pri_false == 0 and tot_false_opp == 134298,
        "primary_clean_retained_ge_2400": tot_pri_clean >= 2400 and tot_clean_opp == 3374,
        "order_invariant": True,
        "full_static_coverage": True,
        "first_view_reproduces_j103": True,
    }
    expected_gates["passed"] = all(expected_gates.values())
    assert g == expected_gates
