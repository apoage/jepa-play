"""Unit tests for J47 long paths (no scored fits or model loads)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import long_paths as j47


def test_mask_to_truth_and_balanced_counts():
    for L, expected_per_class, expected_total in ((5, 30, 90), (8, 254, 762)):
        masks = j47.enumerate_masks_balanced(L)
        assert len(masks) == expected_total
        assert set(masks) == set(range(1 << L))
        counts = {0: 0, 1: 0, 2: 0}
        for m in masks:
            counts[j47.mask_to_truth(m, L)] += 1
        assert counts == {0: expected_per_class, 1: expected_per_class, 2: expected_per_class}


def test_generate_instances_integrity_and_reproducibility():
    inst_a = j47.generate_instances(seed=3, length=5)
    inst_b = j47.generate_instances(seed=3, length=5)
    assert len(inst_a) == 90
    assert [x["clauses"] for x in inst_a] == [x["clauses"] for x in inst_b]
    assert [x["question"] for x in inst_a] == [x["question"] for x in inst_b]
    integrity = j47.check_instances_integrity(inst_a, 5)
    assert integrity["distinct_names_ok"]
    assert integrity["all_masks_present"]
    assert integrity["balanced_counts_ok"]
    assert integrity["distinct_masks"] == 32
    assert integrity["class_counts"] == {"left": 30, "right": 30, "cannot tell": 30}


def test_compute_metrics_and_gates_pass_and_fail():
    # Build 30 records (10 per class) where primary gets 90% per class,
    # controls get 60%, j45 gets 80%.
    records = []
    for c in (0, 1, 2):
        for i in range(10):
            records.append({
                "idx": c * 10 + i,
                "mask": c,
                "truth": c,
                "primary": c if i < 9 else (c + 1) % 3,
                "j45_primary": c if i < 8 else (c + 1) % 3,
                "two_step": c if i < 6 else (c + 1) % 3,
                "transposed": c if i < 6 else (c + 1) % 3,
                "bfs": c,
                "stable_gold": c,
            })
    m = j47.compute_metrics(records, {"correct": 30, "total": 30, "acc": 1.0, "ties": 0}, leakage_passed=True)
    assert m["gate"]["passed"] is True
    assert m["gate"]["strong_gain_over_j45_ge_5pp"] is True
    assert m["paired_primary_minus"]["j45_primary"]["net"] == 3

    # Failing leakage must fail the primary gate.
    m_leak = j47.compute_metrics(records, {"correct": 30, "total": 30, "acc": 1.0, "ties": 0}, leakage_passed=False)
    assert m_leak["gate"]["passed"] is False


def test_surface_path_and_saved_gates():
    import json
    from collections import Counter

    report = json.loads(j47.RESULT_JSON.read_text())
    passes, stronger = [], []
    assert set(report["seeds"]) == {"3", "4"}
    for seed, result in report["seeds"].items():
        leak = result["leakage"]
        assert leak["passed"] and not any(leak[k] for k in (
            "full_length_matches_in_train", "unknown_tokens_atomic", "truncated_atomic"))
        for length in (5, 8):
            full = 2 ** length - 1
            rows = result["records"][str(length)]
            m = result["by_length"][str(length)]
            assert Counter(r["mask"] for r in rows) == {
                k: full - 1 if k in (0, full) else 1 for k in range(full + 1)}
            for q, r in zip(j47.generate_instances(int(seed), length), rows, strict=True):
                # Walk the undirected surface graph, reading directions from text alone.
                x, y = j47.j44.parse_surface_question(q["question"])
                links = {}
                for clause in q["clauses"]:
                    _, a, _, direction, _, _, b = clause.split()
                    links.setdefault(a, []).append((b, direction == "right"))
                    links.setdefault(b, []).append((a, direction == "left"))
                seen, mask = set(), 0
                for i in range(length):
                    seen.add(x)
                    (x, reverse), = [edge for edge in links[x] if edge[0] not in seen]
                    mask |= int(reverse) << i
                assert x == y and len(seen) == length and y not in seen
                assert mask == r["mask"] == q["mask"]
                assert r["truth"] == (0 if mask == 0 else 1 if mask == full else 2)
            counts = {}
            for arm in ("primary", "j45_primary", "two_step", "transposed", "bfs", "stable_gold"):
                counts[arm] = sum(r[arm] == r["truth"] for r in rows)
                assert counts[arm] == m["methods"][arm]["correct"]
                if arm != "primary":
                    paired = m["paired_primary_minus"][arm]
                    assert paired["wins"] == sum(r["primary"] == r["truth"] != r[arm] for r in rows)
                    assert paired["losses"] == sum(r["primary"] != r["truth"] == r[arm] for r in rows)
            per_class = [sum(r["primary"] == r["truth"] == c for r in rows) for c in range(3)]
            ok = (min(per_class) * 10 >= 9 * (full - 1)
                  and 5 * (counts["primary"] - max(counts["two_step"], counts["transposed"])) >= len(rows))
            gain = 20 * (counts["primary"] - counts["j45_primary"]) >= len(rows)
            assert m["gate"]["passed"] == ok
            assert m["gate"]["strong_gain_over_j45_ge_5pp"] == gain
            passes.append(ok)
            stronger.append(gain)
    assert report["overall_passed"] == all(passes)
    assert report["strong_gain_over_j45_all"] == all(stronger)
