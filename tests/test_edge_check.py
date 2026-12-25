import inspect
import json
from pathlib import Path

import numpy as np

from experiments import edge_check
from jepa_play import navigator as nav
from tools.ro02_probe.fresh import FRESH

ROOT = Path(__file__).resolve().parents[1]


def _ortho_table():
    return {
        "Alpha": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "Beta": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "Alphan": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "Betan": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    }


def test_unique_names_and_populations():
    facts = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    test = [row.split()[:3] for row in FRESH]
    assert len(facts) == 55
    assert len(test) == 55
    assert len({nav.key(r[0]) for r in facts}) == 55
    assert len({nav.key(r[1]) for r in facts}) == 55
    assert len({nav.key(r[2]) for r in facts}) == 55
    assert sorted(r[0] for r in facts) == sorted(r[0] for r in test)


def test_leak_check_signature_and_source():
    import ast

    sig = inspect.signature(edge_check.CheckedMemory.__init__)
    assert list(sig.parameters.keys()) == ["self", "facts", "table"]
    tree = ast.parse(inspect.getsource(edge_check.CheckedMemory))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for forbidden in ("FRESH", "true_pairs", "changed_indices", "shift", "permutation"):
        assert forbidden not in names
        assert forbidden not in attrs


def test_order_invariance():
    table = _ortho_table()
    facts_a = [["Alpha", "ACap", "Alphan"], ["Beta", "BCap", "Betan"]]
    facts_b = list(reversed(facts_a))
    mem_a = edge_check.CheckedMemory(facts_a, table)
    mem_b = edge_check.CheckedMemory(facts_b, table)
    for action, entity in [(2, "Alpha"), (2, "Beta"), (3, "Alphan"), (3, "Betan")]:
        assert mem_a.lookup(action, entity) == mem_b.lookup(action, entity)
    assert mem_a.lookup(2, "Alpha") == "Alphan"
    assert mem_a.lookup(3, "Betan") == "Beta"


def test_tie_abstains():
    v = np.array([1.0, 0.0], dtype=np.float32)
    table = {"Alpha": v, "Beta": v, "Alphan": v, "Betan": v}
    facts = [["Alpha", "ACap", "Alphan"], ["Beta", "BCap", "Betan"]]
    mem = edge_check.CheckedMemory(facts, table)
    assert mem.lookup(2, "Alpha") is None
    assert mem.lookup(3, "Alphan") is None
    assert mem.flagged == 2


def test_missing_vector_abstains():
    table = _ortho_table()
    facts = [["Alpha", "ACap", "Alphan"], ["Gamma", "GCap", "Gamman"]]
    mem = edge_check.CheckedMemory(facts, table)
    assert mem.lookup(2, "Gamma") is None
    assert mem.lookup(3, "Gamman") is None
    assert mem.lookup(2, "Alpha") == "Alphan"


def test_contradictory_facts_abstain():
    table = _ortho_table()
    facts = [
        ["Alpha", "ACap", "Alphan"],
        ["Alpha", "ACap", "Betan"],
        ["Beta", "BCap", "Betan"],
    ]
    mem = edge_check.CheckedMemory(facts, table)
    assert mem.lookup(2, "Alpha") is None
    assert mem.lookup(3, "Betan") is None


def test_reverse_rejection_consistency():
    table = _ortho_table()
    swapped = [["Alpha", "ACap", "Betan"], ["Beta", "BCap", "Alphan"]]
    mem = edge_check.CheckedMemory(swapped, table)
    assert mem.lookup(2, "Alpha") is None
    assert mem.lookup(3, "Betan") is None
    assert mem.lookup(2, "Beta") is None
    assert mem.lookup(3, "Alphan") is None


def test_reconstruct_counts_and_gates_from_json():
    report = json.loads((ROOT / "notes/results/edge-check.json").read_text())
    facts = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    test = {row.split()[0]: row.split()[:3] for row in FRESH}

    # No parameters or vector exports.
    for forbidden in ("codes", "maps", "weights", "vectors", "features"):
        assert forbidden not in report

    # Verify partial changed indices match seed 22 permutation.
    perm = np.random.default_rng(22).permutation(len(facts))
    expected_changed = {
        facts[int(perm[k])][0] for k in range(20)
    }

    for system in ("plain", "abstain_all", "primary"):
        for cond in ("clean", "rotated", "partial"):
            recs = report["records"][system][cond]
            assert len(recs) == 110
            correct = abstain = silent_wrong = 0
            for r in recs:
                row = test[r["country"]]
                expected_truth = row[2] if r["direction"] == "capital->adjective" else row[1]
                assert r["truth"] == expected_truth
                if cond == "clean":
                    assert r["changed"] is False
                elif cond == "rotated":
                    assert r["changed"] is True
                else:
                    assert r["changed"] == (r["country"] in expected_changed)

                ans = r["answer"]
                if ans is None:
                    assert r["outcome"] == "abstain"
                    abstain += 1
                elif nav.key(ans) == nav.key(expected_truth):
                    assert r["outcome"] == "correct"
                    correct += 1
                else:
                    assert r["outcome"] == "silent_wrong"
                    silent_wrong += 1

            summary = report["summaries"][system][cond]
            assert summary["total"] == 110
            assert summary["correct"] == correct
            assert summary["abstain"] == abstain
            assert summary["silent_wrong"] == silent_wrong

    gates = report["gates"]
    assert gates["passed"] is True
    for k, v in gates.items():
        assert v is True, f"gate failed: {k}"
