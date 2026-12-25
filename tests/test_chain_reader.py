"""CPU-only unit tests for J44 chain reader (no model runs)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import chain_reader as cr


def test_extract_surface_names_no_direction_leak():
    """extract_surface_names returns only (a, b) in surface order without direction hints."""
    assert cr.extract_surface_names("the ball is left of the star") == ("ball", "star")
    assert cr.extract_surface_names("the ball is right of the star") == ("ball", "star")
    assert cr.extract_surface_names("the star is left of the ball") == ("star", "ball")


def test_swap_clause_direction_preserves_names():
    assert cr.swap_clause_direction("the ball is left of the star") == "the ball is right of the star"
    assert cr.swap_clause_direction("the star is right of the ball") == "the star is left of the ball"


def test_decide_from_edges_mixed_and_shuffled():
    # Straight chain A -> B -> C -> D (shuffled)
    edges = [("B", "C"), ("C", "D"), ("A", "B")]
    assert cr.decide_from_edges(edges, "A", "D") == "left"
    assert cr.decide_from_edges(edges, "D", "A") == "right"

    # Mixed direction (turning chain): A -> B, C -> B, C -> D
    mixed = [("A", "B"), ("C", "B"), ("C", "D")]
    assert cr.decide_from_edges(mixed, "A", "D") == "cannot tell"
    assert cr.decide_from_edges(mixed, "D", "A") == "cannot tell"

    # Missing edge (tie omitted)
    broken = [("A", "B"), ("C", "D")]
    assert cr.decide_from_edges(broken, "A", "D") == "cannot tell"


def test_compute_metrics_and_gate_reconstruction():
    records = []
    # 240 cards: 80 per class (0=left, 1=right, 2=cannot tell)
    for i in range(240):
        truth = i % 3
        # Primary gets 65/80 per class = 195/240
        primary = truth if (i // 3) < 65 else (truth + 1) % 3
        # Direct gets 100/240
        direct = truth if (i // 3) < 33 else (truth + 1) % 3
        # First gets 150/240
        first = truth if (i // 3) < 50 else (truth + 1) % 3
        # Swapped gets 120/240
        swapped = truth if (i // 3) < 40 else (truth + 1) % 3
        records.append({
            "card_idx": i,
            "edges": 3,
            "truth": truth,
            "primary": primary,
            "direct": direct,
            "first": first,
            "swapped": swapped,
        })
    edge_counts = {m: {"correct": 0, "total": 0, "ties": 0} for m in ("primary", "swapped", "first")}
    summary = cr.compute_metrics(records, edge_counts)
    assert summary["methods"]["primary"]["correct"] == 195
    assert summary["paired_primary_minus"]["direct"]["net"] == 195 - 99
    assert summary["paired_primary_minus"]["first"]["net"] == 195 - 150
    assert summary["paired_primary_minus"]["swapped"]["net"] == 195 - 120
    assert summary["gate"]["passed_without_leakage"] is True

    # Lower primary below 192 -> fail
    records[0]["primary"] = -1
    for j in range(1, 4):
        records[j * 3]["primary"] = (records[j * 3]["truth"] + 1) % 3
    summary_fail = cr.compute_metrics(records, edge_counts)
    assert summary_fail["methods"]["primary"]["correct"] == 191
    assert summary_fail["methods"]["primary"]["ties"] == 1
    assert summary_fail["gate"]["passed_without_leakage"] is False


def test_saved_gates_against_ladder():
    import json
    from jepa_play.cards.ladder import make_ladder

    report = json.loads(cr.RESULT_JSON.read_text())
    passes = []
    assert [s["seed"] for s in report["seeds"]] == [0, 1, 2]
    for s in report["seeds"]:
        cards = make_ladder(s["seed"])
        expected = {i for i, card in enumerate(cards) if card["split"] == "test_longer"}
        assert {r["card_idx"] for r in s["cards"]} == expected
        assert len(expected) == len(s["cards"]) == 480
        for r in s["cards"]:
            card = cards[r["card_idx"]]
            assert len(card["recipe"][0]) == r["edges"]
            assert report["config"]["classes"][r["truth"]] == card["answer"]
        leak = s["leakage"]
        assert leak["held_out_full_recipes_in_train"] == 0
        assert not any(leak["unknown_tokens"].values())
        assert not any(leak["truncated_tokens"].values())
        for length in (3, 4):
            rows = [r for r in s["cards"] if r["edges"] == length]
            m = s["by_length"][str(length)]
            assert len(rows) == 240
            correct = {}
            for arm in ("primary", "direct", "first", "swapped"):
                correct[arm] = sum(r[arm] == r["truth"] for r in rows)
                assert correct[arm] == m["methods"][arm]["correct"]
                if arm != "primary":
                    wins = sum(r["primary"] == r["truth"] != r[arm] for r in rows)
                    losses = sum(r["primary"] != r["truth"] == r[arm] for r in rows)
                    assert m["paired_primary_minus"][arm] == dict(
                        wins=wins, losses=losses, net=wins-losses)
            by_class = []
            for label in range(3):
                group = [r for r in rows if r["truth"] == label]
                assert len(group) == 80
                by_class.append(sum(r["primary"] == label for r in group))
            ok = correct["primary"] >= max(192, max(correct[k] for k in
                ("first", "direct", "swapped")) + 24) and min(by_class) >= 60
            assert ok == m["gate"]["passed"]
            passes.append(ok)
    assert all(passes) == report["overall_passed"]
