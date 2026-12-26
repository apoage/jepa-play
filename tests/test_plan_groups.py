"""CPU tests for J215-plan-groups. No training, GPU, or network."""
from __future__ import annotations

import copy
import functools
import inspect
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from experiments import fresh_stops as j213
from experiments import plan_groups as j215

RESULTS_DIR = Path(__file__).resolve().parent.parent / "notes" / "results"
PLAN_GROUPS_JSON = RESULTS_DIR / "plan-groups.json"


def _optimal_weighted_bits_dp(weights: tuple[int, ...]) -> int:
    """Independent small subset DP for optimal binary prefix-free code cost."""
    n = len(weights)
    if n <= 1:
        return 0
    full_mask = (1 << n) - 1

    @functools.lru_cache(maxsize=None)
    def dp(mask: int) -> int:
        if mask & (mask - 1) == 0:
            return 0
        total = sum(weights[i] for i in range(n) if (mask >> i) & 1)
        best = 10**18
        sub = (mask - 1) & mask
        while sub > 0:
            other = mask ^ sub
            if sub < other:
                cost = total + dp(sub) + dp(other)
                if cost < best:
                    best = cost
            sub = (sub - 1) & mask
        return best

    return dp(full_mask)


def test_huffman_all_identical_zero_questions():
    tree = j215.build_huffman_tree([5] * 8)
    assert "yes" not in tree
    assert tree["plan"] == 5
    assert tree["positions"] == list(range(8))
    emitted, transcript = j215.execute_tree(tree, lambda _subset: False)
    assert emitted == 5
    assert transcript == []


def test_huffman_all_distinct_three_bits():
    plans = [7, 3, 1, 0, 6, 4, 2, 5]
    tree = j215.build_huffman_tree(plans)
    reads = []
    for pos in range(8):
        emitted, transcript = j215.execute_tree(tree, lambda s, p=pos: p in s)
        assert emitted == plans[pos]
        assert j215.verify_tree_and_transcript(tree, pos, emitted, transcript)
        reads.append(len(transcript))
    assert reads == [3] * 8
    assert sum(reads) == _optimal_weighted_bits_dp((1,) * 8)


def test_huffman_ties_and_uneven_tree():
    # Two classes of size 1, one of size 1, one of size 5 -> depth up to 3 (or more for 5 classes)
    plans = [9, 9, 9, 9, 2, 3, 4, 5]
    tree = j215.build_huffman_tree(plans)
    # First pop in tie of size 1 must be smallest sorted position tuple: (4,), (5,)
    assert tree["yes_positions"] is not None
    reads = []
    for pos in range(8):
        emitted, transcript = j215.execute_tree(tree, lambda s, p=pos: p in s)
        assert emitted == plans[pos]
        assert j215.verify_tree_and_transcript(tree, pos, emitted, transcript)
        reads.append(len(transcript))
    weights = tuple(sorted(Counter(plans).values()))
    assert sum(reads) == _optimal_weighted_bits_dp(weights)
    assert max(reads) == 3
    assert min(reads) == 1


def test_huffman_depth_over_three():
    # (1, 1, 2, 4) -> wait: use an actual J213 group that achieves depth 4.
    saved = json.loads(PLAN_GROUPS_JSON.read_text(encoding="utf-8"))
    found_depth_4 = False
    for g in saved["inputs"]["fresh_stops"]["seeds"][0]["groups"]:
        if max(c["primary_reads"] for c in g["cases"]) == 4:
            plans = g["nearest"]
            tree = j215.build_huffman_tree(plans)
            reads = []
            for pos in range(8):
                emitted, transcript = j215.execute_tree(tree, lambda s, p=pos: p in s)
                assert emitted == plans[pos]
                reads.append(len(transcript))
            assert max(reads) == 4
            weights = tuple(sorted(Counter(plans).values()))
            assert sum(reads) == _optimal_weighted_bits_dp(weights)
            found_depth_4 = True
            break
    assert found_depth_4


def test_callback_spy_and_input_isolation():
    sig = inspect.signature(j215.build_huffman_tree)
    assert list(sig.parameters) == ["plan_ids"]

    plans = [2, 2, 2, 2, 4, 4, 6, 7]
    tree = j215.build_huffman_tree(plans)
    seen_subsets: list[list[int]] = []

    def spy(subset: list[int]) -> bool:
        seen_subsets.append(list(subset))
        return 6 in subset

    emitted, transcript = j215.execute_tree(tree, spy)
    assert emitted == 6
    assert seen_subsets == [step["subset"] for step in transcript]
    assert all(isinstance(s, list) and all(isinstance(i, int) for i in s) for s in seen_subsets)


def test_mutation_rejection():
    plans = [1, 1, 2, 2, 3, 3, 4, 4]
    tree = j215.build_huffman_tree(plans)
    emitted, transcript = j215.execute_tree(tree, lambda s: 0 in s)
    assert j215.verify_tree_and_transcript(tree, 0, emitted, transcript)

    # Wrong emitted plan
    assert not j215.verify_tree_and_transcript(tree, 0, emitted + 1, transcript)
    # Wrong answer in transcript
    bad_tr = copy.deepcopy(transcript)
    bad_tr[0]["answer"] = not bad_tr[0]["answer"]
    assert not j215.verify_tree_and_transcript(tree, 0, emitted, bad_tr)
    # Incomplete transcript
    assert not j215.verify_tree_and_transcript(tree, 0, emitted, transcript[:-1])
    # Tampered subset
    bad_sub = copy.deepcopy(transcript)
    bad_sub[0]["subset"] = [0]
    assert not j215.verify_tree_and_transcript(tree, 0, emitted, bad_sub)


def test_persisted_replay_both_files_and_dp_optimality():
    saved = json.loads(PLAN_GROUPS_JSON.read_text(encoding="utf-8"))
    assert saved["experiment"] == j215.EXPERIMENT_NAME
    assert saved["config"] == j215.protocol_config()

    for label, filename in j215.INPUT_FILES.items():
        src_path = RESULTS_DIR / filename
        src_payload = json.loads(src_path.read_text(encoding="utf-8"))
        assert j213.evaluate_payload(src_payload) == src_payload["summary"]

        inp = saved["inputs"][label]
        assert len(inp["sha256"]) == 64

        replayed = j215.evaluate_input_file(label, src_path)
        assert replayed == inp

        # Independent DP optimality check on every group of every seed
        for s_res in inp["seeds"]:
            assert s_res["plans_match_identity"] is True
            assert s_res["all_paths_valid"] is True
            for g in s_res["groups"]:
                nearest = g["nearest"]
                weights = tuple(sorted(Counter(nearest).values()))
                opt_bits = _optimal_weighted_bits_dp(weights)
                actual_bits = sum(c["primary_reads"] for c in g["cases"])
                assert actual_bits == opt_bits
                for c in g["cases"]:
                    assert j215.verify_tree_and_transcript(
                        g["primary_tree"],
                        c["pos"],
                        c["primary_plan"],
                        c["primary_transcript"],
                    )


def test_independent_paths_and_controls():
    import hashlib

    report = json.loads(PLAN_GROUPS_JSON.read_text())
    for label, name in j215.INPUT_FILES.items():
        raw = (RESULTS_DIR / name).read_bytes()
        result = report["inputs"][label]
        assert result["sha256"] == hashlib.sha256(raw).hexdigest()
        for seed, rec, s in zip((232, 233, 234), json.loads(raw)["seed_records"],
                                result["seeds"], strict=True):
            groups = np.random.default_rng(seed*1000+41).permutation(512).reshape(64, 8)
            choices = np.argmin(rec["arms"]["honest"]["pred_sq_dists"], axis=1)
            truth = np.asarray(rec["true_sq_dists"])
            reads, solved = Counter(), Counter()
            sent = 0
            for rows, group in zip(groups, s["groups"], strict=True):
                ids = choices[rows].tolist()
                assert group["nearest"] == ids
                majority = min(ids, key=lambda x: (-ids.count(x), x))
                assert group["majority_plan"] == majority
                solved["majority_no_read"] += int(sum(truth[rows, majority] <= .01))
                # Reconstruct the path prefix for every member during each merge.
                paths = [[] for _ in ids]
                blocks = [tuple(i for i, v in enumerate(ids) if v == x) for x in set(ids)]
                while len(blocks) > 1:
                    a, b, *blocks = sorted(blocks, key=lambda x: (len(x), x))
                    for i in a + b:
                        paths[i].insert(0, dict(subset=list(a), answer=i in a))
                    blocks.append(tuple(sorted(a + b)))
                for pos, case in enumerate(group["cases"]):
                    assert case["pos"] == pos
                    assert paths[pos] == case["primary_transcript"]
                    sent += sum(len(step["subset"]) for step in paths[pos])
                    costs = dict(primary=len(paths[pos]), identity=3)
                    for key, order in (("unsorted_early_stop", list(range(8))),
                                       ("sorted_early_stop", sorted(range(8), key=ids.__getitem__))):
                        depth = 0
                        while len({ids[i] for i in order}) > 1:
                            half = len(order)//2
                            order = order[:half] if pos in order[:half] else order[half:]
                            depth += 1
                        costs[key] = depth
                    for key, depth in costs.items():
                        assert case[key+"_reads"] == depth
                        assert case[key+"_plan"] == ids[pos]
                        ok = int(truth[rows[pos], ids[pos]] <= .01)
                        assert case[key+"_ok"] == ok
                        reads[key] += depth
                        solved[key] += ok
            assert solved == s["success_counts"]
            assert sent == s["total_positions_sent_primary"]
            assert {k: v/512 for k, v in reads.items()} == s["mean_reads"]
            assert solved["primary"] >= .98*512 and reads["primary"] <= 2.8*512
            assert reads["unsorted_early_stop"] - reads["primary"] >= .15*512
            assert reads["sorted_early_stop"] - reads["primary"] >= .05*512
    assert report["overall_pass"] and report["overall_stronger"]
