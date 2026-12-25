"""Unit and saved-replay tests for J146 union_hubs (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import union_hubs as uh
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parents[1]


def _u(x: list[float]) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return arr / float(np.linalg.norm(arr))


def test_off_action_competitor_vetoed() -> None:
    """Hub on the other action beats the destination's own incoming hub -> vetoed."""
    raw_store = {
        (1, "h1"): "d1",
        (2, "h2"): "d2",
    }
    # d1 is closest to h2 (off-action), not h1 (its own incoming hub).
    # d2 is closest to h2 (its own incoming hub).
    by_key = {
        "h1": _u([1.0, 0.0]),
        "h2": _u([0.0, 1.0]),
        "d1": _u([0.2, 0.98]),
        "d2": _u([0.0, 1.0]),
    }
    vetoed, details, stats = uh.build_union_hub_vetoed_dest_keys(
        raw_store, [1, 2], by_key, {}
    )
    assert vetoed == frozenset({"d1"})
    assert details["d1"]["status"] == "mismatch"
    assert details["d1"]["incoming_hub"] == "h1"
    assert details["d1"]["nearest_hub"] == "h2"
    assert details["d1"]["runner_up_hub"] == "h1"
    assert details["d2"]["status"] == "ok"
    assert details["d2"]["allow"] is True
    assert stats["n_source_keys"] == 2
    assert stats["n_dest_keys"] == 2
    # Non-destinations are not in details or vetoed.
    assert "h1" not in details
    assert "h2" not in details


def test_tie_missing_and_collision_fail_closed() -> None:
    """Exact cosine ties, missing vectors, and collisions all fail closed."""
    raw_store = {
        (1, "h1"): "dtie",
        (2, "h2"): "dmiss",
        (2, "h3"): "dcoll",
    }
    by_key = {
        "h1": _u([1.0, 0.0]),
        "h2": _u([0.0, 1.0]),
        "h3": _u([-1.0, 0.0]),
        "dtie": _u([1.0, 1.0]),  # equal cosine to h1 and h2
        # dmiss missing from by_key
    }
    collisions = {"dcoll": ["dColl", "dcoll"]}
    vetoed, details, _stats = uh.build_union_hub_vetoed_dest_keys(
        raw_store, [1, 2], by_key, collisions
    )
    assert vetoed == frozenset({"dtie", "dmiss", "dcoll"})
    assert details["dtie"]["status"] == "tie"
    assert details["dmiss"]["status"] == "missing"
    assert details["dcoll"]["status"] == "collision"

    # Missing source vector fails closed on all destinations.
    by_key_no_h3 = {k: v for k, v in by_key.items() if k != "h3"}
    vetoed2, details2, _ = uh.build_union_hub_vetoed_dest_keys(
        raw_store, [1, 2], by_key_no_h3, {}
    )
    assert vetoed2 == frozenset({"dtie", "dmiss", "dcoll"})
    assert all(d["status"] == "missing" for d in details2.values())


def test_duplicate_incoming_fails_closed() -> None:
    """Destination with incoming forward edges from both actions fails closed."""
    raw_store = {
        (1, "h1"): "dshared",
        (2, "h2"): "dshared",
    }
    by_key = {
        "h1": _u([1.0, 0.0]),
        "h2": _u([0.0, 1.0]),
        "dshared": _u([1.0, 0.0]),
    }
    vetoed, details, _stats = uh.build_union_hub_vetoed_dest_keys(
        raw_store, [1, 2], by_key, {}
    )
    assert vetoed == frozenset({"dshared"})
    assert details["dshared"]["status"] == "duplicate_incoming"
    assert details["dshared"]["n_incoming"] == 2
    assert details["dshared"]["allow"] is False


def test_cache_invariance() -> None:
    """Reusing nearest_cache for identical source/dest vocabularies matches uncached."""
    raw_store = {(1, "h1"): "d1", (2, "h2"): "d2"}
    by_key = {
        "h1": _u([1.0, 0.0]),
        "h2": _u([0.0, 1.0]),
        "d1": _u([0.9, 0.1]),
        "d2": _u([0.1, 0.9]),
    }
    cache: dict = {}
    v1, d1, s1 = uh.build_union_hub_vetoed_dest_keys(raw_store, [1, 2], by_key, {}, nearest_cache=cache)
    assert s1["cache_hit"] is False
    v2, d2, s2 = uh.build_union_hub_vetoed_dest_keys(raw_store, [1, 2], by_key, {}, nearest_cache=cache)
    assert s2["cache_hit"] is True
    v3, d3, s3 = uh.build_union_hub_vetoed_dest_keys(raw_store, [1, 2], by_key, {}, nearest_cache=None)
    assert s3["cache_hit"] is False
    assert v1 == v2 == v3
    assert d1 == d2 == d3


def test_saved_replay_vs_prior_artifacts() -> None:
    """Independent replay verification of saved union-hubs.json vs J102/J143/J144/J145."""
    uh_path = REPO_ROOT / "notes" / "results" / "union-hubs.json"

    text = uh_path.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) < uh.JSON_SIZE_LIMIT
    assert "/home/" not in text
    assert "/run/media/" not in text

    data = json.loads(text)
    j143 = json.loads((REPO_ROOT / "notes" / "results" / "live-role-guard.json").read_text(encoding="utf-8"))
    j144 = json.loads((REPO_ROOT / "notes" / "results" / "role-sweep.json").read_text(encoding="utf-8"))
    j145 = json.loads((REPO_ROOT / "notes" / "results" / "redirect-impact.json").read_text(encoding="utf-8"))

    # Coverage & sweep parity across both directions
    assert len(data["sweep_worlds"]) == 1716
    assert len(data["sweep_worlds"]) == len(j144["worlds"])
    assert data["config"]["n_directed_opportunities"] == 3432

    j143_allowed = 0
    union_allowed = 0
    combined_allowed = 0
    for w, w144 in zip(data["sweep_worlds"], j144["worlds"], strict=True):
        assert w["a"] == w144["a"] and w["b"] == w144["b"]
        assert w["aj_a"] == w144["da"]["ap"]
        assert w["aj_b"] == w144["db"]["ap"]
        assert w["ac_a"] == (w["aj_a"] and w["au_a"])
        assert w["ac_b"] == (w["aj_b"] and w["au_b"])
        j143_allowed += w["aj_a"] + w["aj_b"]
        union_allowed += w["au_a"] + w["au_b"]
        combined_allowed += w["ac_a"] + w["ac_b"]

    assert j143_allowed == data["sweep_summary"]["j143"]["allowed"]
    assert union_allowed == data["sweep_summary"]["union"]["allowed"]
    assert combined_allowed == data["sweep_summary"]["combined"]["allowed"]

    # Live coverage and visual/ID alignment
    assert len(data["records"]["j143_clean"]) == 330
    assert len(data["records"]["j145_clean"]) == 220
    assert len(data["records"]["j145_corrupt"]) == 220

    assert [r["id"] for r in data["records"]["j143_clean"]] == [r["qid"] for r in j143["records"]["clean"]]
    assert [r["id"] for r in data["records"]["j145_clean"]] == [r["id"] for r in j145["records"]["clean"]]
    assert [r["id"] for r in data["records"]["j145_corrupt"]] == [r["id"] for r in j145["records"]["corrupt"]]

    for arm in ("j143_clean", "j145_clean", "j145_corrupt"):
        recs = data["records"][arm]
        s = data["live_summaries"][arm]
        assert sum(1 for r in recs if r["out"] == "correct") == s["correct"]
        assert sum(1 for r in recs if r["out"] == "wrong") == s["wrong"]
        assert sum(1 for r in recs if r["out"] == "abstain") == s["abstain"]
        assert sum(r["wf"] for r in recs) == s["wrong_facts"]
        assert sum(r["v"] for r in recs) == s["vetoed"]
        assert sum(r["rr"] for r in recs) == s["raw_reads"]
        assert all(len(r["txt"]) == len(r["tk"]) for r in recs)
        assert all(r["vo"] == 1 for r in recs)

    import re
    root = uh_path.parent
    links = json.loads((root / "coherent-store.json").read_text())["clean_links"]
    hubs = {nav.key(e["pair"][1]): nav.key(e["pair"][0]) for e in links}
    assert len(hubs) == 83 and set(hubs.values()) == set(data["hubs"])
    nearest = {}
    for entry in data["clean_dest_nn"]:
        dest = entry["dk"]
        assert entry["ns"] > entry["rs"] and entry["nh"] != entry["rh"]
        assert data["hubs"][entry["ih"]] == hubs[dest]
        nearest[dest] = data["hubs"][entry["nh"]]
        assert entry["al"] == (nearest[dest] == hubs[dest])
    assert nearest.keys() == hubs.keys()
    for w in data["sweep_worlds"]:
        assert w["au_a"] == (nearest[w["a"]] == hubs[w["b"]])
        assert w["au_b"] == (nearest[w["b"]] == hubs[w["a"]])
    assert data["config"]["nearest_cache_entries"] == 1
    assert data["config"]["nearest_cache_hits"] == len(data["sweep_worlds"]) - 1
    assert {(c["target"], c["partner"]) for c in data["intervention_checks"]} == {
        (e["target"], e["partner"]) for e in j144["escaping_examples"]}
    for c in data["intervention_checks"]:
        assert c["j143_allowed"] and not c["combined_allowed"]
        assert nearest[c["target"]] != hubs[c["partner"]]

    a, b, c, d = json.loads((root / "outer-agreement.json").read_text())["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    edges = {}
    for link in links:
        act = link["action"]
        x, y = map(nav.key, link["pair"])
        edges[act, x] = y
        edges[inverse[act], y] = x
    external = json.loads((root / "blind-goals.json").read_text())["cases"]["primary_clean"]
    for arm, refs in (("j143_clean", j143["records"]["clean"]),
                      ("j145_clean", j145["records"]["clean"]),
                      ("j145_corrupt", j145["records"]["corrupt"])):
        rows = data["records"][arm]
        assert len({r["id"] for r in rows}) == len(refs)
        for r, ref in zip(rows, refs, strict=True):
            if arm == "j143_clean":
                source, _, expected = external[r["id"]][22:25]
            else:
                source, expected = ref["src"], ref["exp"]
            if arm != "j145_corrupt":
                assert r["ans"] == ref["ans"]
            else:
                assert r["v"] and not r["rr"] and not r["cb"]
            assert r["rc"] == 1 and r["rr"] == r["mc"]
            assert r["txt"] and r["tk"] == [[0, j] for j in range(len(r["txt"]))]
            assert r["wf"] == 0
            if r["ans"] is None:
                assert r["out"] == "abstain" and r["nf"] == 0
                assert not any(t.startswith("step ") for t in r["txt"])
                continue
            assert r["out"] == "correct" and r["ans"] == expected
            entity = nav.key(source)
            assert len(r["txt"]) == r["nf"]
            for i, text in enumerate(r["txt"]):
                match = re.fullmatch(rf"step {i}: op (\d+) on (.+) -> (.+)", text)
                assert match
                op, x, y = match.groups()
                assert entity == nav.key(x)
                entity = edges[int(op), entity]
                assert entity == nav.key(y)
            assert entity == nav.key(expected)
    assert combined_allowed == 0
    assert data["live_summaries"]["j143_clean"]["correct"] >= 128
    assert data["live_summaries"]["j145_clean"]["correct"] >= 120
    assert all(data["gates"].values())
