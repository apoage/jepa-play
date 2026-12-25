"""Tests for J143 Live Role Guard (no .data required)."""
from __future__ import annotations

import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import live_role_guard as lrg
from jepa_play import navigator as nav

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_build_vetoed_dest_keys_filters_rejected_and_mismatch() -> None:
    raw_store = {
        (1, "albania"): "Tirana",
        (2, "albania"): "Albanian",
        (1, "france"): "Paris",
    }
    accepted = ["1:albania->tirana"]

    def fake_select(shuffled, local_means, centroids, by_key, collisions):
        decs = []
        for pair in shuffled:
            if pair[1] == "Tirana":
                decs.append({"pair": list(pair), "action": 1})
            elif pair[1] == "Albanian":
                decs.append({"pair": list(pair), "action": 2})
            else:
                decs.append({"pair": list(pair), "action": 2})  # mismatch with raw 1
        return decs, decs, decs

    key_map = {
        "albania": "Albania",
        "tirana": "Tirana",
        "albanian": "Albanian",
        "france": "France",
        "paris": "Paris",
    }
    vetoed, stats = lrg.build_vetoed_dest_keys(
        raw_store,
        accepted,
        [1, 2],
        {},
        {},
        {},
        {},
        key_map,
        fake_select,
    )
    assert vetoed == frozenset({"albanian", "paris"})
    assert stats["n_dest_keys"] == 3
    assert stats["n_vetoed_dest_keys"] == 2
    assert stats["j98_calls"] == 1


def test_veto_path_no_lookup_no_prompt_and_text_before_render() -> None:
    events: list[str] = []

    def spy_lookup(action: int, entity: str) -> str:
        events.append(f"lookup:{action}:{entity}")
        raise AssertionError("raw lookup must not be called when vetoed")

    def spy_input(prompt: str) -> str:
        events.append(f"input:{prompt}")
        raise AssertionError("input_fn must not be called when vetoed")

    class Output(io.StringIO):
        def flush(self):
            events.append("flush")
            super().flush()

    out = Output()

    def spy_render(code: np.ndarray) -> np.ndarray:
        assert "abstained: unverified goal role" in out.getvalue(), (
            "veto text must be flushed before renderer runs"
        )
        events.append("render")
        return np.zeros((16, 16, 3), dtype=np.uint8)

    ctx = {
        "goal_lookup_raw": spy_lookup,
        "missing_code": np.zeros(8, dtype=np.float32),
    }
    res = lrg.run_live_role_guarded_demo(
        system=None,
        source_name="Albania",
        exemplar_name="Tirana",
        connected_ctx=ctx,
        presence_keys=set(),
        vetoed_dest_keys=frozenset({nav.key("Tirana")}),
        input_fn=spy_input,
        plain=True,
        render_fn=spy_render,
        out=out,
    )
    assert events == ["flush", "render", "flush"]
    assert out.getvalue().count("[tile q=0 s=0") == 1
    assert res["vetoed"] is True
    assert res["role_checks"] == 1
    assert res["answer"] is None
    assert res["final_reason"] == lrg.VETO_REASON
    assert res["callback_asked"] is False
    assert res["raw_reads"] == 0
    assert res["membership_checks"] == 0
    assert res["seg_ids"] == [[0, 0]]
    assert len(res["seg_texts"]) == 1
    assert "unverified goal role" in res["seg_texts"][0]
    assert res["tile_keys"] == [[0, 0]]


def test_passthrough_calls_j139_guarded_demo(monkeypatch) -> None:
    called = {}

    def fake_guarded(system, source_name, exemplar_name, connected_ctx, **kwargs):
        called["args"] = (source_name, exemplar_name)
        return {
            "answer": "Albania",
            "initial_reason": "answered",
            "final_reason": "answered",
            "callback_asked": False,
            "conflict_flagged": False,
            "raw_reads": 2,
            "membership_checks": 2,
            "trace": [],
            "seg_ids": [[0, 0]],
            "seg_texts": ["Albania"],
            "tile_keys": [[0, 0]],
        }

    monkeypatch.setattr(lrg.gp, "run_guarded_menu_demo", fake_guarded)
    res = lrg.run_live_role_guarded_demo(
        system=None,
        source_name="Albania",
        exemplar_name="Tirana",
        connected_ctx={"missing_code": np.zeros(8, dtype=np.float32)},
        presence_keys=set(),
        vetoed_dest_keys=frozenset({"other"}),
    )
    assert called["args"] == ("Albania", "Tirana")
    assert res["vetoed"] is False
    assert res["role_checks"] == 1
    assert res["answer"] == "Albania"


def test_replay_saved_results_against_j140_j141_j142() -> None:
    saved_path = REPO_ROOT / "notes" / "results" / "live-role-guard.json"
    j140_path = REPO_ROOT / "notes" / "results" / "shared-rebuild.json"
    j141_path = REPO_ROOT / "notes" / "results" / "upstream-swap.json"
    j142_path = REPO_ROOT / "notes" / "results" / "goal-role-veto.json"

    raw_bytes = saved_path.read_bytes()
    assert len(raw_bytes) < lrg.JSON_SIZE_LIMIT

    saved = json.loads(raw_bytes.decode("utf-8"))
    j140 = json.loads(j140_path.read_text(encoding="utf-8"))
    j141 = json.loads(j141_path.read_text(encoding="utf-8"))
    j142 = json.loads(j142_path.read_text(encoding="utf-8"))

    assert len(saved["records"]["clean"]) == 330
    assert len(saved["records"]["j140"]) == 166
    assert len(saved["records"]["j141"]) == 166

    clean_by_qid = {}
    for arm, orig_cases, j142_recs in (
        ("clean", j141["clean_cases"], j142["records"]["clean"]),
        ("j140", j140["fault_cases"], j142["records"]["j140"]),
        ("j141", j141["fault_cases"], j142["records"]["j141"]),
    ):
        for rec, orig, r142 in zip(saved["records"][arm], orig_cases, j142_recs, strict=True):
            assert rec["qid"] == orig["qid"] == r142["qid"]
            allow = not bool(rec["v"])
            assert int(allow) == int(r142["ap"])
            expected_ans = orig["answer"] if allow else None
            assert rec["ans"] == expected_ans
            if allow:
                assert rec["rsn"] == orig["final_reason"]
                assert rec["txt"] == orig["seg_texts"]
                assert rec["tk"] == orig["tile_keys"]
                assert rec["cb"] == int(orig["callback_asked"])
            else:
                assert rec["rsn"] == lrg.VETO_REASON
                assert rec["rr"] == 0
                assert rec["mc"] == 0
                assert rec["cb"] == 0
                assert rec["nf"] == 0
                assert len(rec["txt"]) == 1
                assert rec["tk"] == [[0, 0]]
            if arm == "clean":
                clean_by_qid[rec["qid"]] = rec

    # Check exact no-op parity.
    noops = [r for r in saved["records"]["j141"] if r["noop"]]
    assert len(noops) == 6
    for r in noops:
        c = clean_by_qid[r["qid"]]
        assert r["ans"] == c["ans"]
        assert r["rsn"] == c["rsn"]
        assert r["txt"] == c["txt"]
        assert r["tk"] == c["tk"]
        assert r["cb"] == c["cb"]

    assert saved["gates"]["pass"] is True
    for k, v in saved["gates"].items():
        assert v is True, f"gate {k} failed"

    import re
    from collections import defaultdict
    root = saved_path.parent
    a, b, c, d = json.loads((root / "outer-agreement.json").read_text())["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    edges = {}
    for link in json.loads((root / "coherent-store.json").read_text())["clean_links"]:
        op = link["action"]
        x, y = map(nav.key, link["pair"])
        edges[op, x] = y
        edges[inverse[op], y] = x
    groups = defaultdict(list)
    for arm, refs in (("clean", j141["clean_cases"]), ("j140", j140["fault_cases"]),
                      ("j141", j141["fault_cases"])):
        rows = saved["records"][arm]
        assert len({r["qid"] for r in rows}) == len(refs)
        for rec, ref in zip(rows, refs, strict=True):
            group = arm
            if arm == "j141":
                assert bool(rec["noop"]) == ref["is_noop"]
                group += "_noop" if ref["is_noop"] else "_changed"
            groups[group].append((rec, ref))
            assert rec["rc"] == rec["vo"] == 1
            assert rec["rr"] == rec["mc"] == (0 if rec["v"] else ref["raw_reads"])
            assert rec["txt"] and rec["tk"] == [[0, j] for j in range(len(rec["txt"]))]
            assert rec["wf"] == 0
            if rec["v"]:
                assert rec["txt"] == ["abstained: unverified goal role for " + ref["exemplar"]]
            if rec["ans"] is None:
                assert rec["nf"] == 0 and not any(t.startswith("step ") for t in rec["txt"])
                continue
            assert rec["nf"] == len(rec["txt"])
            entity = nav.key(ref["source"])
            for i, text in enumerate(rec["txt"]):
                m = re.fullmatch(rf"step {i}: op (\d+) on (.+) -> (.+)", text)
                assert m
                op, x, y = m.groups()
                assert entity == nav.key(x)
                entity = edges[int(op), entity]
                assert entity == nav.key(y)
            assert entity == nav.key(rec["ans"]) == nav.key(ref["expected"])
    for group, items in groups.items():
        summary = saved["summaries"][group]
        correct = sum(r["ans"] == ref["expected"] for r, ref in items)
        assert summary["total"] == len(items)
        assert summary["correct"] == correct
        assert summary["abstain"] == len(items) - correct
        assert summary["wrong"] == summary["wrong_facts"] == 0
        for metric, field in (("raw_reads", "rr"), ("membership_checks", "mc"), ("callbacks", "cb"),
                              ("conflicts_flagged", "cf"), ("role_checks", "rc"), ("vetoed", "v")):
            assert summary[metric] == sum(r[field] for r, _ in items)
    assert saved["summaries"]["clean"]["correct"] == 130
