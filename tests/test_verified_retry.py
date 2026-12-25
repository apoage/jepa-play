"""Unit and independent replay tests for J132 verified_retry (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import reason_stream as r131
from experiments import verified_retry as vr
from jepa_play import expression as expr

ROOT = Path(__file__).resolve().parents[1]


class _FakeRenderer:
    def render(self, code: np.ndarray) -> np.ndarray:
        return np.asarray(code, dtype=np.float32)


class _FakeNav:
    def __init__(self) -> None:
        self.codes = np.zeros((2, 3), dtype=np.float32)


class _FakeSystem:
    def __init__(self) -> None:
        self.navigator = _FakeNav()
        self.missing_state = 0
        self.renderer = _FakeRenderer()


class _RecordingStream:
    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []

    def drain(self):
        qid, idx = self.events[-1][1]
        return [expr.RenderedTile(qid, idx, "test", None)]

    def submit(self, query_id: int, segment_index: int, latent: np.ndarray) -> None:
        self.events.append(("tile", (int(query_id), int(segment_index))))


def test_callback_ordering_and_single_question_no_leak(monkeypatch: Any, request: Any) -> None:
    """Request and matching tile must be emitted BEFORE clarify() is called, and retry unknown_goal must not ask again."""
    events: list[str] = []
    calls = {"dual": 0, "clarify": 0}
    orig_emit = r131.emit_decision

    def spy_emit(stream_id, reason, segs, buf, missing_code, stream, emit_text):
        events.append(f"emit:{stream_id}:{reason}")
        return orig_emit(stream_id, reason, segs, buf, missing_code, stream, emit_text)

    class _FakeChecker:
        trace: list[list[Any]] = []

    def fake_dual(*args: Any, **kwargs: Any):
        calls["dual"] += 1
        return None, [], {}, _FakeChecker(), None, None, {
            "conflict_stage": None,
            "source_trace": [],
        }

    def fake_diag(**kwargs: Any) -> dict[str, Any]:
        return {"reason": "unknown_goal", "presence_trace": []}

    def spy_clarify() -> str | None:
        calls["clarify"] += 1
        events.append("clarify")
        return "ex2"

    monkeypatch.setattr(r131, "emit_decision", spy_emit)
    monkeypatch.setattr(vr.ds, "run_dual_stream_request", fake_dual)
    monkeypatch.setattr(vr.v130, "diagnose_missing_evidence", fake_diag)

    # Include a rejected tombstone value to ensure it never leaks.
    table = {
        (0, "src"): ("hit_val", False),
        (1, "hit_val"): ("src", False),
        (2, "src"): (None, True),
    }
    stream = expr.ExpressionStream(expr.LatentVisualRenderer(3).render)
    request.addfinalizer(stream.close)
    rec = vr.run_verified_retry_request(
        _FakeSystem(),
        {"qid": 1, "req_idx": 0, "pair": [0, 1], "source": "src", "exemplar": "ex1", "expected": "ans"},
        stream_id=1000,
        retry_stream_id=2000,
        tombstone_table=table,
        goal_lookup_raw=lambda a, e: None,
        clarify=spy_clarify,
        use_witness=True,
        inverse_map={0: 1, 1: 0},
        base_plans_by_goal={},
        action_candidates={},
        suffix_index={},
        basis=np.eye(2, dtype=np.float32),
        n_actions=2,
        mid_guard=None,
        ans_guard=None,
        missing_code=np.zeros(3, dtype=np.float32),
        stream=stream,
        on_question=lambda seg, tile: events.append((seg.text, tile.query_id)),
        perm_inv={},
        true_edges=set(),
    )
    assert calls["clarify"] == 1
    assert calls["dual"] == 2
    assert [(t.query_id, t.segment_index) for t in stream.close()] == [(1000, 0), (2000, 0)]
    assert events == [
        "emit:1000:unknown_goal",
        (r131.ABSTENTION_TEXTS["unknown_goal"], 1000),
        "clarify",
        "emit:2000:ordinary_missing",
    ]
    assert rec["callback_asked"] is True
    assert rec["retried"] is True
    assert rec["retry_reason"] == "unknown_goal"
    assert rec["final_reason"] == "ordinary_missing"
    assert rec["witness_hit"] is True
    assert rec["witness_action"] == 0
    assert rec["witness_calls"] == 2  # 1 forward + 1 inverse


def test_empty_store_and_no_reply(monkeypatch: Any) -> None:
    """Empty store suppresses callback; no_reply stops after emitting the question."""
    class _FakeChecker:
        trace: list[list[Any]] = []

    monkeypatch.setattr(
        vr.ds,
        "run_dual_stream_request",
        lambda *a, **kw: (None, [], {}, _FakeChecker(), None, None, {"conflict_stage": None, "source_trace": []}),
    )
    monkeypatch.setattr(
        vr.v130,
        "diagnose_missing_evidence",
        lambda **kw: {"reason": "unknown_goal", "presence_trace": []},
    )

    clarify_called = 0

    def spy_clarify() -> str | None:
        nonlocal clarify_called
        clarify_called += 1
        return None

    # Empty store -> no witness -> callback suppressed.
    rec_empty = vr.run_verified_retry_request(
        _FakeSystem(),
        {"qid": 2, "req_idx": 0, "pair": [0, 1], "source": "src", "exemplar": "ex1", "expected": "ans"},
        stream_id=1001,
        retry_stream_id=2001,
        tombstone_table={},
        goal_lookup_raw=lambda a, e: None,
        clarify=spy_clarify,
        use_witness=True,
        inverse_map={0: 1, 1: 0},
        base_plans_by_goal={},
        action_candidates={},
        suffix_index={},
        basis=np.eye(2, dtype=np.float32),
        n_actions=2,
        mid_guard=None,
        ans_guard=None,
        missing_code=np.zeros(3, dtype=np.float32),
        stream=_RecordingStream(),
        perm_inv={},
        true_edges=set(),
    )
    assert clarify_called == 0
    assert rec_empty["callback_asked"] is False
    assert rec_empty["witness_hit"] is False
    assert rec_empty["final_reason"] == "ordinary_missing"
    assert rec_empty["retried"] is False

    # Witness hit + clarify() returning None -> no retry, single question emitted.
    table = {(0, "src"): ("hit_val", False), (1, "hit_val"): ("src", False)}
    rec_none = vr.run_verified_retry_request(
        _FakeSystem(),
        {"qid": 3, "req_idx": 1, "pair": [0, 1], "source": "src", "exemplar": "ex1", "expected": "ans"},
        stream_id=1002,
        retry_stream_id=2002,
        tombstone_table=table,
        goal_lookup_raw=lambda a, e: None,
        clarify=spy_clarify,
        use_witness=True,
        inverse_map={0: 1, 1: 0},
        base_plans_by_goal={},
        action_candidates={},
        suffix_index={},
        basis=np.eye(2, dtype=np.float32),
        n_actions=2,
        mid_guard=None,
        ans_guard=None,
        missing_code=np.zeros(3, dtype=np.float32),
        stream=_RecordingStream(),
        perm_inv={},
        true_edges=set(),
    )
    assert clarify_called == 1
    assert rec_none["callback_asked"] is True
    assert rec_none["callback_exemplar"] is None
    assert rec_none["retried"] is False
    assert rec_none["final_reason"] == "unknown_goal"
    assert rec_none["segment_count"] == 1


def test_independent_json_replay_j132_vs_j131_j129() -> None:
    j132_path = ROOT / "notes/results/verified-retry.json"
    j131_path = ROOT / "notes/results/reason-stream.json"
    j129_path = ROOT / "notes/results/role-only.json"

    raw = j132_path.read_text(encoding="utf-8")
    assert j132_path.stat().st_size <= vr.MAX_JSON_BYTES
    assert "/home/" not in raw
    assert "/run/media/" not in raw

    j132 = json.loads(raw)
    j131 = json.loads(j131_path.read_text(encoding="utf-8"))
    j129 = json.loads(j129_path.read_text(encoding="utf-8"))

    wr = j132["witness_retry_cases"]
    aa = j132["ask_all_unknown_cases"]
    nr = j132["no_reply_cases"]
    em = j132["empty_store_cases"]

    assert len(wr) == len(aa) == len(nr) == len(em) == 330

    # Non-unknown parity with J131 (and J129 answered parity).
    non_unknown = 0
    for row, r131, r129 in zip(wr, j131["clean_cases"], j129["clean_role_only_cases"], strict=True):
        if r131[16] != "unknown_goal":
            non_unknown += 1
            assert row[4] == r131[16]  # final_reason
            assert row[6] == r131[2]   # answer
            assert row[16] is False    # no callback
            assert row[20] == r131[10] # text_digest
            assert row[21] == r131[11] # tile_digest
            if r129[2] is not None:
                assert row[6] == r129[2]
        else:
            assert row[11] is True     # witness_probed

    assert non_unknown == 258
    # Exact answers vs ask-all control.
    assert [r[6] for r in wr] == [r[6] for r in aa]
    # Summary costs and counts match rows.
    s_wr = j132["metrics"]["summaries"]["witness_retry"]
    assert sum(1 for r in wr if r[16]) == s_wr["callbacks_asked"]
    assert sum(r[14] for r in wr) == s_wr["witness_calls"]
    assert sum(r[24] for r in wr) == s_wr["spy_total_calls"]
    assert sum(1 for r in wr if r[8]) == s_wr["correct"]
    assert sum(1 for r in em if r[16]) == 0
    assert sum(1 for r in nr if r[6] is not None) == 144


    from jepa_play.navigator import key

    def saved(name):
        return json.loads((j132_path.parent / (name + ".json")).read_text())

    original = saved("blind-goals")["cases"]["primary_clean"]
    replies = saved("goal-clarification")["cases"]["primary_clean"]
    accepted = set(j129["clean_accepted_link_ids"])
    a, b, c, d = saved("outer-agreement")["scorer_only"]["trusted_perm"]
    inverse = {a: b, b: a, c: d, d: c}
    store = {}
    for link in saved("coherent-store")["clean_links"]:
        act = link["action"]
        x, y = link["pair"]
        if f"{act}:{key(x)}->{key(y)}" in accepted:
            store[act, x] = y
            store[inverse[act], y] = x
    assert len(store) == 128
    for i, initial in enumerate(j131["clean_cases"]):
        qid = initial[0]
        src = original[qid][22]
        assert replies[qid][4:6] == original[qid][22:24]
        for arm in (wr, aa, nr, em):
            row = arm[i]
            assert row[:3] == [qid, i, original[qid][2]]
            assert row[19] and row[24] == row[22] + row[23]
            assert row[6] in (None, original[qid][24])
            assert all(store[act, x] == y for act, x, y in row[7])
            unknown = arm is em or initial[16] == "unknown_goal"
            trace = []
            hit = None
            if unknown and arm is not aa:
                for act in range(4):
                    target = None if arm is em else store.get((act, src))
                    if target is None:
                        trace.append([act, src, None, "miss", None, None])
                    else:
                        trace.append([act, src, target, "ok", inverse[act], src])
                        hit = act
                        break
            asked = unknown and (arm is aa or hit is not None)
            assert row[12:17] == [hit is not None, hit, len(trace) + int(hit is not None), trace, asked]
            assert row[17] == (asked and arm is not nr)
            assert row[25] == (replies[qid][11] if row[17] else None)
            if not row[17]:
                assert row[24] == (8 if arm is em else initial[14] + row[14])

    from collections import Counter
    from experiments.checked_reads import _digest_list as digest

    goals = {r[0]: r for r in saved("owner-stop")["clean_cases"]}
    plans = saved("spelling-order")["cases"]["clean_spelling_order"]
    owners = {a: 0, c: 0, b: 1, d: 2}

    def retry_cost(i, exemplar):
        goal = goals[exemplar]
        if goal[2] == "missing":
            return goal[6], 0
        src = plans[i][13]
        paths = {p[1][0]: p[1] for p in plans[i][18]}
        seen = set()
        cost = 0
        route = None
        for act in list(paths) + sorted(set(owners) - paths.keys()):
            if owners[act] in seen:
                continue
            cost += 1
            if (act, src) in store:
                cost += 1
                seen.add(owners[act])
                if act in paths:
                    route = paths[act]
        entity = src
        for step, act in enumerate(route or []):
            value = store.get((act, entity))
            if step:
                cost += 1 + int(value is not None)
            if value is None:
                break
            cost += sum(role != owners[inverse[act]] for role in owners.values())
            entity = value
        return goal[6], cost

    tile_paths = {}
    for ref in j131["clean_cases"]:
        if ref[2] is not None:
            tile_paths[tuple(f[0] for f in ref[4])] = ref[11]
    summaries = {}
    for name in ("witness_retry", "ask_all_unknown", "no_reply", "empty_store"):
        rows = j132[name + "_cases"]
        transitions = Counter()
        direct = two = correct = 0
        for i, row in enumerate(rows):
            initial = j131["clean_cases"][i]
            assert row[3] == ("unknown_goal" if rows is em else initial[16])
            transitions[f"{row[3]}->{row[4]}"] += 1
            gc, fc = (4, 0) if rows is em else initial[12:14]
            if row[17]:
                g, f = retry_cost(i, row[25])
                gc += g
                fc += f
            assert row[22:25] == [gc, fc + row[14], gc + fc + row[14]]
            answer = row[6] is not None
            assert row[8:11] == [answer, False, 0]
            correct += answer
            direct += answer and row[17] and len(row[7]) == 1
            two += answer and row[17] and len(row[7]) == 2
            texts, ids = [], []
            if row[16]:
                texts.append(vr.r131.ABSTENTION_TEXTS["unknown_goal"])
                ids.append([1000+i, 0])
                assert digest(row[26][:1]) == j131["missing_tile_digest"]
            if not row[16] or row[17]:
                if answer:
                    response = [f"step {j}: op {act} on {x} -> {y}" for j, (act,x,y) in enumerate(row[7])]
                    expected_tile = tile_paths[tuple(f[0] for f in row[7])]
                else:
                    assert not row[7]
                    response = [vr.r131.ABSTENTION_TEXTS[row[4]]]
                    expected_tile = j131["missing_tile_digest"]
                assert digest(row[26][len(texts):]) == expected_tile
                texts.extend(response)
                ids.extend([i + (2000 if row[17] else 1000), j] for j in range(len(response)))
            assert row[27] == ids and len(ids) == len(row[26]) == row[18]
            assert row[20:22] == [digest(texts), digest(row[26])]
        asked = sum(r[16] for r in rows)
        summary = dict(count=330, answered=correct, correct=correct, wrong_answers=0, wrong_facts=0,
                       bad_intermediate=0, additional_correct_vs_j131=correct-144,
                       direct_recovered=direct, two_hop_recovered=two, recovered_total=direct+two,
                       callback_yield=round((direct+two)/asked, 4) if asked else 0.0,
                       callbacks_asked=asked, reason_transitions=dict(transitions),
                       visual_complete_count=330, ordered_visuals=True)
        for k, idx in zip(("witness_probed","witness_hits","witness_calls","retried",
                           "spy_goal_calls","spy_factual_calls","spy_total_calls"), (11,12,14,17,22,23,24)):
            summary[k] = sum(r[idx] for r in rows)
        assert summary == j132["metrics"]["summaries"][name]
        summaries[name] = summary
    gates = dict(exact_answers_vs_ask_all_control=all(x[6]==y[6] for x,y in zip(wr,aa)),
                 at_least_20_additional_correct_vs_j131=summaries["witness_retry"]["correct"] >= 164,
                 callbacks_le_55=sum(r[16] for r in wr)<=55,
                 zero_wrong_answers_or_facts=all(not s["wrong_answers"] and not s["wrong_facts"] for s in summaries.values()),
                 no_extra_answers_on_no_reply=summaries["no_reply"]["answered"]==144,
                 no_empty_store_callbacks=not any(r[16] or r[6] for r in em),
                 complete_ordered_visuals=all(s["visual_complete_count"]==330 for s in summaries.values()),
                 unchanged_258_non_unknown_j131=non_unknown==258)
    assert gates == j132["gates"] and j132["passed"] == all(gates.values())
