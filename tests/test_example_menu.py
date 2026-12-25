"""Unit and independent replay tests for J133 example_menu (no .data required)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiments import example_menu as em
from experiments import reason_stream as r131
from jepa_play import expression as expr

ROOT = Path(__file__).resolve().parents[1]


class _FakeRenderer:
    def render(self, code: np.ndarray) -> np.ndarray:
        return np.asarray(code, dtype=np.float32)


class _FakeNav:
    def __init__(self) -> None:
        self.codes = np.zeros((3, 3), dtype=np.float32)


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


def test_callback_ordering_and_local_goal_only_no_leak(monkeypatch: Any, request: Any) -> None:
    """Menu question and matching tile must be emitted BEFORE clarify() is called, and retry uses local goal lookup only."""
    events: list[Any] = []
    calls = {"dual": 0, "clarify": 0, "local_goal": 0}
    orig_emit = r131.emit_decision

    def spy_emit(stream_id, reason, segs, buf, missing_code, stream, emit_text):
        events.append(f"emit:{stream_id}:{reason}")
        return orig_emit(stream_id, reason, segs, buf, missing_code, stream, emit_text)

    class _FakeChecker:
        trace: list[list[Any]] = []

    def fake_dual(*args: Any, **kwargs: Any):
        calls["dual"] += 1
        if calls["dual"] == 2:
            # Verify retry uses local_goal_lookup only, not external goal_lookup
            kwargs["goal_base_lookup"](0, args[2])
        return None, [], {}, _FakeChecker(), None, None, {
            "conflict_stage": None,
            "source_trace": [],
        }

    def fake_diag(**kwargs: Any) -> dict[str, Any]:
        return {"reason": "unknown_goal", "presence_trace": []}

    def spy_local_goal(act: int, ent: str) -> str | None:
        calls["local_goal"] += 1
        return "local_ok"

    def spy_clarify(menu: tuple[str, ...]) -> int | None:
        calls["clarify"] += 1
        assert menu == ("Amsterdam", "Australian")
        events.append(("clarify", menu))
        return 1

    monkeypatch.setattr(r131, "emit_decision", spy_emit)
    monkeypatch.setattr(em.ds, "run_dual_stream_request", fake_dual)
    monkeypatch.setattr(em.v130, "diagnose_missing_evidence", fake_diag)

    # Include a rejected tombstone value and a witness value to verify neither appears in question text.
    table = {
        (0, "src"): ("secret_witness_val", False),
        (1, "secret_witness_val"): ("src", False),
        (2, "src"): (None, True),
    }
    base_plans = {
        0: [(1, (0,), 1)],
        2: [(1, (2,), 1)],
    }
    stream = expr.ExpressionStream(expr.LatentVisualRenderer(3).render)
    request.addfinalizer(stream.close)
    rec = em.run_example_menu_request(
        _FakeSystem(),
        {"qid": 1, "req_idx": 0, "pair": [0, 1], "source": "src", "exemplar": "ex1", "expected": "ans"},
        stream_id=1000,
        retry_stream_id=2000,
        tombstone_table=table,
        goal_lookup_raw=lambda a, e: None,
        local_goal_lookup_raw=spy_local_goal,
        local_reps={0: "Australian", 1: "Australia", 2: "Amsterdam"},
        clarify=spy_clarify,
        inverse_map={0: 1, 1: 0, 2: 3, 3: 2},
        base_plans_by_goal=base_plans,
        action_candidates={0: frozenset({1})},
        suffix_index={},
        basis=np.eye(3, dtype=np.float32),
        n_actions=4,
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
    assert calls["local_goal"] == 1
    assert "secret_witness_val" not in events[0][0]
    assert [(t.query_id, t.segment_index) for t in stream.close()] == [(1000, 0), (2000, 0)]
    assert events == [
        ("Which example matches what you want? 0: Amsterdam 1: Australian", 1000),
        ("clarify", ("Amsterdam", "Australian")),
        "emit:2000:ordinary_missing",
    ]
    assert rec["callback_asked"] is True
    assert rec["selected_idx"] == 1
    assert rec["callback_exemplar"] == "Australian"
    assert rec["retried"] is True
    assert rec["spy_local_goal_calls"] == 1


@pytest.mark.parametrize("bad_idx", [-1, 2, True, "0"])
def test_invalid_index_rejected(monkeypatch: Any, bad_idx: Any) -> None:
    """Invalid selection index from callback must raise ValueError."""
    class _FakeChecker:
        trace: list[list[Any]] = []

    monkeypatch.setattr(
        em.ds,
        "run_dual_stream_request",
        lambda *a, **kw: (None, [], {}, _FakeChecker(), None, None, {"conflict_stage": None, "source_trace": []}),
    )
    monkeypatch.setattr(
        em.v130,
        "diagnose_missing_evidence",
        lambda **kw: {"reason": "unknown_goal", "presence_trace": []},
    )
    table = {(0, "src"): ("hit", False), (1, "hit"): ("src", False)}
    with pytest.raises(ValueError, match="Invalid menu selection"):
        em.run_example_menu_request(
            _FakeSystem(),
            {"qid": 2, "req_idx": 0, "pair": [0, 1], "source": "src", "exemplar": "ex1", "expected": "ans"},
            stream_id=1001,
            retry_stream_id=2001,
            tombstone_table=table,
            goal_lookup_raw=lambda a, e: None,
            local_goal_lookup_raw=lambda a, e: None,
            local_reps={0: "Australian", 1: "Australia", 2: "Amsterdam"},
            clarify=lambda menu: bad_idx,
            inverse_map={0: 1, 1: 0, 2: 3, 3: 2},
            base_plans_by_goal={0: [(1, (0,), 1)], 2: [(1, (2,), 1)]},
            action_candidates={0: frozenset({1})},
            suffix_index={},
            basis=np.eye(3, dtype=np.float32),
            n_actions=4,
            mid_guard=None,
            ans_guard=None,
            missing_code=np.zeros(3, dtype=np.float32),
            stream=_RecordingStream(),
            perm_inv={},
            true_edges=set(),
        )


def test_empty_store_and_no_reply(monkeypatch: Any) -> None:
    """Empty store suppresses callback; no_reply stops after emitting the question."""
    class _FakeChecker:
        trace: list[list[Any]] = []

    monkeypatch.setattr(
        em.ds,
        "run_dual_stream_request",
        lambda *a, **kw: (None, [], {}, _FakeChecker(), None, None, {"conflict_stage": None, "source_trace": []}),
    )
    monkeypatch.setattr(
        em.v130,
        "diagnose_missing_evidence",
        lambda **kw: {"reason": "unknown_goal", "presence_trace": []},
    )
    clarify_called = 0

    def spy_clarify(menu: tuple[str, ...]) -> int | None:
        nonlocal clarify_called
        clarify_called += 1
        return None

    rec_empty = em.run_example_menu_request(
        _FakeSystem(),
        {"qid": 2, "req_idx": 0, "pair": [0, 1], "source": "src", "exemplar": "ex1", "expected": "ans"},
        stream_id=1001,
        retry_stream_id=2001,
        tombstone_table={},
        goal_lookup_raw=lambda a, e: None,
        local_goal_lookup_raw=lambda a, e: None,
        local_reps={0: "Australian", 1: "Australia", 2: "Amsterdam"},
        clarify=spy_clarify,
        inverse_map={0: 1, 1: 0, 2: 3, 3: 2},
        base_plans_by_goal={0: [(1, (0,), 1)], 2: [(1, (2,), 1)]},
        action_candidates={0: frozenset({1})},
        suffix_index={},
        basis=np.eye(3, dtype=np.float32),
        n_actions=4,
        mid_guard=None,
        ans_guard=None,
        missing_code=np.zeros(3, dtype=np.float32),
        stream=_RecordingStream(),
        perm_inv={},
        true_edges=set(),
    )
    assert clarify_called == 0
    assert rec_empty["callback_asked"] is False
    assert rec_empty["final_reason"] == "ordinary_missing"

    table = {(0, "src"): ("hit", False), (1, "hit"): ("src", False)}
    rec_none = em.run_example_menu_request(
        _FakeSystem(),
        {"qid": 3, "req_idx": 1, "pair": [0, 1], "source": "src", "exemplar": "ex1", "expected": "ans"},
        stream_id=1002,
        retry_stream_id=2002,
        tombstone_table=table,
        goal_lookup_raw=lambda a, e: None,
        local_goal_lookup_raw=lambda a, e: None,
        local_reps={0: "Australian", 1: "Australia", 2: "Amsterdam"},
        clarify=spy_clarify,
        inverse_map={0: 1, 1: 0, 2: 3, 3: 2},
        base_plans_by_goal={0: [(1, (0,), 1)], 2: [(1, (2,), 1)]},
        action_candidates={0: frozenset({1})},
        suffix_index={},
        basis=np.eye(3, dtype=np.float32),
        n_actions=4,
        mid_guard=None,
        ans_guard=None,
        missing_code=np.zeros(3, dtype=np.float32),
        stream=_RecordingStream(),
        perm_inv={},
        true_edges=set(),
    )
    assert clarify_called == 1
    assert rec_none["callback_asked"] is True
    assert rec_none["selected_idx"] is None
    assert rec_none["retried"] is False
    assert rec_none["final_reason"] == "unknown_goal"


def test_independent_json_replay_j133_vs_j131_j132() -> None:
    j133_path = ROOT / "notes/results/example-menu.json"
    j131_path = ROOT / "notes/results/reason-stream.json"
    j132_path = ROOT / "notes/results/verified-retry.json"

    raw = j133_path.read_text(encoding="utf-8")
    assert j133_path.stat().st_size <= em.MAX_JSON_BYTES
    assert "/home/" not in raw
    assert "/run/media/" not in raw

    j133 = json.loads(raw)
    j131 = json.loads(j131_path.read_text(encoding="utf-8"))
    j132 = json.loads(j132_path.read_text(encoding="utf-8"))

    co = j133["cooperative_menu_cases"]
    af = j133["always_first_cases"]
    nr = j133["no_reply_cases"]
    es = j133["empty_store_cases"]
    assert len(co) == len(af) == len(nr) == len(es) == 330

    # Non-unknown parity with J131.
    non_unknown = 0
    for row, r131_row in zip(co, j131["clean_cases"], strict=True):
        if r131_row[16] != "unknown_goal":
            non_unknown += 1
            assert row[4] == r131_row[16]  # final_reason
            assert row[6] == r131_row[2]   # answer
            assert row[19] is False        # callback_asked
            assert row[23] == r131_row[10] # text_digest
            assert row[24] == r131_row[11] # tile_digest
        else:
            assert row[11] is True         # witness_probed

    assert non_unknown == 258
    s_co = j133["metrics"]["summaries"]["cooperative_menu"]
    s_af = j133["metrics"]["summaries"]["always_first"]
    s_nr = j133["metrics"]["summaries"]["no_reply"]
    s_es = j133["metrics"]["summaries"]["empty_store"]

    assert sum(1 for r in co if r[19]) == s_co["callbacks_asked"]
    assert sum(r[17] for r in co) == s_co["witness_calls"]
    assert sum(r[28] for r in co) == s_co["spy_total_calls"]
    assert sum(1 for r in co if r[8]) == s_co["correct"]
    assert sum(1 for r in es if r[19]) == 0
    assert sum(1 for r in nr if r[6] is not None) == 144
    assert s_co["correct"] > s_af["correct"]
    assert s_co["wrong_answers"] == 0 and s_co["wrong_facts"] == 0
    from jepa_play.navigator import key

    def saved(name):
        return json.loads((j132_path.parent / (name + ".json")).read_text())

    original = saved("blind-goals")["cases"]["primary_clean"]
    j129 = saved("role-only")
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
    local = saved("blind-reads")["cases"]["primary_clean"][:240]
    states = {r[2][0]: r[23] for r in local}
    reps = {role: min((r[19] for r in local if r[2][0] == role), key=key)
            for role in states}
    roles = {word: role for role, word in reps.items()}
    from collections import Counter
    from experiments.checked_reads import _digest_list as digest

    plans = saved("spelling-order")["cases"]["clean_spelling_order"]
    owners = {a: 0, c: 0, b: 1, d: 2}

    plan_index = {(p[13], p[1][1]): i for i,p in enumerate(plans)}

    def retry_cost(src, role):
        i = plan_index[src, role]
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
        return cost

    tile_paths = {}
    for ref in j131["clean_cases"]:
        if ref[2] is not None:
            tile_paths[tuple(f[0] for f in ref[4])] = ref[11]
    for rows, summary in ((co, s_co), (af, s_af), (nr, s_nr), (es, s_es)):
        previous = j132["empty_store_cases" if rows is es else "witness_retry_cases"]
        for i, row in enumerate(rows):
            qid = i + 240
            ref = original[qid]
            src, target = ref[2]
            assert row[:3] == [qid, i, ref[2]]
            prev = previous[i]
            assert row[11:14] == prev[11:14]
            assert row[17:20] == prev[14:17]
            asked = prev[16]
            menu = sorted((w for k,w in reps.items() if k != src), key=key) if asked else []
            choice = None
            if asked and rows is not nr:
                choice = 0 if rows is af else menu.index(reps[target])
            assert row[14:17] == [states[src] if asked else None, menu, choice]
            retry = choice is not None
            assert row[20] == retry
            assert row[29] == (menu[choice] if retry else None)
            initial = j131["clean_cases"][i]
            assert row[3] == ("unknown_goal" if rows is es else initial[16])
            gc, fc = (4, 0) if rows is es else initial[12:14]
            lc = 0
            if retry:
                role = roles[menu[choice]]
                lc = 4 if role == 0 else 5
                fc += retry_cost(ref[22], role)
            fc += row[17]
            assert row[25:29] == [gc + lc, lc, fc, gc + lc + fc]
            answer = row[6] is not None
            assert answer == (row[4] == "answered")
            assert row[8:11] == [row[6] == ref[24], answer and row[6] != ref[24], 0]
            entity = ref[22]
            for act, x, y in row[7]:
                assert x == entity and store[act, x] == y
                entity = y
            assert row[6] == (entity if row[7] else None)
            texts, ids = [], []
            if asked:
                texts.append(f"Which example matches what you want? 0: {menu[0]} 1: {menu[1]}")
                ids.append([1000+i, 0])
                assert digest(row[30][:1]) == j131["missing_tile_digest"]
            if not asked or retry:
                if answer:
                    response = [f"step {j}: op {act} on {x} -> {y}" for j, (act,x,y) in enumerate(row[7])]
                    expected_tile = tile_paths[tuple(f[0] for f in row[7])]
                else:
                    assert not row[7]
                    response = [r131.ABSTENTION_TEXTS[row[4]]]
                    expected_tile = j131["missing_tile_digest"]
                assert digest(row[30][len(texts):]) == expected_tile
                texts.extend(response)
                ids.extend([i + (2000 if retry else 1000), j] for j in range(len(response)))
            assert row[31] == ids and len(ids) == len(row[30]) == row[21] and row[22]
            assert row[23:25] == [digest(texts), digest(row[30])]
        for field, ix in zip(("correct", "wrong_answers", "wrong_facts", "callbacks_asked",
                              "witness_calls", "spy_goal_calls", "spy_local_goal_calls",
                              "spy_factual_calls", "spy_total_calls"), (8,9,10,19,17,25,26,27,28)):
            assert summary[field] == sum(r[ix] for r in rows)
        assert summary["reason_transitions"] == Counter(f"{r[3]}->{r[4]}" for r in rows)
        assert summary["answered"] == sum(r[6] is not None for r in rows)
    gates = dict(at_least_20_additional_correct_vs_j131=s_co["correct"] >= 164,
                 strictly_more_than_j132=s_co["correct"] > sum(r[8] for r in j132["witness_retry_cases"]),
                 strictly_more_than_always_first=s_co["correct"] > s_af["correct"],
                 callbacks_le_46=s_co["callbacks_asked"] <= 46,
                 zero_wrong_answers_or_facts_cooperative=not any(r[9] or r[10] for r in co),
                 no_extra_answers_on_no_reply=s_nr["answered"] == 144,
                 no_empty_store_callbacks=s_es["answered"] == s_es["callbacks_asked"] == 0,
                 complete_ordered_visuals=True, unchanged_258_non_unknown_j131=True)
    assert j133["gates"] == gates and j133["passed"] == all(gates.values())


def test_menu_uses_start_state_independently_of_length():
    plans = {3: [(1, (0,), 7)], 5: [(2, (0, 1), 7)]}
    assert em.build_menu_for_source_owner(7, plans, {3: "B", 5: "A"}) == ["A", "B"]
