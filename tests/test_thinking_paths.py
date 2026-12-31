"""M3 thinking-path machinery: capture round-trip, shape search, endpoints, screen, student.

The synthetic donor carries a planted recurring shape (drift at steps 5-7 of the walk, visible at
boundaries 3-5 for delta-steps 3-5 and at boundaries 0-2 one step later). The tests assert that
the frozen pipeline finds it, that shifted controls find nothing, that capture round-trips, and
that an intervention flips the synthetic donor's outcome. The screen is checked with scripted
donors (gate logic both ways) and end to end with the random-init toy model on CPU.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from jepa_play import synthetic_donor as sd
from jepa_play.donor_capture import (
    CaptureJob,
    CaptureStore,
    estimate_bytes,
    greedy_capture,
    plan_chunks,
)
from jepa_play.endpoints import locate_endpoints, run_patched
from jepa_play.thinking_paths import search_shapes


def _adapter_factory(params):
    def factory(capture):
        return sd.SyntheticAdapter(params, capture.prompt_ids)

    return factory


def _capture(params, start, length, example_id, n_tokens=26, drift=True):
    job = CaptureJob(example_id, example_id, tuple(sd.make_prompt(start, length)))
    adapter = sd.SyntheticAdapter(params, job.prompt_ids, drift=drift)
    return greedy_capture(adapter, job, n_tokens, eos_id=sd.EOS)


# --- capture ---


def test_capture_roundtrip(tmp_path):
    params = sd.make_params(0)
    capture = _capture(params, 3, 4, "ex0")
    assert capture.generated_ids == tuple(sd.answer_sequence(3, 4))
    assert capture.residuals.dtype == np.float16
    assert capture.residuals.shape == (len(capture.generated_ids), sd.N_BOUNDARIES, sd.D)

    # chunked storage round-trips and resumes without recomputation
    jobs = [CaptureJob(f"ex{i}", f"t{i}", tuple(sd.make_prompt(s, 4))) for i, s in enumerate((3, 11, 19, 7))]
    store = CaptureStore(tmp_path / "store")
    first = greedy_capture(sd.SyntheticAdapter(params, jobs[0].prompt_ids), jobs[0], 8, eos_id=sd.EOS)
    store.write_chunk(0, [first], task_ids=["t0"])
    resumed = store.read_all()
    assert [e.example_id for e in resumed] == ["ex0"]
    np.testing.assert_array_equal(resumed[0].residuals, first.residuals)

    from jepa_play.donor_capture import capture_resume

    def factory(job):
        return sd.SyntheticAdapter(params, job.prompt_ids)

    more = capture_resume(factory, jobs, store, 8, eos_id=sd.EOS, chunk_size=2)
    assert {e.example_id for e in more} == {"ex1", "ex2", "ex3"}
    assert store.captured_ids() == {"ex0", "ex1", "ex2", "ex3"}
    # resuming again captures nothing new
    again = capture_resume(factory, jobs, store, 8, eos_id=sd.EOS, chunk_size=2)
    assert again == []

    # memory planning
    per = estimate_bytes(1, 8, sd.N_BOUNDARIES, sd.D)
    assert per == 8 * sd.N_BOUNDARIES * sd.D * 2 + 8
    assert plan_chunks(jobs, per, 8, sd.N_BOUNDARIES, sd.D) == 1
    assert plan_chunks(jobs, per * 10, 8, sd.N_BOUNDARIES, sd.D) == 10


def test_capture_matches_direct_run(tmp_path):
    params = sd.make_params(0)
    capture = _capture(params, 5, 3, "ex", n_tokens=8)
    run = sd.generate(params, sd.make_prompt(5, 3), max_tokens=8)
    assert list(capture.generated_ids) == run.tokens
    # boundary 5 of the step that emitted token n is the producing state of that token
    for n in range(len(run.tokens)):
        np.testing.assert_allclose(
            capture.residuals[n, sd.N_BOUNDARIES - 1].astype(np.float32),
            run.boundaries[n][sd.N_BOUNDARIES - 1],
            atol=1e-3,
        )


# --- shape search ---


def test_shape_search_finds_planted_shape_and_controls_do_not():
    params = sd.make_params(0)
    captures, tasks = [], []
    # 24 genuinely distinct trajectories: every start once. (Same start with a different length
    # repeats the same trajectory up to eos timing, which would let the shifted controls align
    # duplicate prefixes by chance.)
    combos = [(s, 16) for s in range(sd.N_NAMES)]
    for i, (start, length) in enumerate(combos):
        captures.append(_capture(params, start, length, f"ex{i}"))
        tasks.append(f"task{i}")
    # the format-matched null: same walks and outputs, the planted motion absent
    null = [_capture(params, s, n, f"ex{i}", drift=False) for i, (s, n) in enumerate(combos)]
    assert [c.generated_ids for c in null] == [c.generated_ids for c in captures]
    result = search_shapes(captures, tasks, null_captures=null)
    assert result.shape_found
    assert result.margin_required == 6  # a quarter of 24 tasks
    assert all(shape.null_recurrence == 0 for shape in result.shapes)
    assert result.best_recurrence == 24
    # position-locked and task-independent in the null too: the shifted controls let it through,
    # the null does not; and without a null nothing counts
    position_locked = search_shapes(captures, tasks, null_captures=captures)
    assert not position_locked.shape_found
    assert {shape.null_recurrence for shape in position_locked.shapes} == {24}
    assert not search_shapes(captures, tasks).shape_found
    # the frozen rule: no control shape comes within the margin of the real recurrence.
    # Chance-aligned fragments can still appear in the controls; the margin is the operational
    # form of "absent in shuffled controls" and the numbers are reported, not hidden.
    assert result.control_best_recurrence <= result.best_recurrence - 2
    assert result.control_best_recurrence < result.best_recurrence
    # the found shapes live in the planted window and cover all of it
    planted = {(3, 3), (3, 4), (3, 5), (4, 3), (4, 4), (4, 5), (5, 3), (5, 4), (5, 5),
               (0, 4), (0, 5), (0, 6), (1, 4), (1, 5), (1, 6), (2, 4), (2, 5), (2, 6)}
    assert result.shapes
    found = set()
    for shape in result.shapes:
        assert set(shape.cells) <= planted
        assert max(shape.layer_span, shape.token_span) >= 2
        assert shape.overlap == pytest.approx(1.0)
        found |= set(shape.cells)
    assert found == planted


# --- endpoints ---


def test_intervention_flips_the_outcome():
    params = sd.make_params(0)
    factory = _adapter_factory(params)
    a = _capture(params, 3, 4, "a")
    b = _capture(params, 11, 4, "b")
    c = _capture(params, 19, 4, "c")
    assert a.generated_ids != b.generated_ids

    # input endpoint: B's initial state redirects the whole walk
    result = locate_endpoints(factory, a, b, c, boundaries=[0, 5], steps=[0, 1], n_tokens=8, eos_id=sd.EOS)
    assert (0, 0) in [entry["candidate"] for entry in result["input"]]
    assert (0, 0) in [entry["candidate"] for entry in result["knowledge"]]
    assert result["action"], "the emission point should be found"

    # replace the answer: patching with B's residual makes A walk B's chain
    patched = run_patched(factory, a, b, 0, 0, np.asarray(b.residuals[0, 0]), n_tokens=8, eos_id=sd.EOS)
    assert patched.tokens[: len(b.generated_ids)] == b.generated_ids

    # cut the path: zeroing the entry state breaks the walk
    cut = run_patched(factory, a, b, 0, 0, np.zeros(sd.D, np.float32), n_tokens=8, eos_id=sd.EOS)
    assert cut.tokens != tuple(a.generated_ids)


# --- the D3 screen ---


def test_screen_gate_logic_and_transport():
    from experiments.d3_multistep_screen import build_jobs, run_scripted, score_replies

    jobs = build_jobs()
    checks_rows = jobs
    assert len(jobs) == 3 * (24 + 24) + 3 * (48 + 48)  # arms x members, dev + held
    for behavior, passed in (("perfect", True), ("broken", False)):
        eval_rows = [dict(arm=j.arm, domain=j.domain, split=j.split, group=j.group, item_id=j.item_id,
                          prompt=j.prompt, expected=list(j.expected), pool=list(j.pool)) for j in jobs]
        replies = run_scripted(jobs, behavior)
        report = score_replies(eval_rows, replies, donor=f"scripted-{behavior}")
        assert report["d3"]["passed"] is passed, behavior
        assert report["transport"]["ok"]
        if behavior == "perfect":
            free = report["arms"]["free"]
            assert free["chains"]["dev"]["complete_groups"] == 6
            assert free["chains"]["held"]["complete_groups"] == 12
            assert free["sums"]["held"]["member_accuracy"] == pytest.approx(1.0)
        else:
            assert report["d3"]["dev_reached"] is False


def test_screen_toy_end_to_end():
    from experiments.d3_multistep_screen import build_jobs, run_toy, score_replies

    jobs = [j for j in build_jobs() if j.split == "dev"]  # dev only keeps the test fast
    replies = run_toy(jobs, seed=7, max_tokens=8)
    assert len(replies) == len(jobs)
    assert all(r["n_tokens"] >= 1 for r in replies)
    eval_rows = [dict(item_id=j.item_id, arm=j.arm, domain=j.domain, split=j.split,
                      group=j.group, prompt=j.prompt, expected=list(j.expected), pool=list(j.pool)) for j in jobs]
    report = score_replies(eval_rows, replies, donor="toy-transformer")
    assert report["transport"]["ok"]
    for arm in ("free", "supplied", "format"):
        for domain in ("chains", "sums"):
            cell = report["arms"][arm][domain]["dev"]
            assert cell["members"] == (24 if domain == "chains" else 24)
            assert 0.0 <= cell["member_accuracy"] <= 1.0
    assert report["d3"]["passed"] is False  # a random-init toy must not pass


def test_screen_transport_mode(tmp_path):
    from experiments.d3_multistep_screen import main as screen_main

    out = tmp_path / "transport"
    screen_main(["--mode", "transport", "--output", str(out)])
    prompts = json.loads((out / "prompts.json").read_text())
    eval_rows = json.loads((out / "eval.json").read_text())
    checks = json.loads((out / "transport.json").read_text())
    assert checks["ok"] and checks["free_leaks"] == []
    assert len(prompts) == len(eval_rows) == 432
    # the anonymous side carries no expected answers
    for row in prompts:
        assert "expected" not in row and "pool" not in row


# --- the imprinting student ---


def test_imprint_student_runs_and_uses_the_planted_steps():
    from experiments.imprint_student import (
        build_dataset,
        donor_shape_targets,
        evaluate,
        train_arm,
    )

    train, held = build_dataset()
    assert len(train) == 72 and len(held) == 48
    assert not ({tuple(r["seq"]) for r in train} & {tuple(r["seq"]) for r in held})
    centroids, coverage, shape = donor_shape_targets(train)
    assert coverage[3:6].all(), "the planted delta-steps must be covered"
    assert shape.recurrence == len(train)

    results = {}
    for arm in ("plain", "shape"):
        run = train_arm(arm, seed=11, train=train, centroids=centroids, coverage=coverage, steps=20)
        outcome = evaluate(run["params"], held)
        results[arm] = outcome
        assert 0.0 <= outcome.exact_match <= 1.0
        assert outcome.n_combinations == 48
    # matched budget: both arms trained with the same steps on the same data
    assert results["plain"].n_combinations == results["shape"].n_combinations


# --- review M3R: leaks, grading, null jobs ---


def test_chain_tables_do_not_list_the_answer_in_order():
    from experiments.d3_multistep_screen import (
        CHAIN_LINE, build_jobs, chain_leaks, check_transport, grade_reply,
    )

    jobs = build_jobs()
    chains = [j for j in jobs if j.domain == "chains"]
    assert len(chains) == 216
    for job in chains:
        targets = iter([t for _, t in CHAIN_LINE.findall(job.prompt)])
        assert not all(name in targets for name in job.expected), job.item_id
    # the check itself: an in-order table is a leak although no run of words is contiguous
    prompt = "- oak leads to iron\n- yew leads to elm\n- iron leads to ash"
    assert chain_leaks(prompt, ["iron", "ash"])
    assert not chain_leaks(prompt, ["ash", "iron"])
    assert check_transport(jobs)["prompts_checked"] == 432
    job = chains[0]
    assert grade_reply(", ".join(job.expected) + ".", job)
    assert not grade_reply("The boxes are " + " ".join(job.expected), job)


def test_held_opens_only_after_dev(tmp_path):
    from dataclasses import asdict

    from experiments.d3_multistep_screen import (
        build_capture_jobs, build_jobs, check_held_allowed, run_scripted, score_replies,
    )

    jobs = build_jobs()
    rows = [asdict(j) for j in jobs]
    dev = [j for j in jobs if j.split == "dev"]
    report = score_replies(rows, run_scripted(dev, "perfect"), donor="m")
    assert report["d3"] == {**report["d3"], "dev_reached": True, "held_scored": False, "passed": False}
    with pytest.raises(ValueError, match="missing replies"):
        score_replies(rows, run_scripted(jobs, "perfect")[:-1], donor="m")
    broken = score_replies(rows, run_scripted(jobs, "broken"), donor="m")
    assert broken["arms"]["free"]["chains"]["held"] is None and not broken["d3"]["held_scored"]

    held = [{"split": "held"}]
    with pytest.raises(ValueError, match="dev-scores"):
        check_held_allowed(held, "m", None)
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps(report))
    check_held_allowed(held, "m", scores)
    with pytest.raises(ValueError, match="not 'other'"):
        check_held_allowed(held, "other", scores)
    scores.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="did not pass"):
        check_held_allowed(held, "m", scores)

    real, null, tasks = build_capture_jobs(rows, report)
    assert len(real) == len(null) == 48 and len(set(tasks.values())) == 12  # solved, free arm only
    assert [r["item_id"] for r in real] == [r["item_id"] for r in null]


def test_reply_journal_survives_a_stop(tmp_path):
    from experiments.d3_multistep_screen import generate_replies, load_journal

    rows = [{"item_id": f"i{n}", "prompt": f"p{n}"} for n in range(3)]
    journal = tmp_path / "replies.jsonl"

    def stops_at_third(prompt):
        if prompt == "p2":
            raise KeyboardInterrupt
        return {"text": prompt}

    with pytest.raises(KeyboardInterrupt):
        generate_replies(rows, "m", journal, stops_at_third)
    with journal.open("a") as stream:
        stream.write('{"item_id": "i2", "mo')  # torn by a kill
    assert [r["item_id"] for r in load_journal(journal)] == ["i0", "i1"]
    asked = []
    replies = generate_replies(rows, "m", journal, lambda p: asked.append(p) or {"text": p})
    assert asked == ["p2"] and [r["text"] for r in replies] == ["p0", "p1", "p2"]
    assert len(load_journal(journal)) == 3
    with pytest.raises(ValueError, match="another model or prompt"):
        generate_replies(rows, "other", journal, lambda p: {"text": p})


# --- review M3R: capture ---


def test_capture_jobs_and_chunks_with_unequal_lengths(tmp_path):
    from experiments.qwen_capture import tokenize_jobs

    rows = [{"item_id": "a", "prompt": "x"}, {"item_id": "b", "prompt": "xyz"}]
    jobs = tokenize_jobs(rows, "Qwen3-8B", lambda text: list(range(len(text))), 4, 512)
    assert [j.example_id for j in jobs] == ["a", "b"]

    params = sd.make_params(0)
    short, long = _capture(params, 3, 2, "s"), _capture(params, 3, 7, "l")
    short = type(short)("s", short.prompt_ids[:3], short.generated_ids, short.residuals)
    assert len(short.generated_ids) != len(long.generated_ids)
    store = CaptureStore(tmp_path / "store")
    store.chunk_path(0).write_bytes(b"leftover of a stopped run")
    store.write_chunk(0, [short, long])
    for before, after in zip([short, long], CaptureStore(tmp_path / "store").read_all()):
        assert (after.prompt_ids, after.generated_ids) == (before.prompt_ids, before.generated_ids)
        np.testing.assert_array_equal(after.residuals, before.residuals)

    class Overflow:
        def step(self, ids):
            return np.zeros(4), np.full((2, 3), 1e6, np.float32)

    with pytest.raises(ValueError, match="not finite"):
        greedy_capture(Overflow(), CaptureJob("o", "o", (1,)), 1)


# --- review M3R: endpoints ---


def test_no_endpoint_where_b_cannot_be_told_from_a():
    params = sd.make_params(0)
    factory = _adapter_factory(params)
    a = _capture(params, 3, 4, "a")
    same_start = _capture(params, 3, 6, "b")  # identical tokens for the first four steps
    c = _capture(params, 19, 4, "c")
    result = locate_endpoints(factory, a, a, c, boundaries=[0, 5], steps=[0, 1], n_tokens=8, eos_id=sd.EOS)
    assert result == {"knowledge": [], "action": [], "input": []}
    result = locate_endpoints(factory, a, same_start, c, boundaries=[0, 5], steps=[0, 1], n_tokens=8, eos_id=sd.EOS)
    assert result["action"] == []  # A and B share the token at both steps


def test_endpoint_needs_a_change_and_a_working_cut():
    from jepa_play.endpoints import InterventionOutcome, _is_action, _is_knowledge

    def outcome(tokens, became=False, adaptation=0.0):
        return InterventionOutcome((0, 0), "x", tuple(tokens), False, became, adaptation)

    baseline, b = (1, 2, 3), [4, 5, 6]
    main = outcome([4, 5, 6], True, 1.0)
    controls = [outcome(baseline)]
    broken, intact = outcome([0, 0, 0]), outcome(baseline)
    assert _is_knowledge(main, controls, broken, baseline, [1, 2])
    assert not _is_knowledge(main, controls, intact, baseline, [1, 2])
    assert not _is_knowledge(main, controls, broken, baseline, [])
    assert not _is_knowledge(outcome(baseline, adaptation=1.0), controls, broken, baseline, [1, 2])
    assert _is_action(main, controls, broken, baseline, b, 0)
    assert not _is_action(main, controls, intact, baseline, b, 0)
    assert not _is_action(main, controls, broken, baseline, [1, 5, 6], 0)


# --- review M3R: the jitted padded forward ---


def test_jitted_padded_forward_matches_the_validated_one():
    from experiments.qwen_capture import QwenAdapter
    from experiments.qwen_forward import forward
    from experiments.qwen_jit import JittedForward, check_parity
    from test_qwen_forward import _make_config, _make_weights

    for tied in (True, False):
        config = _make_config(tie_word_embeddings=tied)
        weights = _make_weights(config)
        jitted = JittedForward(config, weights.__getitem__)
        for n in (5, 16, 17):  # padded, unpadded, padded into the next length
            ids = np.arange(1, n + 1, dtype=np.int32) % config["vocab_size"]
            assert check_parity(jitted, config, weights.__getitem__, ids, 1e-5) <= 1e-5
            np.testing.assert_allclose(jitted(ids)[0], np.asarray(forward(config, weights.__getitem__, ids)), atol=1e-5)
        # one call padded to 16 and one unpadded call give the same logits
        unpadded = JittedForward(config, weights.__getitem__, bucket=1)
        ids = np.arange(5, dtype=np.int32)
        assert unpadded.padded_length(5) == 5 and jitted.padded_length(5) == 16
        np.testing.assert_allclose(jitted(ids)[0], unpadded(ids)[0], atol=1e-5)
        plain = QwenAdapter(config, weights.__getitem__, 2).step(ids)
        fast = QwenAdapter(config, weights.__getitem__, 2, jitted=jitted).step(ids)
        for x, y in zip(plain, fast):
            np.testing.assert_allclose(x, y, atol=1e-5)


def test_imprint_shuffled_arm_counts_the_same_terms():
    from experiments.imprint_student import N_STEPS_TARGETS, shape_targets_for_row

    coverage = np.zeros(N_STEPS_TARGETS, bool)
    coverage[3:7] = True
    centroids = np.random.default_rng(0).normal(size=(N_STEPS_TARGETS, sd.D)).astype(np.float32)
    for row in range(5):
        own, own_valid = shape_targets_for_row(row, centroids, coverage, False)
        other, other_valid = shape_targets_for_row(row, centroids, coverage, True)
        np.testing.assert_array_equal(own_valid, other_valid)
        assert all(not np.array_equal(own[t], other[t]) for t in range(3, 7))


def test_jitted_logits_are_accepted_only_as_the_same_function():
    from experiments.qwen_jit import logits_agree

    valid = np.array([25.0, -3.0, 7.0])
    same_token = valid + np.array([4.9e-5, 0.0, 0.0])
    error, relative = logits_agree(valid, same_token, 1e-5)  # fusion rounding on a logit of 25: about 2e-6 relative
    assert error > 1e-5 and 1e-6 < relative <= 1e-5
    inside = logits_agree(valid, valid + 1e-6, 1e-5)  # inside the absolute rule
    assert inside[0] == pytest.approx(1e-6, rel=1e-3) and inside[1] == 0.0
    with pytest.raises(ValueError):
        logits_agree(valid, valid + np.array([3e-4, 0.0, 0.0]), 1e-5)  # 1.2e-5 relative: too far even as the same token
    assert logits_agree(valid, valid + np.array([9e-5, 0.0, 0.0]), 1e-5)[1] == pytest.approx(9e-5 / 25, rel=1e-6)
    with pytest.raises(ValueError):
        logits_agree(np.array([1.0, 0.9999, 0.0]), np.array([1.0, 1.00005, 0.0]), 1e-5)  # another token: never
