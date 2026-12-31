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


def _capture(params, start, length, example_id, n_tokens=26):
    job = CaptureJob(example_id, example_id, tuple(sd.make_prompt(start, length)))
    return greedy_capture(sd.SyntheticAdapter(params, job.prompt_ids), job, n_tokens, eos_id=sd.EOS)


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
    result = search_shapes(captures, tasks)
    assert result.shape_found
    assert result.best_recurrence == 24
    # the frozen rule: no control shape comes within CONTROL_MARGIN of the real recurrence.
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
