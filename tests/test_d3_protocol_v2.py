"""Protocol v2 of the D3 screen: the answer is started in the prompt and the reply is read for content.

The protocol is written in orch/handbacks/M3D.md before any v2 donor run. These tests pin its nulls over the
whole transport and keep v1 unchanged.
"""
import re

import pytest

from experiments import d3_multistep_screen as screen


@pytest.fixture(scope="module")
def v1():
    return screen.build_jobs(screen.SEED, "v1")


@pytest.fixture(scope="module")
def v2():
    return screen.build_jobs(screen.SEED, "v2")


def pairs(v1, v2):
    by_id = {job.item_id: job for job in v2}
    return [(job, by_id[job.item_id]) for job in v1]


def letter_values(prompt):
    return re.findall(r"^([a-p])=(\d)$", prompt, re.MULTILINE)


def test_v1_is_the_default_and_is_unchanged(v1, v2):
    assert [job.prompt for job in screen.build_jobs(screen.SEED)] == [job.prompt for job in v1]
    assert len(v1) == len(v2) == 432
    # the shapes the real donors produced under v1 still fail v1's rule
    job = screen.Job("x", "free", "chains", "dev", "g", "Trace the chain that starts at opal.", ("yew", "vale"), ())
    assert screen.grade_reply("opal yew vale", job) is False
    assert screen.grade_reply_v2("opal yew vale", job) is True


def test_v2_prompt_starts_the_answer_and_gives_nothing(v1, v2):
    reshuffled = 0
    for before, after in pairs(v1, v2):
        body = after.prompt[: len(before.prompt)]
        if before.domain == "chains" and body != before.prompt:
            reshuffled += 1
            # the same lines in another order: nothing added, nothing removed
            assert sorted(screen.CHAIN_LINE.findall(body)) == sorted(screen.CHAIN_LINE.findall(before.prompt))
        else:
            assert body == before.prompt
        suffix = after.prompt[len(body):]
        expected = [str(x) for x in after.expected]
        if after.domain == "chains":
            start = screen.chain_start(before.prompt)
            assert suffix == f"\nAnswer: {start}"
            assert start not in expected and not any(box in suffix for box in expected)
        else:
            assert suffix.startswith("\nRunning totals:\n") and suffix.endswith(" = ")
            assert not any(ch.isdigit() for ch in suffix)
            assert suffix.splitlines()[-1][0] == screen.SUM_WORD.search(before.prompt).group(1)[0]
    assert reshuffled > 0
    checks = screen.check_transport(v2)
    assert checks["ok"], checks


def test_v2_chain_rule_reads_the_donors_shapes(v2):
    job = next(j for j in v2 if j.domain == "chains" and j.arm == "free" and j.split == "dev")
    start, expected = screen.chain_start(job.prompt), list(job.expected)
    other = next(name for name in job.pool if name not in expected and name != start)
    line_form = "\n".join(f"{a} leads to {b}" for a, b in zip([start] + expected[:-1], expected))
    right = {
        "bare": " ".join(expected),
        "start box first": f"{start} " + " ".join(expected),
        "link words": " leads to ".join(expected),
        "line by line": line_form + f"\n{expected[-1]} has no further link",
        "a box past the end": " ".join(expected) + f" {other}",
    }
    wrong = {
        "one wrong link": " ".join(expected[:-1] + [other]),
        "first link skipped": " ".join(expected[1:]),
        "nothing": "I cannot tell",
    }
    for name, reply in right.items():
        assert screen.grade_reply_v2(reply, job), name
    for name, reply in wrong.items():
        assert not screen.grade_reply_v2(reply, job), name


def table_order_passes(jobs):
    passed = 0
    for job in jobs:
        if job.domain != "chains":
            continue
        lines = "\n".join(m.group(0) for m in screen.CHAIN_LINE.finditer(job.prompt))
        targets = " ".join(t for _, t in screen.CHAIN_LINE.findall(job.prompt))
        sources = " ".join(s for s, _ in screen.CHAIN_LINE.findall(job.prompt))
        start = screen.chain_start(job.prompt)
        for reply in (lines, targets, sources):
            passed += screen.grade_reply_v2(reply, job)
            passed += screen.grade_reply_v2(f"{start} {reply}", job)
    return passed


def test_v2_null_table_order_fails_every_chain_item(v1, v2):
    """Naming the lines, the targets or the sources in table order is not a chain. The v1 transport let 42 of
    1,296 such readings pass (some tables listed the chain's links one after another); v2 reshuffles those."""
    assert table_order_passes(v1) == 42
    assert table_order_passes(v2) == 0


def test_v2_sum_rule_reads_lines_and_bare_lists(v2):
    job = next(j for j in v2 if j.domain == "sums" and j.arm == "free" and j.split == "dev")
    totals = [int(x) for x in job.expected]
    word = screen.SUM_WORD.search(job.prompt).group(1)
    lines, expression = [], ""
    for letter, subtotal in zip(word, totals):
        expression = letter if not expression else f"{expression} + {letter}"
        lines.append(f"{expression} = {subtotal}")
    running = "\n".join(lines)
    values = dict(letter_values(job.prompt))
    shown, expression = [], ""
    for index, (letter, subtotal) in enumerate(zip(word, totals)):
        expression = letter if not expression else f"{expression} + {letter}"
        operands = f"{totals[index - 1]} + {values[letter]} = " if index else ""
        shown.append(f"{expression} = {operands}{subtotal}")
    right = {
        "bare": " ".join(map(str, totals)),
        "bare, last total said again": " ".join(map(str, totals + totals[-1:])),
        "line by line": running,
        "line by line with the summary": running + f"\n\nThe value of the word is {totals[-1]}.",
        "operands before each total, the 4B's form": "\n".join(shown),
    }
    wrong = {
        "one total off": " ".join(str(t + 1) for t in totals),
        "last total missing": " ".join(map(str, totals[:-1])),
        "letter values, one per line": "\n".join(f"{letter}={value}" for letter, value in letter_values(job.prompt)),
    }
    for name, reply in right.items():
        assert screen.grade_reply_v2(reply, job), name
    for name, reply in wrong.items():
        assert not screen.grade_reply_v2(reply, job), name


def test_v2_null_restatement_fails_every_sum_item(v2):
    passed = 0
    for job in v2:
        if job.domain != "sums":
            continue
        table = "\n".join(f"{letter}={value}" for letter, value in letter_values(job.prompt))
        passed += screen.grade_reply_v2(table, job)
        passed += screen.grade_reply_v2("We are given letter values:\n" + table, job)
        passed += screen.grade_reply_v2(" ".join(f"{letter}={value}" for letter, value in letter_values(job.prompt)), job)
    assert passed == 0


def test_v2_agrees_with_v1_on_bare_replies(v2):
    rows = [screen.asdict(job) for job in v2]
    replies = screen.run_scripted(v2, "perfect")
    for reply, job in zip(replies, v2):
        assert screen.grade_reply(reply["text"], job) == screen.grade_reply_v2(reply["text"], job) is True
    report = screen.score_replies(rows, replies, donor="scripted", protocol="v2")
    assert report["protocol"] == "v2" and report["d3"]["dev_reached"] and report["d3"]["passed"]
    for arm in screen.ARMS:
        for domain in screen.DOMAINS:
            for split in screen.SPLITS:
                cell = report["arms"][arm][domain][split]
                assert cell["exact"] == cell["correct"] == cell["members"]


def test_v2_grading_does_not_rescue_a_wrong_model(v2):
    rows = [screen.asdict(job) for job in v2]
    replies = screen.run_scripted(v2, "broken")
    report = screen.score_replies(rows, replies, donor="scripted", protocol="v2")
    assert not report["d3"]["dev_reached"]
    assert all(report["arms"][arm][domain]["dev"]["correct"] == 0 for arm in screen.ARMS for domain in screen.DOMAINS)


def test_score_refuses_an_eval_file_of_the_other_protocol(v1, v2):
    with pytest.raises(ValueError, match="not a v2 prompt"):
        screen.score_replies([screen.asdict(j) for j in v1], screen.run_scripted(v1, "perfect"), donor="x", protocol="v2")
    with pytest.raises(ValueError, match="not a v1 prompt"):
        screen.score_replies([screen.asdict(j) for j in v2], screen.run_scripted(v2, "perfect"), donor="x", protocol="v1")


def test_stop_reason_is_v2_only():
    # one link per line stays whole; a blank line ends the reply
    assert screen.stop_reason(" leads to yew\nyew leads to vale", "chains", "v2") is None
    assert screen.stop_reason(" leads to yew\nyew leads to vale\n", "chains", "v2") is None
    assert screen.stop_reason(" leads to yew\nyew leads to vale\n\nSo the", "chains", "v2") == "blank"
    assert screen.stop_reason("2\nl + h = ", "sums", "v2") is None
    assert screen.stop_reason("2\nl = 8\n\n", "sums", "v2") == "blank"
    assert screen.stop_reason("yew vale\n\n", "chains", "v1") is None
    assert screen.stop_reason("2\n\n", "sums", "v1") is None


def test_v2_null_alphabetical_order_fails_every_chain_item(v2):
    """The names of a table in alphabetical order are a property of the names: no reshuffle could hide them."""
    passed = 0
    for job in v2:
        if job.domain != "chains":
            continue
        start = screen.chain_start(job.prompt)
        names = sorted(name for pair in screen.CHAIN_LINE.findall(job.prompt) for name in pair)
        passed += screen.grade_reply_v2(" ".join(names), job)
        passed += screen.grade_reply_v2(f"{start} " + " ".join(n for n in names if n != start), job)
    assert passed == 0
