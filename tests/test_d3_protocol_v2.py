"""Protocol v2 of the D3 screen (v2.1): the answer is started in the assistant turn and read for content.

The protocol is written in orch/handbacks/M3D.md before any v2.1 donor run. These tests pin its nulls over the
whole transport and keep v1 unchanged.
"""
import json
import re

import pytest

from experiments import d3_multistep_screen as screen

KEYS = ("item_id", "arm", "domain", "split", "group", "prompt", "expected", "pool", "prefix")
KINDS = ("forward", "reversed", "rotated")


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


def table_of(job):
    return dict(screen.CHAIN_LINE.findall(job.prompt))


def readings_of(job):
    return screen.table_readings(table_of(job), screen.chain_start(job.prompt))


def passes_by_kind(jobs):
    counts = {kind: 0 for kind in KINDS}
    for job in jobs:
        if job.domain != "chains":
            continue
        start = screen.chain_start(job.prompt)
        for index, reading in enumerate(readings_of(job)):
            for lead in ("", f"{start} "):
                counts[KINDS[index % 3]] += screen.grade_reply_v2(f"{lead}{reading}", job)
    return counts


def first(jobs, domain, arm="free", split="dev"):
    return next(j for j in jobs if j.domain == domain and j.arm == arm and j.split == split)


def test_v1_is_the_default_and_is_unchanged(v1, v2):
    assert [job.prompt for job in screen.build_jobs(screen.SEED)] == [job.prompt for job in v1]
    assert all(job.prefix == "" for job in v1)
    assert len(v1) == len(v2) == 432
    # the shapes the real donors produced under v1 still fail v1's rule
    job = screen.Job("x", "free", "chains", "dev", "g", "Trace the chain that starts at opal.", ("yew", "vale"), ("yew", "vale", "opal"))
    assert screen.grade_reply("opal yew vale", job) is False
    assert screen.grade_reply_v2("yew vale", job) is True


def test_v2_rows_carry_the_prefix_and_v1_prompts(v1, v2):
    """The user turn is v1's, except where a content rule could read the answer off the table: the lines are
    reshuffled, a variant is rewired otherwise, or the instance is drawn again (its names spelled the answer)."""
    base_v1 = {(job.split, job.group): job for job in v1 if job.domain == "chains" and job.arm == "free" and "-r" not in job.item_id}
    kinds = {"lines reshuffled": 0, "a variant rewired otherwise": 0, "instance drawn again": 0}
    for before, after in pairs(v1, v2):
        assert after.prefix == screen.answer_prefix(after.prompt, after.domain)
        assert not any(str(x) in after.prefix for x in after.expected)  # nothing of the answer
        if after.domain == "chains":
            # v2.2: no trailing space; the donor writes the space before the next name itself (M3D2R B2)
            assert after.prefix == screen.chain_start(after.prompt)
            assert not after.prefix.endswith(" ")
        if after.domain == "sums":
            assert after.prompt == before.prompt and after.expected == before.expected
            assert re.search(r"^[a-p] = $", after.prefix) and not any(ch.isdigit() for ch in after.prefix)
            continue
        assert sorted(after.pool) == sorted({name for pair in screen.CHAIN_LINE.findall(after.prompt) for name in pair})
        if after.prompt == before.prompt:
            continue
        if sorted(screen.CHAIN_LINE.findall(after.prompt)) == sorted(screen.CHAIN_LINE.findall(before.prompt)):
            assert after.expected == before.expected
            kinds["lines reshuffled"] += 1
        elif sorted(after.pool) == sorted(before.pool):
            kinds["a variant rewired otherwise"] += 1
        else:
            base = base_v1[(before.split, before.group)]
            assert screen.name_order_reads(table_of(base), screen.chain_start(base.prompt), base.expected), (before.split, before.group)
            kinds["instance drawn again"] += 1
    assert kinds["lines reshuffled"] > 0 and kinds["instance drawn again"] > 0, kinds
    checks = screen.check_transport(v2)
    assert checks["ok"], checks


def test_v2_chain_rule_reads_ordinary_shapes(v2):
    job = first(v2, "chains")
    start, expected = screen.chain_start(job.prompt), list(job.expected)
    other = next(name for name in job.pool if name not in expected and name != start)
    line_form = "\n".join(f"{a} leads to {b}" for a, b in zip([start] + expected[:-1], expected))
    right = {
        "bare": " ".join(expected),
        "start box first": f"{start} " + " ".join(expected),
        "answer label": "Answer: " + " ".join(expected),
        "answer label and start box": f"Answer: {start} " + " ".join(expected),
        "prose": f"The chain is: {', '.join(expected)}",
        "then": f"{start}, then " + ", then ".join(expected),
        "which": f"{start} leads to {expected[0]}, which leads to " + ", which leads to ".join(expected[1:]),
        "numbered list": "\n".join(f"{i}. {box}" for i, box in enumerate(expected, 1)),
        "link words": " leads to ".join(expected),
        "line by line": line_form + f"\n{expected[-1]} has no further link",
        "a box past the end": " ".join(expected) + f" {other}",
    }
    later = next(name for name in job.pool if name not in expected and name != start)
    wrong = {
        "one wrong link": " ".join(expected[:-1] + [other]),
        "first link skipped": " ".join(expected[1:]),
        "a later name in the chain": " ".join(expected[:-1] + [later]),
        "nothing": "I cannot tell",
        "last box missing": " ".join(expected[:-1]) + f" leads to {other}",
    }
    for name, reply in right.items():
        assert screen.grade_reply_v2(reply, job), name
    for name, reply in wrong.items():
        assert not screen.grade_reply_v2(reply, job), name


def test_v2_null_table_readings_fail_every_chain_item(v1, v2):
    """Naming the table's lines, targets or sources passes nowhere under v2.1: forward, reversed or rotated to
    the start box's line. On the v1 transport some of each pass, which is why the v2 transport reshuffles."""
    before = passes_by_kind(v1)
    after = passes_by_kind(v2)
    assert all(count > 0 for count in before.values()), before
    assert all(count == 0 for count in after.values()), (before, after)


def test_v2_null_alphabetical_order_fails_every_chain_item(v2):
    """The names of a table in alphabetical order are a property of the names: no reshuffle could hide them."""
    passed = 0
    for job in v2:
        if job.domain != "chains":
            continue
        start = screen.chain_start(job.prompt)
        names = sorted(name for pair in screen.CHAIN_LINE.findall(job.prompt) for name in pair)
        passed += screen.grade_reply_v2(" ".join(names), job)
        passed += screen.grade_reply_v2(" ".join(names[::-1]), job)
        passed += screen.grade_reply_v2(f"{start} " + " ".join(n for n in names if n != start), job)
    assert passed == 0


def test_v2_sum_rule_reads_lines_and_bare_lists(v2):
    job = first(v2, "sums")
    totals = [int(x) for x in job.expected]
    word = screen.SUM_WORD.search(job.prompt).group(1)
    values = dict(letter_values(job.prompt))
    lines, expression = [], ""
    for letter, subtotal in zip(word, totals):
        expression = letter if not expression else f"{expression} + {letter}"
        lines.append(f"{expression} = {subtotal}")
    running = "\n".join(lines)
    shown, expression = [], ""
    for index, (letter, subtotal) in enumerate(zip(word, totals)):
        expression = letter if not expression else f"{expression} + {letter}"
        shown.append(f"{expression} = {subtotal}" if not index else f"{expression} = {totals[index - 1]} + {values[letter]} = {subtotal}")
    arrows = "\n".join(
        f"{letter} = {values[letter]}" + (f" \u2192 {totals[index - 1]} + {values[letter]} = {subtotal}" if index else "")
        for index, (letter, subtotal) in enumerate(zip(word, totals))
    )
    right = {
        "bare list continuing the prefix": " ".join(map(str, totals)),
        "bare list on the next line": "\n" + " ".join(map(str, totals)),
        "one total per line": "\n".join(map(str, totals)),
        "bare list, last total said again": " ".join(map(str, totals + totals[-1:])),
        "line by line": running,
        "operands before each total": "\n".join(shown),
        "arrows": arrows,
        "line by line with the summary": running + f"\n\nThe value of the word is {totals[-1]}.",
        "bare list, then the letter values": " ".join(map(str, totals)) + "\n\nThe letter values: "
        + " ".join(f"{letter}={value}" for letter, value in letter_values(job.prompt)),
        "the 8B's shape without an equals sign, ignoring the prefix": "\n".join(
            f"After **{letter}**: {subtotal}  " for letter, subtotal in zip(word, totals))
            + f"\n\nSo, the running totals are: **{' '.join(map(str, totals))}**",
    }
    table = " ".join(value for _, value in letter_values(job.prompt))
    wrong = {
        "one total off": " ".join(str(t + 1) for t in totals),
        "last total missing": " ".join(map(str, totals[:-1])),
        "first total missing": " ".join(map(str, totals[1:])),
        "letter values, one per line": "\n".join(f"{letter}={value}" for letter, value in letter_values(job.prompt)),
        "the word's letters' values on = lines": "\n".join(f"{letter} = {values[letter]}" for letter in word),
        "counting up on = lines": "\n".join(f"step {i} = {i}" for i in range(2, 2 + len(totals))),
        "first total on every line": "\n".join(f"{letter} = {totals[0]}" for letter in word),
        "nothing": "I cannot tell",
        # the branch without "=": bare numbers that are not the totals
        "the word's letters' values, bare": " ".join(str(values[letter]) for letter in word),
        "table values forward, bare": table,
        "table values reversed, bare": " ".join(table.split()[::-1]),
        "first value, then the table, bare": f"{values[word[0]]} {table}",
        "counting up, bare": " ".join(str(i) for i in range(2, 6)),
        "first total repeated, bare": " ".join(str(totals[0]) for _ in totals),
        "letter and value lines with a colon": "\n".join(f"{letter}: {value}" for letter, value in letter_values(job.prompt)),
        # said before the run: these shapes still fail (M3D2R)
        "first value, then After lines": f"{totals[0]}\nAfter {word[0]}: {totals[0]}\nAfter {word[1]}: {totals[1] if len(totals) > 1 else ''}",
        "letter lookup, then the sum lines": "\n".join(f"{letter} = {values[letter]}" for letter in word) + "\n" + running,
        "totals with the operands in brackets": "\n".join(
            [f"{word[0]} = {totals[0]}"]
            + [f"{' + '.join(word[:i + 1])} = {subtotal} ({' + '.join(map(str, totals[:i]))})"
               for i, subtotal in enumerate(totals) if i]),
        "totals after equals signs": " = ".join(map(str, totals)),
        "operands on the first line": f"{totals[0]} + {word[1] if len(word) > 1 else ''} = {totals[1] if len(totals) > 1 else ''}",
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
                assert cell["exact"] == cell["correct"] == cell["members"] and cell["hit_cap"] == 0


def test_v2_a_reply_at_the_cap_fails_even_when_its_text_is_right(v2):
    rows = [screen.asdict(job) for job in v2]
    replies = [dict(reply, stop="cap") for reply in screen.run_scripted(v2, "perfect")]
    report = screen.score_replies(rows, replies, donor="scripted", protocol="v2")
    assert not report["d3"]["dev_reached"] and not report["d3"]["held_scored"]
    for arm in screen.ARMS:
        for domain in screen.DOMAINS:
            assert report["arms"][arm][domain]["dev"]["correct"] == 0
            assert report["arms"][arm][domain]["dev"]["hit_cap"] == report["arms"][arm][domain]["dev"]["members"]


def test_v2_grading_does_not_rescue_a_wrong_model(v2):
    rows = [screen.asdict(job) for job in v2]
    report = screen.score_replies(rows, screen.run_scripted(v2, "broken"), donor="scripted", protocol="v2")
    assert not report["d3"]["dev_reached"]
    assert all(report["arms"][arm][domain]["dev"]["correct"] == 0 for arm in screen.ARMS for domain in screen.DOMAINS)


def test_score_refuses_rows_and_replies_of_another_protocol(v1, v2):
    rows_v1, rows_v2 = ([screen.asdict(job) for job in jobs] for jobs in (v1, v2))
    with pytest.raises(ValueError, match="not a v2 row"):
        screen.score_replies(rows_v1, screen.run_scripted(v1, "perfect"), donor="x", protocol="v2")
    with pytest.raises(ValueError, match="not a v1 row"):
        screen.score_replies(rows_v2, screen.run_scripted(v2, "perfect"), donor="x", protocol="v1")
    # the first v2 (answer start in the user turn, no prefix) is refused too
    with pytest.raises(ValueError, match="not a v2 row"):
        screen.score_replies([dict(row, prefix="") for row in rows_v2], screen.run_scripted(v2, "perfect"), donor="x", protocol="v2")
    with pytest.raises(ValueError, match="another prefix"):
        screen.score_replies(rows_v2, [dict(r, prefix="l = 9 ") if r["item_id"].startswith("sums") else r for r in screen.run_scripted(v2, "perfect")], donor="x", protocol="v2")


def test_journal_refuses_a_reply_made_with_another_prefix(tmp_path):
    journal = tmp_path / "replies.jsonl"
    row = {"item_id": "a", "prompt": "Boxes.", "prefix": "opal "}
    first = screen.generate_replies([row], "m", journal, lambda prompt: {"text": "yew vale"})
    assert first[0]["prompt_sha256"] == screen.prompt_digest("Boxes.opal ")
    again = screen.generate_replies([row], "m", journal, lambda prompt: {"text": "other"})
    assert again[0]["text"] == "yew vale"  # resumed, not regenerated
    with pytest.raises(ValueError, match="another model or prompt"):
        screen.generate_replies([{"item_id": "a", "prompt": "Boxes."}], "m", journal, lambda prompt: {"text": "x"})


def test_smoke_report_reads_format_and_never_grades():
    prompts = screen.smoke_prompts([screen.asdict(job) for job in screen.build_jobs(screen.SEED, "v2") if job.split == "dev"])
    assert len(prompts) == 24 and all(row["split"] == "dev" and row["prefix"] for row in prompts)
    assert {d: sum(r["domain"] == d for r in prompts) for d in screen.DOMAINS} == {"chains": 12, "sums": 12}
    assert len({(r["domain"], r["arm"]) for r in prompts}) == 6

    def records(behavior):
        rows = [screen.Job(**{k: row[k] for k in KEYS}) for row in prompts]
        return [dict(reply, item_id=job.item_id) for reply, job in zip(screen.run_scripted(rows, behavior), rows)]

    def scrambled():
        """Right shape, wrong content: the chain reversed, every total one higher."""
        rows = [screen.Job(**{k: row[k] for k in KEYS}) for row in prompts]
        out = []
        for job in rows:
            text = " ".join(job.expected[::-1]) if job.domain == "chains" else ", ".join(str(int(x) + 1) for x in job.expected)
            out.append({"item_id": job.item_id, "text": text, "n_tokens": 0, "stop": "eos", "prefix": job.prefix})
        return out

    good = screen.smoke_report(prompts, records("perfect"))
    assert good == screen.smoke_report(prompts, scrambled())  # the report cannot tell a right reply from a wrong one
    assert set(good) == {"replies", "summary"}
    assert set(good["replies"][0]) == {"item_id", "arm", "domain", "stop", "n_tokens", "lines", "readable"}
    assert good["summary"]["chains"] == {"n": 12, "readable": 12} and good["summary"]["sums"] == {"n": 12, "readable": 12}
    capped = screen.smoke_report(prompts, [dict(r, stop="cap") for r in records("perfect")])
    assert capped["summary"]["chains"] == {"n": 12, "readable": 0}
    assert capped["summary"]["chains/free"]["at_cap"] == 4


def test_transport_mode_writes_the_prefix_and_the_smoke_file(tmp_path):
    out = tmp_path / "transport"
    assert screen.main(["--mode", "transport", "--protocol", "v2", "--output", str(out)]) == 0
    dev = json.loads((out / "prompts-dev.json").read_text())
    assert all(row["prefix"] == screen.answer_prefix(row["prompt"], row["domain"]) for row in dev)
    assert len(json.loads((out / "prompts-smoke.json").read_text())) == 24
    out_v1 = tmp_path / "transport-v1"
    assert screen.main(["--mode", "transport", "--output", str(out_v1)]) == 0
    assert all("prefix" not in row for row in json.loads((out_v1 / "prompts-dev.json").read_text()))


def test_toy_mode_carries_the_protocol_into_held(tmp_path, monkeypatch):
    """The held path of --mode toy scores under the protocol of the run (M3DR N6)."""
    monkeypatch.setattr(screen, "run_toy", lambda jobs, seed, max_tokens=0: screen.run_scripted(jobs, "perfect"))
    out = tmp_path / "toy"
    assert screen.main(["--mode", "toy", "--protocol", "v2", "--output", str(out)]) == 0
    report = json.loads((out / "scores.json").read_text())
    assert report["protocol"] == "v2" and report["d3"] == {
        "rule": "held gate passed by the free arm in both domains", "protocol": "v2",
        "dev_reached": True, "held_scored": True, "passed": True}


def test_real_v1_shapes_grade_as_recorded():
    """Shapes the real donors wrote under v1 (Round 218), graded by v2.1 with the table's names as boxes."""
    job = screen.Job("chains-dev-L2-0-free", "free", "chains", "dev", "L2-0",
                     "Boxes and cards.\n- elm leads to umber\n- yew leads to vale\n- opal leads to yew\n"
                     "Trace the chain that starts at opal.", ("yew", "vale"), ("elm", "umber", "yew", "vale", "opal"))
    assert screen.grade_reply_v2("opal yew vale ash", job)
    assert screen.grade_reply_v2("opal leads to yew  \nyew leads to vale  \n\n", job)
    assert screen.grade_reply_v2("opal reed dune flint ash", job) is False
