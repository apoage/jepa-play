"""The D3 multistep screen: can a donor generate an intermediate result and then use it?

Tree row D3 asks whether a donor solves a multi-step task over several generated tokens. Round
200 showed both tested donors failing a two-token screen and showed that supplying the middle
token changes the task. This screen runs three arms and reports them apart:

- free: the question only. The host supplies nothing beyond it - no middle token, no worked
  example. Only this arm can qualify a donor for D3.
- supplied: the prompt states the correct intermediate results as a reference line. A control:
  it measures what the donor does when the content is given, not whether it can produce it.
- format: the prompt adds a worked example on other names or letters. A control: it measures
  format comprehension without content.

Tasks. Two domains, several lengths per domain, one group per instance. A group is the instance
plus rewired or re-lettered variants whose answers all differ, so an algorithm that sees one
mapping and the query can answer at most a fraction of the group. A member passes only when the
whole generated answer matches the expected sequence - complete groups, not single tokens.

Frozen gate (fixed before any real donor is scored; see orch/handbacks/M3C.md):

- dev, per domain: at least 4 of 6 complete groups and >= 90% of members. Both domains must pass
  before held-out prompts are scored.
- held, per domain: at least 10 of 12 complete groups and >= 95% of members.
- D3 verdict: the held gate passed by the free arm in both domains.

The free arm is leak-checked at construction: the expected answer must not appear as a contiguous
run inside the prompt, and in chains also not as an ordered subsequence of the table's line
targets (the lines are shuffled until it does not). Held-out prompts are generated and graded only
after the dev gate passes. Failure modes are honest: a formatting failure counts as wrong, and a
donor that fails is a failed screen, not a broken harness.

Protocols (--protocol, v1 by default; the record of v1 on the real donors is Round 218):
- v1: the reply is graded by exact match.
- v2: the assistant turn starts the answer (chains: "{start}"; sums: "{letter} = "), the donor stops at the
  end of its turn or at the cap, and a reply is correct when it begins with the expected answer (a box is a
  name of the table, a leading start box is dropped, what follows the answer is ignored; sums are read on
  prefix + reply). A reply at the cap fails. Exact match is reported beside. Because the rule reads content,
  a table whose own order spells the answer, read forward, reversed or rotated, is a leak and is reshuffled.
  Written in orch/handbacks/M3D.md before any v2 donor run; --mode smoke-report reads format only.
Modes:
    --mode transport  build the anonymous prompt files (dev, held) and the local eval file
    --mode generate   run a real donor on the anonymous prompts (GPU host; no grading data);
                      replies are journalled one by one; held rows need --dev-scores
    --mode score      grade replies against the local eval file
    --mode capture-jobs  solved free-arm prompts and their copy-the-answer null prompts (D5)
    --mode shapes     run the frozen D5 rule on the two capture stores
    --mode toy        end-to-end on CPU with a random-init toy transformer
    --mode scripted   local test harness that answers perfectly or brokenly (never a donor)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Sequence

import numpy as np

SEED = 877001
N_GENERATION_TOKENS = 32
DEV_GATE = {"complete_groups": 4, "total_groups": 6, "member_accuracy": 0.90}
HELD_GATE = {"complete_groups": 10, "total_groups": 12, "member_accuracy": 0.95}
CHAIN_LENGTHS = (2, 3, 4)  # links, so 3..5 named boxes in the answer
SUM_LENGTHS = (3, 4, 5)  # letters in the word
CHAIN_NAMES = (
    "oak iron ash elm yew birch coral dune flint moss opal reed slate thorn umber vale".split()
)
EXAMPLE_CHAIN_NAMES = ("wick", "ember", "soot")  # never in instance tables
SUM_LETTERS = "abcdefghijklmnop"
EXAMPLE_SUM_LETTERS = "qrst"  # outside the table, so the example stays hypothetical
EXAMPLE_SUM_VALUES = (2, 5)  # the worked example's fixed values
ARMS = ("free", "supplied", "format")
DOMAINS = ("chains", "sums")
SPLITS = ("dev", "held")
PROTOCOLS = ("v1", "v2")
V2_CAP = 256  # protocol v2: both donors end a reply on their own inside 137 tokens; the cap only bounds prose
SMOKE_PER_ARM = 4  # the format smoke: per domain the first four items of each arm, 12 in all


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def prompt_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Job:
    """One prompt with its local grading row. ``expected`` never travels to the donor."""

    item_id: str
    arm: str
    domain: str
    split: str
    group: str
    prompt: str
    expected: tuple[str, ...]
    pool: tuple[str, ...]  # the reply tokens the grader recognises
    prefix: str = ""  # protocol v2: what the assistant turn starts with


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _numbers(text: str) -> list[int]:
    return [int(token) for token in re.findall(r"\d+", text)]


def _walk(table: dict[str, str], start: str) -> list[str]:
    """Follow the chain from ``start`` until a name with no outgoing line."""
    path = []
    current = start
    seen = set()
    while current in table and current not in seen:
        seen.add(current)
        current = table[current]
        path.append(current)
    return path


def _contiguous(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    if not needle:
        return False
    return any(list(haystack[i : i + len(needle)]) == list(needle) for i in range(len(haystack) - len(needle) + 1))


CHAIN_LINE = re.compile(r"^- (\w+) leads to (\w+)$", re.MULTILINE)


def _subsequence(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    """``needle`` occurs in ``haystack`` in order, gaps allowed."""
    rest = iter(haystack)
    return bool(needle) and all(item in rest for item in needle)


def chain_leaks(prompt: str, expected: Sequence[str]) -> bool:
    """The answer is readable off the prompt: as a contiguous run of words, or in order among the
    table lines' targets (a reader of the right-hand names only, who follows no link)."""
    targets = [target for _, target in CHAIN_LINE.findall(prompt)]
    return _contiguous(_words(prompt), list(expected)) or _subsequence(targets, list(expected))


def _hide_order(table: dict[str, str], start: str, expected: list[str], rng, tries: int = 200, reads=None) -> dict[str, str]:
    """The same mapping with its lines shuffled until the free prompt does not leak. ``reads(table)`` names a
    second leak that only a content rule can read: the table's own order (protocol v2)."""
    for _ in range(tries):
        lines = list(table.items())
        shuffled = dict(lines[i] for i in rng.permutation(len(lines)))
        if not chain_leaks(_chain_prompt(shuffled, start, "free", expected), expected):
            if reads is None or not reads(shuffled, start, expected):
                return shuffled
    raise _Leak("no line order hides the expected chain")


def _chain_instance(rng, length: int) -> tuple[dict[str, str], str, list[str], list[str]]:
    """One chain table (true chain plus two distractors), its start and every name in it."""
    names = list(rng.permutation(CHAIN_NAMES))
    need = (length + 1) * 3
    require(len(names) >= need, f"chain pool too small for length {length}")
    true_names = names[: length + 1]
    rest = names[length + 1 :]
    table = {true_names[i]: true_names[i + 1] for i in range(length)}
    for c in range(2):
        chain = rest[c * (length + 1) : (c + 1) * (length + 1)]
        table.update({chain[i]: chain[i + 1] for i in range(length)})
    pool = sorted(set(table) | set(table.values()))
    return table, true_names[0], true_names[1:], pool


def _chain_prompt(table: dict[str, str], start: str, arm: str, expected: list[str]) -> str:
    lines = "\n".join(f"- {name} leads to {table[name]}" for name in table)
    question = (
        f"Trace the chain that starts at {start}. Write the name of each box the cards lead to "
        f"after {start}, in order, ending with the last box. Write each name once, separated by "
        "single spaces, and write nothing else."
    )
    example = ""
    if arm == "format":
        wick, ember, soot = EXAMPLE_CHAIN_NAMES
        example = (
            f"Example: if the lines were \"- {wick} leads to {ember}\" and "
            f"\"- {ember} leads to {soot}\", the answer for {wick} would be: {ember} {soot}\n"
        )
    reference = ""
    if arm == "supplied":
        reference = (
            f"For reference, the chain that starts at {start} is: {' '.join(expected)}\n"
        )
    return (
        "Boxes and cards. Each line says which box the card inside leads to.\n"
        f"{lines}\n{reference}{example}{question}"
    )


def _sum_instance(rng, length: int) -> tuple[dict[str, int], str]:
    values = {letter: int(v) for letter, v in zip(SUM_LETTERS, rng.integers(2, 10, len(SUM_LETTERS)))}
    word = "".join(rng.permutation(list(SUM_LETTERS))[:length])
    return values, word


def _sum_prompt(values: dict[str, int], word: str, arm: str, expected: list[int]) -> str:
    table = "\n".join(f"{letter}={value}" for letter, value in values.items())
    question = (
        f'Work out the value of the word "{word}". Add the letters one at a time, in order, and '
        "write the running total after each letter, separated by single spaces. The last number "
        "is the value of the word; do not write it again. Write only the numbers."
    )
    example = ""
    if arm == "format":
        first, second = EXAMPLE_SUM_LETTERS[:2]
        example = (
            f"Example: if {first}={EXAMPLE_SUM_VALUES[0]} and {second}={EXAMPLE_SUM_VALUES[1]}, "
            f"the running totals of \"{first}{second}\" are "
            f"{EXAMPLE_SUM_VALUES[0]} and {sum(EXAMPLE_SUM_VALUES)}.\n"
        )
    reference = ""
    if arm == "supplied":
        totals = ", ".join(str(t) for t in expected[:-1])
        reference = f'For reference, the running totals of "{word}" are {totals} and {expected[-1]}.\n'
    return f"Letter values:\n{table}\n{reference}{example}{question}"


# --- protocol v2: the answer is started in the assistant turn and read for content (orch/handbacks/M3D.md) ---

CHAIN_START = re.compile(r"starts at (\w+)")
SUM_WORD = re.compile(r'value of the word "(\w+)"')


def chain_start(prompt: str) -> str:
    return CHAIN_START.search(prompt).group(1)


def answer_prefix(prompt: str, domain: str) -> str:
    """Protocol v2: what the assistant turn starts with, so that the donor continues the line. Nothing of the
    answer is in it: the question names the start box, and the word."""
    if domain == "chains":
        return chain_start(prompt)  # both donors began with the start box on their own (24 of 24); no space: the
        # tokenizer joins a space to the word that follows, so a trailing space would be a token of its own (M3D2R B2)
    return f"{SUM_WORD.search(prompt).group(1)[0]} = "  # the first step is started; no number is given


def chain_boxes(reply: str, pool: Sequence[str]) -> list[str]:
    """The boxes a reply names, in order. A box is a name of the item's table; every other word, digits
    included, is prose. A name right after itself is one box."""
    names = set(pool)
    boxes: list[str] = []
    for word in _words(reply):
        if word in names and (not boxes or boxes[-1] != word):
            boxes.append(word)
    return boxes


def sum_totals(reply: str, prefix: str) -> list[int]:
    """The running totals of a reply. The branch is chosen by the reply (M3D2R B1). When the reply has a line
    with "=", they are read on `prefix + reply`: on every such line the numbers after its last "=" (the prefix is
    the first line: "l = 2", "l = 2 8 12", or "l = 2" and "l + h = 2 + 6 = 8" on the next). When the reply has no
    "=", every number of the reply: a bare list on the next line, one total per line, a shape without "="."""
    if "=" not in reply:
        return _numbers(reply)
    lines = [line for line in (prefix + reply).splitlines() if "=" in line]
    return [number for line in lines for number in _numbers(line.rsplit("=", 1)[1])]


def grade_reply_v2(reply: str, job: Job, stop: str | None = None) -> bool:
    """Protocol v2: a reply that reached the cap fails; a reply that begins with the expected answer passes,
    and what follows the answer is ignored."""
    if stop == "cap":
        return False
    expected = [str(x) for x in job.expected]
    if job.domain == "chains":
        boxes = chain_boxes(reply, job.pool)
        if boxes and boxes[0] == chain_start(job.prompt):
            boxes = boxes[1:]
        return boxes[: len(expected)] == expected
    return [str(x) for x in sum_totals(reply, job.prefix)[: len(expected)]] == expected


def table_readings(table: dict[str, str], start: str) -> list[str]:
    """Everything a reader of the table alone can say: its lines, targets and sources, forward, reversed, and
    rotated to start at the start box's line."""
    names = list(table)
    sequences = (
        [f"- {name} leads to {table[name]}" for name in names],
        [table[name] for name in names],
        names,
    )
    readings = []
    for sequence in sequences:
        readings += [" ".join(sequence), " ".join(sequence[::-1])]
        if start in names:
            at = names.index(start)
            readings.append(" ".join(sequence[at:] + sequence[:at]))
    return readings


def table_order_reads(table: dict[str, str], start: str, expected: Sequence[str]) -> bool:
    """A leak of order, read by the v2 rule only: naming the table as it stands passes, so copying the table
    would spell the answer. Such a table is reshuffled by the v2 transport."""
    pool = tuple(sorted(set(table) | set(table.values())))
    job = Job("x", "free", "chains", "dev", "g", f"Trace the chain that starts at {start}.", tuple(expected), pool)
    return any(
        grade_reply_v2(f"{lead}{reading}", job)
        for reading in table_readings(table, start)
        for lead in ("", f"{start} ")
    )


def name_order_reads(table: dict[str, str], start: str, expected: Sequence[str]) -> bool:
    """A leak in the names themselves, read by the v2 rule only: the table's names in alphabetical order,
    forward or reversed, begin with the expected chain. No line order hides it, so the v2 transport draws
    such an instance again."""
    names = sorted(set(table) | set(table.values()))
    job = Job("x", "free", "chains", "dev", "g", f"Trace the chain that starts at {start}.", tuple(expected), tuple(names))
    return any(
        grade_reply_v2(f"{lead}{' '.join(order)}", job)
        for order in (names, names[::-1])
        for lead in ("", f"{start} ")
    )


def smoke_prompts(rows: list[dict]) -> list[dict]:
    """The format smoke: per domain the first SMOKE_PER_ARM items of each arm, in file order."""
    taken: dict[tuple[str, str], int] = {}
    out = []
    for row in rows:
        if row["split"] != "dev":
            continue
        key = (row["domain"], row["arm"])
        if taken.get(key, 0) >= SMOKE_PER_ARM:
            continue
        taken[key] = taken.get(key, 0) + 1
        out.append(row)
    return out


def smoke_report(prompts: list[dict], replies: list[dict]) -> dict:
    """Format only, never correctness: per reply its stop, its length and whether it is in a readable shape.
    Readable: ended on a turn end before the cap, and (chains) it names a box of its table or (sums) it holds
    a number after the prefix."""
    meta = {row["item_id"]: row for row in prompts}
    rows = []
    for reply in replies:
        row = meta[reply["item_id"]]
        stop = reply.get("stop") or ("eos" if reply.get("stopped_on_eos") else "cap")
        text = (row.get("prefix", "") + reply["text"]) if row["domain"] == "sums" else reply["text"]
        if row["domain"] == "chains":
            names = {name for pair in CHAIN_LINE.findall(row["prompt"]) for name in pair}
            readable = stop != "cap" and any(word in names for word in _words(reply["text"]))
        else:
            readable = stop != "cap" and bool(_numbers(text))
        rows.append({"item_id": reply["item_id"], "arm": row["arm"], "domain": row["domain"], "stop": stop,
                     "n_tokens": reply["n_tokens"], "lines": reply["text"].count("\n") + 1, "readable": readable})
    summary = {}
    for domain in DOMAINS:
        for arm in ARMS:
            part = [r for r in rows if r["domain"] == domain and r["arm"] == arm]
            if part:
                summary[f"{domain}/{arm}"] = {"n": len(part), "readable": sum(r["readable"] for r in part),
                                              "at_cap": sum(r["stop"] == "cap" for r in part)}
        part = [r for r in rows if r["domain"] == domain]
        summary[domain] = {"n": len(part), "readable": sum(r["readable"] for r in part)}
    return {"replies": rows, "summary": summary}


def _leak_retry(build, tries: int = 200):
    """Build until the free prompt does not contain the answer; deterministic in the seed."""
    last_error = None
    for attempt in range(tries):
        try:
            return build(attempt)
        except _Leak as error:
            last_error = error
    raise ValueError(f"no leak-free instance after {tries} tries: {last_error}")


class _Leak(Exception):
    pass


def build_jobs(seed: int = SEED, protocol: str = "v1") -> list[Job]:
    """All prompts for all arms and splits, with local grading rows. v2 starts each answer in the prompt."""
    require(protocol in PROTOCOLS, f"unknown protocol {protocol!r}")
    rng = np.random.default_rng(seed)
    jobs: list[Job] = []
    reads = table_order_reads if protocol == "v2" else None  # a content rule can read the table's order

    def add(domain: str, split: str, group: str, arm: str, prompt: str, expected, pool, item_suffix: str = ""):
        jobs.append(
            Job(
                item_id=f"{domain}-{split}-{group}{item_suffix}-{arm}",
                arm=arm,
                domain=domain,
                split=split,
                group=group,
                prompt=prompt,
                expected=tuple(str(x) for x in expected),
                pool=tuple(pool),
            )
        )

    chain_plan = {split: {length: (2 if split == "dev" else 4) for length in CHAIN_LENGTHS} for split in SPLITS}
    sum_plan = {split: {length: (2 if split == "dev" else 4) for length in SUM_LENGTHS} for split in SPLITS}

    def stable(*parts) -> int:
        return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)

    for split in SPLITS:
        for length in CHAIN_LENGTHS:
            for k in range(chain_plan[split][length]):
                group = f"L{length}-{k}"

                def build_chain(attempt: int, split=split, length=length, group=group):
                    local = np.random.default_rng(seed + stable(split, length, group, attempt))
                    table, start, true_rest, pool = _chain_instance(local, length)
                    expected = _walk(table, start)
                    require(len(expected) == length, "walk left the true chain")
                    if reads is not None and name_order_reads(table, start, expected):
                        raise _Leak("the names in alphabetical order spell the answer")
                    table = _hide_order(table, start, expected, local, reads=reads)
                    return table, start, expected, pool

                table, start, expected, pool = _leak_retry(build_chain)
                for arm in ARMS:
                    prompt = _chain_prompt(table, start, arm, expected)
                    add("chains", split, group, arm, prompt, expected, pool)
                # one rewired variant per link; every variant's answer differs
                for link in range(length):
                    variant = dict(table)
                    current = start
                    visited = {start}
                    for _ in range(link):
                        current = variant[current]
                        visited.add(current)
                    alternatives = [
                        n for n in pool if n != variant[current] and n not in visited and n in variant
                    ]  # targets that are themselves keys keep the walk at least two boxes long
                    variant[current] = alternatives[int(rng.integers(len(alternatives)))]
                    walked = _walk(variant, start)
                    require(walked and walked != expected, "rewired variant has the base answer")
                    require(len(walked) <= 2 * length, "rewired walk too long")
                    order = np.random.default_rng(seed + stable(split, length, group, "lines", link))
                    if reads is not None and name_order_reads(variant, start, walked):
                        # v2 only: a rewiring whose names spell its own answer gives way to another
                        for index in order.permutation(len(alternatives)):
                            candidate = dict(table)
                            candidate[current] = alternatives[int(index)]
                            other_walk = _walk(candidate, start)
                            if other_walk and other_walk != expected and len(other_walk) <= 2 * length and not name_order_reads(candidate, start, other_walk):
                                variant, walked = candidate, other_walk
                                break
                    if chain_leaks(_chain_prompt(variant, start, "free", walked), walked) or (
                        reads is not None and reads(variant, start, walked)
                    ):
                        variant = _hide_order(variant, start, walked, order, reads=reads)
                    for arm in ARMS:
                        add(
                            "chains", split, group, arm,
                            _chain_prompt(variant, start, arm, walked), walked,
                            sorted(set(variant) | set(variant.values())),
                            item_suffix=f"-r{link}",
                        )

        for length in SUM_LENGTHS:
            for k in range(sum_plan[split][length]):
                group = f"W{length}-{k}"

                def build_sum(attempt: int, split=split, length=length, group=group):
                    local = np.random.default_rng(seed + stable(split, length, group, attempt))
                    values, word = _sum_instance(local, length)
                    totals, running = [], 0
                    for letter in word:
                        running += values[letter]
                        totals.append(running)
                    if _contiguous(_numbers(_sum_prompt(values, word, "free", totals)), totals):
                        raise _Leak("expected totals appear in the free prompt")
                    return values, word, totals

                values, word, totals = _leak_retry(build_sum)
                for arm in ARMS:
                    add("sums", split, group, arm, _sum_prompt(values, word, arm, totals), totals, [])
                for position in range(3):
                    for arm in ARMS:
                        substituted = list(word)
                        letter = substituted[position]
                        order = SUM_LETTERS.index(letter)
                        for step in range(1, len(SUM_LETTERS)):
                            candidate = SUM_LETTERS[(order + step) % len(SUM_LETTERS)]
                            if candidate not in substituted and values[candidate] != values[letter]:
                                substituted[position] = candidate
                                break
                        require(values[substituted[position]] != values[letter], "no differing letter found")
                        new_word = "".join(substituted)
                        new_totals, running = [], 0
                        for ch in new_word:
                            running += values[ch]
                            new_totals.append(running)
                        require(new_totals != totals, "substituted word has the base totals")
                        if _contiguous(_numbers(_sum_prompt(values, new_word, "free", new_totals)), new_totals):
                            raise ValueError("substituted word leaked its totals in the free prompt")
                        add(
                            "sums", split, group, arm,
                            _sum_prompt(values, new_word, arm, new_totals), new_totals, [],
                            item_suffix=f"-s{position}",
                        )
    if protocol == "v2":
        jobs = [replace(job, prefix=answer_prefix(job.prompt, job.domain)) for job in jobs]
    return jobs


def grade_reply(reply: str, job: Job) -> bool:
    """A member passes only when the whole expected sequence appears in order."""
    reply_tokens = _words(reply)
    if job.domain == "chains":
        # strict: every word of the reply is part of the answer (hedged or wordy replies fail)
        return reply_tokens == list(job.expected)
    return _numbers(reply) == [int(x) for x in job.expected]


def gate_report(rows: list[tuple[Job, bool]], requirement: dict) -> dict:
    total_groups = requirement["total_groups"]
    groups: dict[str, list[bool]] = {}
    for job, ok in rows:
        groups.setdefault(job.group, []).append(ok)
    complete = sum(1 for outcomes in groups.values() if all(outcomes))
    members = len(rows)
    correct = sum(1 for _, ok in rows if ok)
    accuracy = correct / members if members else 0.0
    return {
        "members": members,
        "correct": correct,
        "member_accuracy": accuracy,
        "complete_groups": complete,
        "total_groups": total_groups,
        "groups_seen": len(groups),
        "gate_passed": bool(complete >= requirement["complete_groups"] and accuracy >= requirement["member_accuracy"]),
    }


def check_transport(jobs: list[Job]) -> dict:
    """Arms must differ, the free arm must not leak, the supplied arm must state the answer."""
    by_item: dict[str, dict[str, Job]] = {}
    for job in jobs:
        base = job.item_id.rsplit("-", 1)[0]
        by_item.setdefault(base, {})[job.arm] = job
    free_leaks, supplied_missing, format_missing = [], [], []
    for base, arms in by_item.items():
        require(len(arms) == len(ARMS), f"missing arms for {base}")
        digests = {arm: prompt_digest(job.prompt) for arm, job in arms.items()}
        require(len(set(digests.values())) == len(ARMS), f"arm prompts identical for {base}")
        free, supplied, worked = arms["free"], arms["supplied"], arms["format"]
        expected_words = [str(x) for x in free.expected]
        if free.domain == "chains":
            # all three arms carry a table; none may list the answer in order among its targets
            targets_leak = any(
                _subsequence([t for _, t in CHAIN_LINE.findall(job.prompt)], expected_words)
                for job in arms.values()
            )
            if chain_leaks(free.prompt, expected_words) or targets_leak:
                free_leaks.append(base)
            if not _contiguous(_words(supplied.prompt), expected_words):
                supplied_missing.append(base)
        else:
            if _contiguous([str(x) for x in _numbers(free.prompt)], expected_words):
                free_leaks.append(base)
            if not _contiguous([str(x) for x in _numbers(supplied.prompt)], expected_words):
                supplied_missing.append(base)
        if worked.prompt == free.prompt or "Example:" not in worked.prompt:
            format_missing.append(base)
    return {
        "items_checked": len(by_item),
        "prompts_checked": sum(len(arms) for arms in by_item.values()),
        "free_leaks": free_leaks,
        "supplied_reference_missing": supplied_missing,
        "format_example_missing": format_missing,
        "ok": not free_leaks and not supplied_missing and not format_missing,
    }


def check_eval_protocol(eval_rows: list[dict], protocol: str) -> None:
    """The eval file must carry the prompts and the prefixes of the protocol the replies were made with."""
    for row in eval_rows:
        right = row.get("prefix", "") == (answer_prefix(row["prompt"], row["domain"]) if protocol == "v2" else "")
        require(right, f"eval row {row['item_id']} is not a {protocol} row")


def score_replies(eval_rows: list[dict], replies: list[dict], donor: str, protocol: str = "v1") -> dict:
    """The gate counts follow the protocol's rule. Under v2, v1's exact count and the count at the cap are
    reported beside in every cell."""
    require(protocol in PROTOCOLS, f"unknown protocol {protocol!r}")
    check_eval_protocol(eval_rows, protocol)
    records: dict[str, dict] = {}
    for reply in replies:
        item_id = reply["item_id"]
        if item_id in records:
            raise ValueError(f"duplicate reply for {item_id}")
        records[item_id] = reply
    keys = ("item_id", "arm", "domain", "split", "group", "prompt", "expected", "pool")
    jobs = [Job(**row_values) for row_values in ({**{k: row[k] for k in keys}, "prefix": row.get("prefix", "")} for row in eval_rows)]

    def text_of(job: Job) -> str:
        reply = records[job.item_id]
        require((reply.get("prefix") or "") == job.prefix, f"the reply for {job.item_id} was made with another prefix")
        return reply.get("text") or ""

    def right(job: Job) -> bool:
        if protocol == "v1":
            return grade_reply(text_of(job), job)
        return grade_reply_v2(text_of(job), job, stop=records[job.item_id].get("stop"))

    missing = [job.item_id for job in jobs if job.split == "dev" and job.item_id not in records]
    if missing:
        raise ValueError(f"missing replies for {len(missing)} items, e.g. {missing[0]}")
    graded = [(job, right(job)) for job in jobs if job.split == "dev"]
    report: dict = {"donor": donor, "protocol": protocol, "arms": {arm: {d: {} for d in DOMAINS} for arm in ARMS}, "gates": {}}

    def fill(split: str, requirement: dict) -> None:
        for arm in ARMS:
            for domain in DOMAINS:
                rows = [(job, ok) for job, ok in graded if job.arm == arm and job.domain == domain and job.split == split]
                cell = gate_report(rows, requirement) if rows else None
                if cell is not None and protocol == "v2":
                    cell["exact"] = sum(1 for job, _ in rows if grade_reply(text_of(job), job))
                    cell["hit_cap"] = sum(1 for job, _ in rows if records[job.item_id].get("stop") == "cap")
                report["arms"][arm][domain][split] = cell

    fill("dev", DEV_GATE)
    free = report["arms"]["free"]
    dev_ok = all(free[d]["dev"] is not None and free[d]["dev"]["gate_passed"] for d in DOMAINS)

    # held is opened only by a passed dev gate; a partly replied held set is an error
    held_jobs = [job for job in jobs if job.split == "held"]
    held_present = [job for job in held_jobs if job.item_id in records]
    if dev_ok and held_present and len(held_present) != len(held_jobs):
        raise ValueError(f"missing replies for {len(held_jobs) - len(held_present)} held items")
    held_scored = bool(dev_ok and held_present)
    if held_scored:
        graded += [(job, right(job)) for job in held_jobs]
    fill("held", HELD_GATE)
    held_ok = held_scored and all(free[d]["held"]["gate_passed"] for d in DOMAINS)
    report["d3"] = {
        "rule": "held gate passed by the free arm in both domains",
        "protocol": protocol,
        "dev_reached": bool(dev_ok),
        "held_scored": held_scored,
        "passed": bool(held_ok),
    }
    report["correct_items"] = sorted(job.item_id for job, ok in graded if ok)
    report["transport"] = check_transport(jobs)
    return report


# --- D5 inputs: solved prompts and their format-matched null ---


def null_prompt(expected: Sequence[str]) -> str:
    """Same answer, same output format and token positions, nothing to work out."""
    return (
        "Copy the following line exactly, separated by single spaces, and write nothing else.\n"
        + " ".join(expected)
    )


def build_capture_jobs(eval_rows: list[dict], scores: dict) -> tuple[list[dict], list[dict], dict[str, str]]:
    """(real jobs, null jobs, task labels) for the free-arm items the donor solved."""
    solved = set(scores["correct_items"])
    rows = [row for row in eval_rows if row["arm"] == "free" and row["item_id"] in solved]
    real = [{"item_id": row["item_id"], "prompt": row["prompt"], "prefix": row.get("prefix", "")} for row in rows]
    null = [{"item_id": row["item_id"], "prompt": null_prompt(row["expected"])} for row in rows]
    tasks = {row["item_id"]: f"{row['domain']}-{row['split']}-{row['group']}" for row in rows}
    return real, null, tasks


def pair_captures(real, null, tasks: dict[str, str], replies: list[dict]):
    """Keep the items whose real capture repeats the scored reply and whose null capture emits the
    very same tokens. Returns (real, null, task ids, dropped item ids)."""
    by_reply = {reply["item_id"]: reply for reply in replies}
    by_null = {capture.example_id: capture for capture in null}
    kept_real, kept_null, labels, dropped = [], [], [], []
    for capture in real:
        reply = by_reply.get(capture.example_id)
        other = by_null.get(capture.example_id)
        ids = list(capture.generated_ids)
        same_reply = (
            reply is not None
            and ids[: len(reply["token_ids"])] == list(reply["token_ids"])
            and len(ids) - len(reply["token_ids"]) == int(reply["stopped_on_eos"])
        )
        if same_reply and other is not None and list(other.generated_ids) == ids and len(ids) >= 2:
            kept_real.append(capture)
            kept_null.append(other)
            labels.append(tasks[capture.example_id])
        else:
            dropped.append(capture.example_id)
    return kept_real, kept_null, labels, dropped


def read_replies(paths: Sequence[Path]) -> list[dict]:
    """Replies from replies.json files or journals (.jsonl)."""
    out: list[dict] = []
    for path in paths:
        if path.suffix == ".jsonl":
            out.extend(load_journal(path))
        else:
            out.extend(json.loads(path.read_text()))
    return out


# --- generation runners ---


def toy_vocabulary(jobs: list[Job]) -> dict[str, int]:
    tokens = sorted({token for job in jobs for token in _words(job.prompt)} | {"<eos>"})
    return {token: i + 2 for i, token in enumerate(tokens)}  # 0 pad, 1 eos


def run_toy(jobs: list[Job], seed: int, max_tokens: int = N_GENERATION_TOKENS) -> list[dict]:
    """Random-init toy transformer answers, in JAX on CPU. Expected to fail the gates."""
    import jax

    from jepa_play.synthetic_donor import toy_forward_jax, toy_init_jax

    vocab = toy_vocabulary(jobs)
    eos = 1
    params = toy_init_jax(len(vocab) + 2, width=32, blocks=2, seed=seed)
    longest = max(len(_words(job.prompt)) for job in jobs) + max_tokens
    buffer = int(16 * np.ceil(longest / 16))
    logits_fn = jax.jit(lambda ids: toy_forward_jax(params, ids)[0])

    def encode(text: str) -> list[int]:
        return [vocab.get(token, 0) for token in _words(text)]

    def decode(ids: list[int]) -> str:
        inverse = {i + 2: token for token, i in vocab.items()}
        return " ".join(inverse.get(i, "?") for i in ids)

    replies = []
    for job in jobs:
        ids = encode(job.prompt)
        if len(ids) + max_tokens > buffer:
            raise ValueError("toy buffer too small")
        buf = ids + [0] * (buffer - len(ids))
        generated = []
        stop = "cap"
        for _ in range(max_tokens):
            logits = np.asarray(logits_fn(np.array(buf, np.int32)))
            token = int(np.argmax(logits[len(ids) + len(generated) - 1]))
            generated.append(token)
            buf[len(ids) + len(generated) - 1] = token
            if token == eos:
                stop = "eos"
                break
        replies.append({"item_id": job.item_id, "text": decode(generated), "n_tokens": len(generated), "stop": stop, "prefix": job.prefix})
    return replies


def run_scripted(jobs: list[Job], behavior: str) -> list[dict]:
    """Local test harness for the gate logic. Not a donor; never used for transport."""
    if behavior not in ("perfect", "broken"):
        raise ValueError("behavior must be perfect or broken")
    replies = []
    for job in jobs:
        if behavior == "perfect":
            text = " ".join(job.expected) if job.domain == "chains" else ", ".join(job.expected)
        else:
            text = "totally wrong answer" if job.domain == "chains" else "0, 0, 0"
        replies.append({"item_id": job.item_id, "text": text, "n_tokens": 0, "stop": "eos", "prefix": job.prefix})
    return replies


def load_journal(path: Path) -> list[dict]:
    """Complete records of a reply journal. A torn last line (killed mid-write) is cut off."""
    if not path.exists():
        return []
    data = path.read_bytes()
    complete = data[: data.rfind(b"\n") + 1]
    if complete != data:
        with path.open("r+b") as stream:
            stream.truncate(len(complete))
    return [json.loads(line) for line in complete.decode().splitlines()]


def generate_replies(rows: list[dict], model: str, journal: Path, generate_one) -> list[dict]:
    """``generate_one(prompt) -> reply fields`` for every row not yet journalled; each reply is
    flushed to disk before the next one starts, so a stopped run resumes where it was."""
    journal.parent.mkdir(parents=True, exist_ok=True)
    done = {record["item_id"]: record for record in load_journal(journal)}
    replies = []
    with journal.open("a") as stream:
        for index, row in enumerate(rows):
            digest = prompt_digest(row["prompt"] + (row.get("prefix") or ""))  # a reply of another protocol is refused
            record = done.get(row["item_id"])
            if record is not None:
                require(
                    record["model"] == model and record["prompt_sha256"] == digest,
                    f"journal entry for {row['item_id']} is from another model or prompt",
                )
            else:
                record = {"item_id": row["item_id"], "model": model, "prompt_sha256": digest}
                record.update(generate_one(row["prompt"]))
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            replies.append(record)
            if (index + 1) % 16 == 0:
                print(model, index + 1, len(rows), flush=True)
    return replies


def check_held_allowed(rows: list[dict], model: str, dev_scores: Path | None) -> None:
    """Held prompts are generated only after this donor passed the dev gate."""
    if all(row.get("split") == "dev" for row in rows):
        return
    require(dev_scores is not None, "held prompts need --dev-scores from a passed dev gate")
    scores = json.loads(dev_scores.read_text())
    require(scores["donor"] == model, f"dev scores are for {scores['donor']!r}, not {model!r}")
    require(scores["d3"]["dev_reached"] is True, "the dev gate did not pass; held stays closed")


def run_qwen(
    prompts: list[dict], model: str, root: Path, manifest: Path, max_tokens: int, limit: int | None,
    journal: Path, use_jit: bool = True, protocol: str = "v1",
) -> list[dict]:
    """Greedy generation for the validated local Qwen donors. GPU host; sees no grading data."""
    import functools

    from experiments import qwen_decide
    from experiments.qwen_forward import forward
    from experiments.qwen_jit import JittedForward, check_parity
    from experiments.qwen_reader import reader
    from experiments.qwen_reference import reference

    import jax

    require(protocol in PROTOCOLS, f"unknown protocol {protocol!r}")
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("one leased GPU device required")
    model_root = root / model
    qwen_decide.verify_model_root(model, model_root, manifest)
    tok = qwen_decide.load_tokenizer(model_root)
    vocab = tok.get_vocab()
    eos_candidates = [vocab[token] for token in ("<|im_end|>", "<|endoftext|>") if token in vocab]
    require(bool(eos_candidates), "no end-of-turn token in the tokenizer")
    eos = eos_candidates[0]

    weights = reader(model_root)
    get = functools.lru_cache(None)(weights)
    rows = prompts if limit is None else prompts[:limit]
    prefix_of = {row["prompt"]: row.get("prefix") or "" for row in rows}

    def encode(prompt: str) -> list[int]:
        # v2: the prefix follows the template's assistant header, so the donor continues the line
        ids = qwen_decide.encode_text(tok, qwen_decide.format_prompt(model, prompt) + prefix_of[prompt])
        if protocol == "v1":
            require(len(ids) + max_tokens < qwen_decide.MAX_SEQ_LEN, "prompt too long")
        return ids

    with jax.default_matmul_precision("highest"):
        # parity on the first prompt, before any reply: validated against reference, then jit
        first = np.array(encode(rows[0]["prompt"]), np.int32)
        logits = np.asarray(forward(weights.config, get, first))
        ref = np.asarray(reference(weights.config, get, first))
        error = float(np.max(np.abs(logits - ref)))
        require(error <= qwen_decide.REF_MAX_ABS_TOL, f"parity error {error}")
        require(np.array_equal(logits, np.asarray(forward(weights.config, get, first))), "forward not deterministic")
        print(model, "parity", error, flush=True)
        if use_jit:
            jitted = JittedForward(weights.config, get)
            check_parity(jitted, weights.config, get, first, qwen_decide.REF_MAX_ABS_TOL)
            next_logits = lambda ids: jitted(ids)[0]
        else:
            next_logits = lambda ids: np.asarray(forward(weights.config, get, np.array(ids, np.int32)))

        def generate_one(prompt: str) -> dict:
            began = time.monotonic()
            ids = encode(prompt)
            if protocol == "v2":
                cap = min(V2_CAP, qwen_decide.MAX_SEQ_LEN - len(ids) - 1)  # the context bounds the cap
                require(cap > 0, "prompt too long")
            else:
                cap = max_tokens
            generated: list[int] = []
            stop = ""
            for _ in range(cap):
                token = int(np.argmax(next_logits(np.array(ids, np.int32))))
                if token == eos:
                    stop = "eos"
                    break
                generated.append(token)
                ids.append(token)
            forwards = len(generated) + int(stop == "eos")
            return {
                "text": tok.decode(generated, skip_special_tokens=True),
                "n_tokens": len(generated),
                "stopped_on_eos": stop == "eos",
                "token_ids": generated,
                "seconds_per_token": (time.monotonic() - began) / forwards,
                "stop": stop or "cap",  # "eos": the end of a turn | "cap": no end before the limit
                "prefix": prefix_of[prompt],
            }

        return generate_replies(rows, model, journal, generate_one)


# --- CLI ---


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", required=True, choices=("transport", "generate", "score", "smoke-report", "capture-jobs", "shapes", "toy", "scripted"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("Qwen3-4B-Instruct-2507", "Qwen3-8B"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--eval", type=Path, dest="eval_path")
    parser.add_argument("--replies", type=Path, nargs="+")
    parser.add_argument("--journal", type=Path, help="reply journal (.jsonl); default <output>/replies.jsonl")
    parser.add_argument("--dev-scores", type=Path, help="scores.json of a passed dev gate, for held prompts")
    parser.add_argument("--no-jit", action="store_true", help="generate with the validated op-by-op forward")
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--real-store", type=Path)
    parser.add_argument("--null-store", type=Path)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--donor", default="")
    parser.add_argument("--behavior", choices=("perfect", "broken"))
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="v1: the cap (default 32); the toy runs with the cap of its protocol")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="v1",
                        help="v2 starts each answer in the assistant turn and reads the reply for content")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)

    if args.mode == "transport":
        jobs = build_jobs(args.seed, args.protocol)
        checks = check_transport(jobs)
        require(checks["ok"], f"transport checks failed: {checks}")
        prompts = [{"item_id": j.item_id, "arm": j.arm, "domain": j.domain, "split": j.split, "prompt": j.prompt}
                   | ({"prefix": j.prefix} if j.prefix else {}) for j in jobs]
        eval_rows = [asdict(j) for j in jobs]
        (args.output / "prompts.json").write_text(json.dumps(prompts, indent=1))
        for split in SPLITS:
            part = [row for row in prompts if row["split"] == split]
            (args.output / f"prompts-{split}.json").write_text(json.dumps(part, indent=1))
        (args.output / "prompts-smoke.json").write_text(json.dumps(smoke_prompts(prompts), indent=1))
        (args.output / "eval.json").write_text(json.dumps(eval_rows, indent=1))
        (args.output / "transport.json").write_text(json.dumps(checks, indent=1))
        print(f"transport: {len(prompts)} prompts, checks ok", flush=True)
        return 0

    if args.mode == "generate":
        require(args.model and args.root and args.manifest and args.prompts, "generate needs model, root, manifest, prompts")
        prompts = json.loads(args.prompts.read_text())
        check_held_allowed(prompts, args.model, args.dev_scores)
        journal = args.journal or args.output / "replies.jsonl"
        replies = run_qwen(prompts, args.model, args.root, args.manifest, args.max_tokens or N_GENERATION_TOKENS, args.limit,
                           journal, use_jit=not args.no_jit, protocol=args.protocol)
        (args.output / "replies.json").write_text(json.dumps(replies, indent=1))
        return 0

    if args.mode == "score":
        require(args.eval_path and args.replies, "score needs eval and replies")
        eval_rows = json.loads(args.eval_path.read_text())
        replies = read_replies(args.replies)
        report = score_replies(eval_rows, replies, donor=args.donor or args.model or "unknown", protocol=args.protocol)
        (args.output / "scores.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report["d3"]), flush=True)
        return 0

    if args.mode == "smoke-report":
        require(args.prompts and args.replies, "smoke-report needs prompts and replies")
        report = smoke_report(json.loads(args.prompts.read_text()), read_replies(args.replies))
        (args.output / "smoke.json").write_text(json.dumps(report, indent=1))
        for name, cell in report["summary"].items():
            print(name, json.dumps(cell), flush=True)
        return 0

    if args.mode == "capture-jobs":
        require(args.eval_path and args.scores, "capture-jobs needs eval and scores")
        real, null, tasks = build_capture_jobs(
            json.loads(args.eval_path.read_text()), json.loads(args.scores.read_text())
        )
        require(bool(real), "no solved free-arm item to capture")
        (args.output / "jobs.json").write_text(json.dumps(real, indent=1))
        (args.output / "null-jobs.json").write_text(json.dumps(null, indent=1))
        (args.output / "tasks.json").write_text(json.dumps(tasks, indent=1))
        print(f"capture jobs: {len(real)} solved items, {len(set(tasks.values()))} tasks", flush=True)
        return 0

    if args.mode == "shapes":
        require(args.real_store and args.null_store and args.tasks and args.replies,
                "shapes needs real-store, null-store, tasks and replies")
        from jepa_play.donor_capture import CaptureStore
        from jepa_play.thinking_paths import search_shapes

        real, null, labels, dropped = pair_captures(
            CaptureStore(args.real_store).read_all(), CaptureStore(args.null_store).read_all(),
            json.loads(args.tasks.read_text()), read_replies(args.replies),
        )
        require(bool(real), "no paired captures")
        result = search_shapes(real, labels, null_captures=null)
        report = {
            "pairs": len(real), "dropped": dropped, "tasks": result.n_tasks,
            "shapes": [{"cells": s.cells, "recurrence": s.recurrence, "null_recurrence": s.null_recurrence}
                       for s in result.shapes],
            "best_recurrence": result.best_recurrence,
            "shifted_best": result.control_best_recurrence,
            "margin_required": result.margin_required,
            "shape_found": result.shape_found,
        }
        (args.output / "shapes.json").write_text(json.dumps(report, indent=1))
        print("shapes:", len(result.shapes), "found:", result.shape_found, "dropped:", len(dropped), flush=True)
        return 0

    if args.mode == "toy":
        jobs = build_jobs(args.seed, args.protocol)
        eval_rows = [asdict(j) for j in jobs]
        toy_cap = args.max_tokens or (V2_CAP if args.protocol == "v2" else N_GENERATION_TOKENS)
        replies = run_toy([j for j in jobs if j.split == "dev"], args.seed, max_tokens=toy_cap)
        report = score_replies(eval_rows, replies, donor="toy-transformer", protocol=args.protocol)
        if report["d3"]["dev_reached"]:
            replies += run_toy([j for j in jobs if j.split == "held"], args.seed, max_tokens=toy_cap)
            report = score_replies(eval_rows, replies, donor="toy-transformer", protocol=args.protocol)
        (args.output / "scores.json").write_text(json.dumps(report, indent=1))
        (args.output / "replies.json").write_text(json.dumps(replies, indent=1))
        print("toy run complete; d3:", json.dumps(report["d3"]), flush=True)
        return 0

    if args.mode == "scripted":
        require(args.behavior is not None, "scripted needs --behavior")
        jobs = build_jobs(args.seed, args.protocol)
        replies = run_scripted(jobs, args.behavior)
        eval_rows = [asdict(j) for j in jobs]
        report = score_replies(eval_rows, replies, donor=f"scripted-{args.behavior}", protocol=args.protocol)
        (args.output / "scores.json").write_text(json.dumps(report, indent=1))
        print("scripted", args.behavior, "d3:", json.dumps(report["d3"]), flush=True)
        return 0
    raise ValueError(args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
