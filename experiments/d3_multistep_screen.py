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

Frozen gate (fixed before any real donor is scored; see orch/handbacks/M3.md):

- dev, per domain: at least 4 of 6 complete groups and >= 90% of members. Both domains must pass
  before held-out prompts are scored.
- held, per domain: at least 10 of 12 complete groups and >= 95% of members.
- D3 verdict: the held gate passed by the free arm in both domains.

The free arm is leak-checked at construction: the expected answer must not appear as a contiguous
run inside the prompt. Failure modes are honest: a formatting failure counts as wrong, and a
donor that fails is a failed screen, not a broken harness.

Modes:
    --mode transport  build the anonymous prompt file and the local eval file
    --mode generate   run a real donor on the anonymous prompts (GPU host; no grading data)
    --mode score      grade replies against the local eval file
    --mode toy        end-to-end on CPU with a random-init toy transformer
    --mode scripted   local test harness that answers perfectly or brokenly (never a donor)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import argparse
import hashlib
import json
from pathlib import Path
import re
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
        f"Trace the chain that starts at {start}. List every box on the way, in order, "
        "then the last box, separated by single spaces."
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
        f'Work out the value of the word "{word}". Add the letters one at a time, in order, '
        "and write each running total, then the final total, separated by single spaces."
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


def build_jobs(seed: int = SEED) -> list[Job]:
    """All prompts for all arms and splits, with local grading rows."""
    rng = np.random.default_rng(seed)
    jobs: list[Job] = []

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
                    if _contiguous(_words(_chain_prompt(table, start, "free", expected)), _words(" ".join(expected))):
                        raise _Leak("expected chain appears in the free prompt")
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
                    if _contiguous(_words(_chain_prompt(variant, start, "free", walked)), _words(" ".join(walked))):
                        raise ValueError("rewired variant leaked its answer in the free prompt")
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
    return jobs


def grade_reply(reply: str, job: Job) -> bool:
    """A member passes only when the whole expected sequence appears in order."""
    reply_tokens = _words(reply)
    if job.domain == "chains":
        pool = set(job.pool)
        seen = [token for token in reply_tokens if token in pool]
        return seen == list(job.expected)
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
            if _contiguous(_words(free.prompt), expected_words):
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
        "free_leaks": free_leaks,
        "supplied_reference_missing": supplied_missing,
        "format_example_missing": format_missing,
        "ok": not free_leaks and not supplied_missing and not format_missing,
    }


def score_replies(eval_rows: list[dict], replies: list[dict], donor: str) -> dict:
    by_id: dict[str, str] = {}
    for reply in replies:
        item_id = reply["item_id"]
        if item_id in by_id:
            raise ValueError(f"duplicate reply for {item_id}")
        by_id[item_id] = reply.get("text") or ""
    missing = [row["item_id"] for row in eval_rows if row["item_id"] not in by_id]
    if missing:
        raise ValueError(f"missing replies for {len(missing)} items, e.g. {missing[0]}")
    jobs = [Job(**{k: row[k] for k in ("item_id", "arm", "domain", "split", "group", "prompt", "expected", "pool")}) for row in eval_rows]
    graded = [(job, grade_reply(by_id[job.item_id], job)) for job in jobs]
    report: dict = {"donor": donor, "arms": {}, "gates": {}}
    for arm in ARMS:
        report["arms"][arm] = {}
        for domain in DOMAINS:
            report["arms"][arm][domain] = {}
            for split in SPLITS:
                rows = [(job, ok) for job, ok in graded if job.arm == arm and job.domain == domain and job.split == split]
                requirement = DEV_GATE if split == "dev" else HELD_GATE
                report["arms"][arm][domain][split] = gate_report(rows, requirement)
    free = report["arms"]["free"]
    dev_ok = all(free[d]["dev"]["gate_passed"] for d in DOMAINS)
    held_ok = all(free[d]["held"]["gate_passed"] for d in DOMAINS)
    report["d3"] = {
        "rule": "held gate passed by the free arm in both domains",
        "dev_reached": bool(dev_ok),
        "held_scored": bool(dev_ok),
        "passed": bool(dev_ok and held_ok),
    }
    report["transport"] = check_transport(jobs)
    return report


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
        for _ in range(max_tokens):
            logits = np.asarray(logits_fn(np.array(buf, np.int32)))
            token = int(np.argmax(logits[len(ids) + len(generated) - 1]))
            generated.append(token)
            buf[len(ids) + len(generated) - 1] = token
            if token == eos:
                break
        replies.append({"item_id": job.item_id, "text": decode(generated), "n_tokens": len(generated)})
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
        replies.append({"item_id": job.item_id, "text": text, "n_tokens": 0})
    return replies


def run_qwen(prompts: list[dict], model: str, root: Path, manifest: Path, max_tokens: int, limit: int | None) -> list[dict]:
    """Greedy generation for the validated local Qwen donors. GPU host; sees no grading data."""
    import functools

    from experiments import qwen_decide
    from experiments.qwen_forward import forward
    from experiments.qwen_reader import reader
    from experiments.qwen_reference import reference

    import jax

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
    replies = []
    rows = prompts if limit is None else prompts[:limit]
    with jax.default_matmul_precision("highest"):
        for index, row in enumerate(rows):
            formatted = qwen_decide.format_prompt(model, row["prompt"])
            ids = qwen_decide.encode_text(tok, formatted)
            require(len(ids) < qwen_decide.MAX_SEQ_LEN, "prompt too long")
            if index == 0:
                first_logits = np.asarray(forward(weights.config, get, np.array(ids, np.int32)))
                ref = np.asarray(reference(weights.config, get, np.array(ids, np.int32)))
                error = float(np.max(np.abs(first_logits - ref)))
                require(error <= qwen_decide.REF_MAX_ABS_TOL, f"parity error {error}")
                repeat = np.asarray(forward(weights.config, get, np.array(ids, np.int32)))
                require(np.array_equal(first_logits, repeat), "forward not deterministic")
                print(model, "parity", error, flush=True)
            generated: list[int] = []
            stopped = False
            for _ in range(max_tokens):
                logits = np.asarray(forward(weights.config, get, np.array(ids, np.int32)))
                token = int(np.argmax(logits))
                if token == eos:
                    stopped = True
                    break
                generated.append(token)
                ids.append(token)
            text = tok.decode(generated, skip_special_tokens=True)
            replies.append(
                {"item_id": row["item_id"], "text": text, "n_tokens": len(generated), "stopped_on_eos": stopped}
            )
            if (index + 1) % 16 == 0:
                print(model, index + 1, len(rows), flush=True)
    return replies


# --- CLI ---


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", required=True, choices=("transport", "generate", "score", "toy", "scripted"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("Qwen3-4B-Instruct-2507", "Qwen3-8B"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--eval", type=Path, dest="eval_path")
    parser.add_argument("--replies", type=Path)
    parser.add_argument("--donor", default="")
    parser.add_argument("--behavior", choices=("perfect", "broken"))
    parser.add_argument("--max-tokens", type=int, default=N_GENERATION_TOKENS)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)

    if args.mode == "transport":
        jobs = build_jobs(args.seed)
        checks = check_transport(jobs)
        require(checks["ok"], f"transport checks failed: {checks}")
        prompts = [{"item_id": j.item_id, "arm": j.arm, "domain": j.domain, "split": j.split, "prompt": j.prompt} for j in jobs]
        eval_rows = [asdict(j) for j in jobs]
        (args.output / "prompts.json").write_text(json.dumps(prompts, indent=1))
        (args.output / "eval.json").write_text(json.dumps(eval_rows, indent=1))
        (args.output / "transport.json").write_text(json.dumps(checks, indent=1))
        print(f"transport: {len(prompts)} prompts, checks ok", flush=True)
        return 0

    if args.mode == "generate":
        require(args.model and args.root and args.manifest and args.prompts, "generate needs model, root, manifest, prompts")
        prompts = json.loads(args.prompts.read_text())
        replies = run_qwen(prompts, args.model, args.root, args.manifest, args.max_tokens, args.limit)
        (args.output / "replies.json").write_text(json.dumps(replies, indent=1))
        return 0

    if args.mode == "score":
        require(args.eval_path and args.replies, "score needs eval and replies")
        eval_rows = json.loads(args.eval_path.read_text())
        replies = json.loads(args.replies.read_text())
        report = score_replies(eval_rows, replies, donor=args.donor or args.model or "unknown")
        (args.output / "scores.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report["d3"]), flush=True)
        return 0

    if args.mode == "toy":
        jobs = build_jobs(args.seed)
        replies = run_toy(jobs, args.seed, max_tokens=args.max_tokens)
        eval_rows = [asdict(j) for j in jobs]
        report = score_replies(eval_rows, replies, donor="toy-transformer")
        (args.output / "scores.json").write_text(json.dumps(report, indent=1))
        (args.output / "replies.json").write_text(json.dumps(replies, indent=1))
        print("toy run complete; d3:", json.dumps(report["d3"]), flush=True)
        return 0

    if args.mode == "scripted":
        require(args.behavior is not None, "scripted needs --behavior")
        jobs = build_jobs(args.seed)
        replies = run_scripted(jobs, args.behavior)
        eval_rows = [asdict(j) for j in jobs]
        report = score_replies(eval_rows, replies, donor=f"scripted-{args.behavior}")
        (args.output / "scores.json").write_text(json.dumps(report, indent=1))
        print("scripted", args.behavior, "d3:", json.dumps(report["d3"]), flush=True)
        return 0
    raise ValueError(args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
