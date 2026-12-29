"""Teacher input preparation and offline score separation for donor checks.

Standard-library only. Built on top of ``experiments.donor_check``.

Preserves v1 untouched and adds v2, which replaces only the eval distractor
phrase ``"ferry horn sounded twice"`` with ``"ferry horn rang twice"`` in both
the prompt text and ``lexical_items``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import random
from typing import Callable, Iterable, Sequence

from experiments import donor_check

SHUFFLE_SEED = 833
SPLIT_SEEDS: dict[str, int] = {
    "calibration": 804000,
    "eval": 804500,
}

V2_OLD_PHRASE = "ferry horn sounded twice"
V2_NEW_PHRASE = "ferry horn rang twice"
V2_OLD_TOKEN = "sounded"
V2_NEW_TOKEN = "rang"

LIMITATIONS: tuple[str, ...] = (
    "CPU synthetic tests only; no real teacher or model scoring was executed.",
    "Native token disjointness requires a caller-supplied tokenizer callable; "
    "the std-lib regex fallback is not a substitute for the teacher tokenizer.",
    "The cue-only control checks single-token majority-vote shortcuts selected "
    "on calibration only; it does not rule out multi-token or positional heuristics.",
    "v2 changes only 'ferry horn sounded twice' -> 'ferry horn rang twice' in "
    "eval distractors; calibration rows are identical to v1.",
)


def build_v1_rows(
    split: str,
    *,
    seed: int | None = None,
    repeats: int = 1,
) -> list[dict]:
    """Return preserved v1 dataset rows from ``donor_check``."""
    actual_seed = SPLIT_SEEDS[split] if (seed is None and split in SPLIT_SEEDS) else seed
    return donor_check.rows(split, seed=actual_seed, repeats=repeats)


def build_v2_rows(
    split: str,
    *,
    seed: int | None = None,
    repeats: int = 1,
) -> list[dict]:
    """Return v2 rows replacing only ``ferry horn sounded twice`` with ``ferry horn rang twice``.

    Updates both ``prompt`` and ``lexical_items`` while leaving v1 untouched.
    """
    v1_rows = build_v1_rows(split, seed=seed, repeats=repeats)
    out: list[dict] = []
    for row in v1_rows:
        prompt = row["prompt"]
        lexical_items = list(row["lexical_items"])
        if V2_OLD_PHRASE in prompt:
            prompt = prompt.replace(V2_OLD_PHRASE, V2_NEW_PHRASE)
            lexical_items = sorted(
                {V2_NEW_TOKEN if item == V2_OLD_TOKEN else item for item in lexical_items}
            )
        out.append(
            {
                "prompt": prompt,
                "expected": row["expected"],
                "pair": row["pair"],
                "stratum": row["stratum"],
                "lexical_items": lexical_items,
            }
        )
    return out


def split_inputs(
    rows: Sequence[dict],
    *,
    shuffle_seed: int = SHUFFLE_SEED,
) -> tuple[list[dict], list[dict]]:
    """Deterministically shuffle and separate anonymous prompts from offline eval rows.

    Returns ``(prompts, eval_rows)``:
        - ``prompts``: list of ``{"item_id": ..., "prompt": ...}`` only.
          Contains no labels, pair IDs, strata, or lexical items.
        - ``eval_rows``: offline evaluator rows aligned by ``item_id``.
    """
    indices = list(range(len(rows)))
    random.Random(shuffle_seed).shuffle(indices)

    prompts: list[dict] = []
    eval_rows: list[dict] = []
    for pos, orig_idx in enumerate(indices):
        row = rows[orig_idx]
        item_id = f"item_{pos:04d}"
        prompts.append(
            {
                "item_id": item_id,
                "prompt": row["prompt"],
            }
        )
        eval_rows.append(
            {
                "item_id": item_id,
                "expected": row["expected"],
                "pair": row["pair"],
                "stratum": row["stratum"],
                "lexical_items": list(row["lexical_items"]),
                "source_index": orig_idx,
            }
        )
    return prompts, eval_rows


def score_anonymous(
    eval_rows: Sequence[dict],
    responses: Sequence[dict],
) -> dict:
    """Score anonymous ``{"item_id", "answer"}`` responses offline (fail-closed)."""
    expected_ids = [r["item_id"] for r in eval_rows]
    expected_set = set(expected_ids)

    by_id: dict[str, object] = {}
    for resp in responses:
        item_id = resp["item_id"]
        if item_id in by_id:
            raise ValueError(f"Duplicate response for item_id {item_id!r}")
        if item_id not in expected_set:
            raise ValueError(f"Unexpected item_id {item_id!r}")
        by_id[item_id] = resp.get("answer")

    missing = [item_id for item_id in expected_ids if item_id not in by_id]
    if missing:
        raise ValueError(f"Missing responses for {len(missing)} item(s), e.g. {missing[0]!r}")

    aligned_answers = [by_id[item_id] for item_id in expected_ids]
    return donor_check.summarize(eval_rows, aligned_answers)


def check_lexical_disjointness(
    cal_rows: Iterable[dict],
    eval_rows: Iterable[dict],
    tokenize_fn: Callable[[str], Sequence[str | int]],
) -> dict:
    """Check raw and leading-space token disjointness using a supplied tokenizer callable."""
    if not callable(tokenize_fn):
        raise ValueError("tokenize_fn must be callable")

    cal_raw: set[str | int] = set()
    cal_sp: set[str | int] = set()
    for row in cal_rows:
        for item in row["lexical_items"]:
            cal_raw.update(tokenize_fn(item))
            cal_sp.update(tokenize_fn(f" {item}"))

    eval_raw: set[str | int] = set()
    eval_sp: set[str | int] = set()
    for row in eval_rows:
        for item in row["lexical_items"]:
            eval_raw.update(tokenize_fn(item))
            eval_sp.update(tokenize_fn(f" {item}"))

    raw_overlap = sorted(cal_raw & eval_raw, key=str)
    sp_overlap = sorted(cal_sp & eval_sp, key=str)
    all_overlap = sorted((cal_raw | cal_sp) & (eval_raw | eval_sp), key=str)

    return {
        "disjoint": len(all_overlap) == 0,
        "raw_overlap": raw_overlap,
        "leading_space_overlap": sp_overlap,
        "overlap": all_overlap,
        "cal_token_count": len(cal_raw | cal_sp),
        "eval_token_count": len(eval_raw | eval_sp),
    }


def assert_lexical_disjointness(
    cal_rows: Iterable[dict],
    eval_rows: Iterable[dict],
    tokenize_fn: Callable[[str], Sequence[str | int]],
) -> dict:
    """Fail-closed wrapper around :func:`check_lexical_disjointness`."""
    report = check_lexical_disjointness(cal_rows, eval_rows, tokenize_fn)
    if not report["disjoint"]:
        raise ValueError(
            f"Lexical token overlap detected (raw={report['raw_overlap']}, "
            f"leading_space={report['leading_space_overlap']})"
        )
    return report


def _select_cue_only_rule(cal_rows: Sequence[dict]) -> tuple[str, dict[bool, str], float]:
    """Select the single-token presence cue with highest accuracy on calibration rows only."""
    vocab: set[str] = set()
    tokenized_cal: list[tuple[set[str], str]] = []
    for row in cal_rows:
        toks = set(donor_check.default_tokenize(row["prompt"]))
        vocab.update(toks)
        tokenized_cal.append((toks, row["expected"]))

    best_cue = ""
    best_map: dict[bool, str] = {True: "YES", False: "NO"}
    best_acc = -1.0

    for cue in sorted(vocab):
        counts: dict[bool, Counter[str]] = {True: Counter(), False: Counter()}
        for toks, label in tokenized_cal:
            counts[cue in toks][label] += 1
        mapping: dict[bool, str] = {}
        correct = 0
        for present in (True, False):
            c = counts[present]
            pred = "YES" if c["YES"] >= c["NO"] else "NO"
            mapping[present] = pred
            correct += c[pred]
        acc = correct / len(tokenized_cal) if tokenized_cal else 0.0
        if acc > best_acc:
            best_acc = acc
            best_cue = cue
            best_map = mapping

    return best_cue, best_map, best_acc


def evaluate_controls(
    cal_rows: Sequence[dict],
    eval_rows: Sequence[dict],
) -> dict:
    """Evaluate fixed and development-selected cue-only controls per stratum."""
    always_yes = donor_check.summarize(eval_rows, ["YES"] * len(eval_rows))
    always_no = donor_check.summarize(eval_rows, ["NO"] * len(eval_rows))

    cue, mapping, cal_acc = _select_cue_only_rule(cal_rows)
    cue_preds = [
        mapping[cue in set(donor_check.default_tokenize(r["prompt"]))]
        for r in eval_rows
    ]
    cue_summary = donor_check.summarize(eval_rows, cue_preds)

    return {
        "always_YES": {
            "individual_accuracy": always_yes["individual_accuracy"],
            "pair_accuracy": always_yes["pair_accuracy"],
            "per_stratum": always_yes["per_stratum"],
        },
        "always_NO": {
            "individual_accuracy": always_no["individual_accuracy"],
            "pair_accuracy": always_no["pair_accuracy"],
            "per_stratum": always_no["per_stratum"],
        },
        "cue_only": {
            "selected_cue": cue,
            "mapping": {"present": mapping[True], "absent": mapping[False]},
            "calibration_accuracy": cal_acc,
            "individual_accuracy": cue_summary["individual_accuracy"],
            "pair_accuracy": cue_summary["pair_accuracy"],
            "per_stratum": cue_summary["per_stratum"],
        },
        "limitations": list(LIMITATIONS),
    }


def prepare_bundle(
    *,
    version: str = "v2",
    shuffle_seed: int = SHUFFLE_SEED,
    tokenize_fn: Callable[[str], Sequence[str | int]] | None = None,
) -> dict:
    """Build calibration/eval splits, anonymous prompts, disjointness check, and controls."""
    if version == "v1":
        builder = build_v1_rows
    elif version == "v2":
        builder = build_v2_rows
    else:
        raise ValueError(f"Unknown version {version!r}; expected 'v1' or 'v2'")

    cal_rows = builder("calibration", seed=SPLIT_SEEDS["calibration"])
    eval_rows = builder("eval", seed=SPLIT_SEEDS["eval"])
    prompts, eval_anon = split_inputs(eval_rows, shuffle_seed=shuffle_seed)

    tok = donor_check.default_tokenize if tokenize_fn is None else tokenize_fn
    disjointness = check_lexical_disjointness(cal_rows, eval_rows, tok)
    controls = evaluate_controls(cal_rows, eval_rows)

    return {
        "version": version,
        "shuffle_seed": shuffle_seed,
        "split_seeds": dict(SPLIT_SEEDS),
        "prompts": prompts,
        "eval_rows": eval_anon,
        "disjointness": disjointness,
        "controls": controls,
        "limitations": list(LIMITATIONS),
    }
