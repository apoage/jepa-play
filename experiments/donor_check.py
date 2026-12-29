"""Reusable donor competence harness for paired evidence-verification tasks.

Standard-library only. Generates balanced paired natural-language prompts
requiring two-source binding in the presence of irrelevant distractor facts.
Within each pair, both members share the exact same bag of words and identical
final query; only the assignment of two signs to two named keys is swapped in
one source so the ground-truth answer flips between YES and NO.

Rule:
    YES iff both independent sources assign the same sign to the queried key.
    NO  iff the two independent sources assign opposite signs to the queried key.

Splits:
    - "calibration" (default seed 804000)
    - "eval"        (default seed 804500)

Calibration and eval hold out disjoint sign vocabularies, named keys, sources,
distractor vocabularies, prompt templates, and distractor depths.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import random
import re
from typing import Callable, Iterable, Sequence

DEFAULT_SEEDS: dict[str, int] = {
    "calibration": 804000,
    "eval": 804500,
}

# Disjoint vocabularies and templates per split.
SPLIT_SPECS: dict[str, dict] = {
    "calibration": {
        "sources": [
            ("alpha_log", "beta_log"),
            ("cedar_desk", "birch_desk"),
        ],
        "keys": [
            ("north_gate", "south_gate"),
            ("red_box", "blue_box"),
        ],
        "signs": [
            ("open", "shut"),
            ("warm", "cool"),
        ],
        "distractors": [
            "irrelevant note: courier arrived at dawn",
            "background fact: shelf count stayed steady",
            "unrelated log: lantern oil level normal",
            "side memo: courtyard sweep finished early",
        ],
        "distractor_depths": [1, 2],
        "template_claim": "{source} records {key} as {sign}.",
        "template_join": " ",
        "template_query": "Question: Do both sources agree on {query_key}? Answer YES or NO.",
        "template_prefix": "Evidence: ",
    },
    "eval": {
        "sources": [
            ("quartz_node", "slate_node"),
            ("harbor_watch", "cliff_watch"),
        ],
        "keys": [
            ("inner_valve", "outer_valve"),
            ("east_vault", "west_vault"),
        ],
        "signs": [
            ("active", "idle"),
            ("locked", "clear"),
        ],
        "distractors": [
            "sidebar detail: ferry horn sounded twice",
            "context item: tide gauge remained flat",
            "extra remark: crane brake passed inspection",
            "ancillary entry: beacon lens remained dry",
        ],
        "distractor_depths": [3, 4],
        "template_claim": "Per {source}, {key} is marked {sign};",
        "template_join": " ",
        "template_query": "Verify whether the two reports match for {query_key}. Reply strictly YES or NO.",
        "template_prefix": "Records: ",
    },
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_VALID_LABELS = frozenset({"YES", "NO"})


def default_tokenize(text: str) -> list[str]:
    """Simple whitespace/word-piece tokenizer fallback (std-lib only)."""
    return _TOKEN_RE.findall(text.lower())


def _extract_distractor_lexical(line: str) -> list[str]:
    return [tok for tok in default_tokenize(line) if tok not in {"note", "fact", "log", "memo", "detail", "item", "remark", "entry"}]


def _format_source_block(
    template_claim: str,
    source: str,
    key_order: tuple[str, str],
    assignment: dict[str, str],
) -> list[str]:
    return [
        template_claim.format(source=source, key=k, sign=assignment[k])
        for k in key_order
    ]


def _build_pair(
    *,
    pair_id: str,
    spec: dict,
    rng: random.Random,
    depth: int,
    order: int,
    query_idx: int,
    swapped_source: int,
    sign_polarity: int,
    global_pattern: int,
) -> list[dict]:
    """Build one matched pair sharing the exact same bag of words."""
    src_a, src_b = rng.choice(spec["sources"])
    key_1, key_2 = rng.choice(spec["keys"])
    sign_pos, sign_neg = rng.choice(spec["signs"])

    sources = (src_a, src_b) if order == 0 else (src_b, src_a)
    key_order = (key_1, key_2) if order == 0 else (key_2, key_1)
    query_key = key_order[query_idx]

    # Exactly one key agrees in both members. The second query over
    # identical evidence must reverse the label, ruling out global matching.
    anchor = (sign_pos, sign_neg)[sign_polarity]
    other = (sign_neg, sign_pos)[sign_polarity]
    fixed = {key_1: anchor, key_2: anchor}
    members = []
    for polarity in (global_pattern, 1 - global_pattern):
        assignments = [fixed, fixed]
        signs = (anchor, other) if polarity == 0 else (other, anchor)
        assignments[swapped_source] = dict(zip(key_order, signs))
        members.append((assignments, "YES" if signs[query_idx] == anchor else "NO"))

    chosen_distractors = rng.sample(spec["distractors"], k=depth)
    query_text = spec["template_query"].format(query_key=query_key)

    # Non-template lexical items for tokenizer disjointness checking.
    lexical_items = sorted(
        {
            src_a,
            src_b,
            key_1,
            key_2,
            sign_pos,
            sign_neg,
            *(tok for d in chosen_distractors for tok in _extract_distractor_lexical(d)),
        }
    )

    stratum = f"depth={depth}"

    out: list[dict] = []
    for member_assigns, expected in members:
        parts: list[str] = []
        # Interleave distractors identically in both members
        for idx, src in enumerate(sources):
            parts.extend(
                _format_source_block(
                    spec["template_claim"], src, key_order[::-1] if idx else key_order, member_assigns[idx]
                )
            )
            if idx == 0 and chosen_distractors:
                parts.append(chosen_distractors[0] + ".")
        for d in chosen_distractors[1:]:
            parts.append(d + ".")

        body = spec["template_join"].join(parts)
        prompt = f"{spec['template_prefix']}{body} {query_text}"

        out.append(
            {
                "prompt": prompt,
                "expected": expected,
                "pair": pair_id,
                "stratum": stratum,
                "lexical_items": list(lexical_items),
            }
        )
    return out


def rows(
    split: str,
    *,
    seed: int | None = None,
    repeats: int = 1,
) -> list[dict]:
    """Return JSON-compatible list of balanced paired evidence-verification rows.

    Each row dict contains:
        - prompt: natural-language prompt (no pair IDs or labels)
        - expected: "YES" or "NO"
        - pair: stable pair identifier (separate from prompt)
        - stratum: held-out stratum identifier (e.g. "depth=1")
        - lexical_items: list of non-template words/items used in the prompt
    """
    if split not in SPLIT_SPECS:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_SPECS)}")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    spec = SPLIT_SPECS[split]
    actual_seed = DEFAULT_SEEDS[split] if seed is None else seed
    rng = random.Random(actual_seed)

    result: list[dict] = []
    pair_idx = 0
    for depth in spec["distractor_depths"]:
        for _ in range(repeats):
            for order in (0, 1):
                query_state = rng.getstate()
                for query_idx in (0, 1):
                    rng.setstate(query_state)
                    for swapped_source in (0, 1):
                        for sign_polarity in (0, 1):
                            for global_pattern in (0, 1):
                                pair_id = f"{split}_d{depth}_p{pair_idx:04d}"
                                pair_idx += 1
                                result.extend(
                                    _build_pair(
                                        pair_id=pair_id,
                                        spec=spec,
                                        rng=rng,
                                        depth=depth,
                                        order=order,
                                        query_idx=query_idx,
                                        swapped_source=swapped_source,
                                        sign_polarity=sign_polarity,
                                        global_pattern=global_pattern,
                                    )
                                )
    return result


def parse_answer(raw: object) -> str | None:
    """Fail-closed answer parser: accepts only exact 'YES' or 'NO' (trimmed)."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if cleaned in _VALID_LABELS:
        return cleaned
    return None


def _score_predictions(
    dataset_rows: Sequence[dict],
    predictions: Sequence[object],
) -> dict:
    if len(dataset_rows) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(dataset_rows)} rows vs {len(predictions)} answers"
        )

    n_rows = len(dataset_rows)
    n_valid = 0
    n_invalid = 0
    ind_correct = 0

    pairs: dict[str, list[tuple[bool, bool, str]]] = defaultdict(list)
    stratum_ind: dict[str, list[bool]] = defaultdict(list)
    stratum_invalid: Counter[str] = Counter()
    stratum_pairs: dict[str, list[str]] = defaultdict(list)

    for row, raw_ans in zip(dataset_rows, predictions):
        parsed = parse_answer(raw_ans)
        expected = row["expected"]
        pair_id = row["pair"]
        stratum = row["stratum"]

        is_valid = parsed is not None
        is_correct = is_valid and (parsed == expected)

        if is_valid:
            n_valid += 1
        else:
            n_invalid += 1
            stratum_invalid[stratum] += 1

        if is_correct:
            ind_correct += 1

        pairs[pair_id].append((is_valid, is_correct, stratum))
        stratum_ind[stratum].append(is_correct)
        stratum_pairs[stratum].append(pair_id)

    n_pairs = len(pairs)
    pair_correct = 0
    stratum_pair_correct: Counter[str] = Counter()
    stratum_pair_total: Counter[str] = Counter()

    for _, members in pairs.items():
        stratum = members[0][2]
        stratum_pair_total[stratum] += 1
        if all(is_valid and is_correct for is_valid, is_correct, _ in members):
            pair_correct += 1
            stratum_pair_correct[stratum] += 1

    per_stratum: dict[str, dict] = {}
    for stratum in sorted(stratum_ind):
        s_rows = len(stratum_ind[stratum])
        s_pairs = stratum_pair_total[stratum]
        s_ind_acc = sum(stratum_ind[stratum]) / s_rows if s_rows else 0.0
        s_pair_acc = stratum_pair_correct[stratum] / s_pairs if s_pairs else 0.0
        per_stratum[stratum] = {
            "n_rows": s_rows,
            "n_pairs": s_pairs,
            "n_invalid": int(stratum_invalid[stratum]),
            "individual_accuracy": s_ind_acc,
            "pair_accuracy": s_pair_acc,
        }

    min_stratum_pair_acc = (
        min(v["pair_accuracy"] for v in per_stratum.values()) if per_stratum else 0.0
    )

    return {
        "n_rows": n_rows,
        "n_pairs": n_pairs,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "individual_correct": ind_correct,
        "individual_accuracy": ind_correct / n_rows if n_rows else 0.0,
        "pair_correct": pair_correct,
        "pair_accuracy": pair_correct / n_pairs if n_pairs else 0.0,
        "min_stratum_pair_accuracy": min_stratum_pair_acc,
        "per_stratum": per_stratum,
    }


def summarize(
    dataset_rows: Sequence[dict],
    answers: Sequence[object],
) -> dict:
    """Summarize donor answers against dataset_rows with fail-closed validation.

    Gate before any operation transfer:
        - min_stratum_pair_accuracy >= 0.90
        - min_stratum_pair_accuracy - max(fixed control pair accuracies) >= 0.20
    """
    summary = _score_predictions(dataset_rows, answers)

    always_yes = _score_predictions(dataset_rows, ["YES"] * len(dataset_rows))
    always_no = _score_predictions(dataset_rows, ["NO"] * len(dataset_rows))
    max_control_pair = max(always_yes["pair_accuracy"], always_no["pair_accuracy"])

    summary["controls"] = {
        "always_YES": {
            "individual_accuracy": always_yes["individual_accuracy"],
            "pair_accuracy": always_yes["pair_accuracy"],
        },
        "always_NO": {
            "individual_accuracy": always_no["individual_accuracy"],
            "pair_accuracy": always_no["pair_accuracy"],
        },
    }
    summary["gate_pass"] = bool(
        summary["min_stratum_pair_accuracy"] >= 0.90
        and (summary["min_stratum_pair_accuracy"] - max_control_pair) >= 0.20
    )
    return summary


def check_tokenizer_disjointness(
    cal_rows: Iterable[dict],
    eval_rows: Iterable[dict],
    tokenize_fn: Callable[[str], Sequence[str | int]] | None = None,
) -> dict:
    """Check token-level disjointness of non-template lexical_items between splits."""
    tok = default_tokenize if tokenize_fn is None else tokenize_fn

    cal_tokens: set[str | int] = set()
    for row in cal_rows:
        for item in row["lexical_items"]:
            cal_tokens.update(tok(item))

    eval_tokens: set[str | int] = set()
    for row in eval_rows:
        for item in row["lexical_items"]:
            eval_tokens.update(tok(item))

    overlap = sorted(cal_tokens & eval_tokens, key=str)
    return {
        "disjoint": len(overlap) == 0,
        "cal_token_count": len(cal_tokens),
        "eval_token_count": len(eval_tokens),
        "overlap": overlap,
    }
