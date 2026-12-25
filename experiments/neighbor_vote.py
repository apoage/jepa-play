"""Does unanimous local support identify safe menu choices? (J137).

R5 selective choice round 3 after two negatives. Replaces margin calibration
with local agreement (no learned or hindsight cutoff) on the exact 46 J133
clarification prompts from J135 ``auto-choice.json``.

Protocol:
- Load J135 ``auto-choice.json`` using ONLY:
  - ``local_loo``: ``word`` and ``state_id`` (120 J91 local words, seeds 23/25/31)
  - ``external_predictions``: ``qid``, ``exemplar``, ``menu``, ``scores`` (46 J133 prompts, shuffle 96)
- Load J97 static float64 unit vectors via ``static_agreement.load_static_name_vectors``.
- For each unfamiliar exemplar:
  - Rank all 120 distinct normalized local words by cosine similarity
    (dot product of float64 unit vectors), descending similarity then ascending
    ``nav.key``.
  - Defer if local pool is incomplete (not 120 distinct valid local vectors),
    exemplar vector is missing/ambiguous, or ranks 3 and 4 tie on similarity.
  - Primary (``neighbor_vote``): accept iff all top-3 local neighbors share one
    inferred state, that state equals the unique highest of all three J135
    saved centroid scores, and that state appears uniquely in the menu.
  - Control ``centroid_only``: unique highest of all three J135 saved centroid
    scores appears uniquely in the menu (no other threshold).
  - Control ``neighbors_only``: unanimous top-3 local neighbors appear uniquely
    in the menu (same tie/missing/incomplete guards).
- Freeze all primary, control, and reversed-menu choices BEFORE loading J133
  ``example-menu.json`` cooperative menu indices for scoring.
- No source, IDs, J135 outcome/status/choices, trusted perm, labels, gold,
  atlas, J136, fixture ordering, or prior requests enter the selector.

CLI:
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 \\
    .venv/bin/python -m experiments.neighbor_vote \\
    --data-root .data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import static_agreement as s97
from jepa_play import navigator as nav

ROOT = Path(__file__).resolve().parents[1]
J135_JSON_PATH = ROOT / "notes/results/auto-choice.json"
J133_JSON_PATH = ROOT / "notes/results/example-menu.json"
OUT_JSON_PATH = ROOT / "notes/results/neighbor-vote.json"
OUT_MD_PATH = ROOT / "notes/results/neighbor-vote.md"
MAX_JSON_BYTES = 150_000

EXPECTED_LOCAL_POOL_SIZE = 120
MIN_AUTOMATIC = 23
MIN_RECOVERIES_COVERED = 12


def _build_local_pool(
    local_items: list[dict[str, Any]],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
    """Build normalized local pool and menu-state lookup from word + state_id only."""
    seen: dict[str, dict[str, Any]] = {}
    duplicate_keys: list[str] = []
    missing_keys: list[str] = []
    ambiguous_keys: list[str] = []
    word_to_state: dict[str, int] = {}

    for item in local_items:
        word = str(item["word"])
        state_id = int(item["state_id"])
        k = nav.key(word)
        if k in seen:
            duplicate_keys.append(k)
            continue
        word_to_state[k] = state_id
        if k in collisions:
            ambiguous_keys.append(k)
            continue
        if k not in by_key:
            missing_keys.append(k)
            continue
        seen[k] = {
            "word": word,
            "key": k,
            "state_id": state_id,
            "vec": np.asarray(by_key[k], dtype=np.float64),
        }

    pool = sorted(seen.values(), key=lambda r: r["key"])
    complete = (
        len(local_items) == EXPECTED_LOCAL_POOL_SIZE
        and len(pool) == EXPECTED_LOCAL_POOL_SIZE
        and not duplicate_keys
        and not missing_keys
        and not ambiguous_keys
    )
    info = {
        "input_count": len(local_items),
        "valid_distinct_count": len(pool),
        "complete": complete,
        "duplicate_count": len(duplicate_keys),
        "missing_count": len(missing_keys),
        "ambiguous_count": len(ambiguous_keys),
    }
    return pool, word_to_state, info


def _unique_centroid_winner(scores: dict[str, float] | dict[int, float]) -> int | None:
    """Return unique argmax state id from saved centroid scores, or None on tie/incomplete."""
    if len(scores) < 3:
        return None
    items = [(int(k), float(v)) for k, v in scores.items()]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    if items[0][1] == items[1][1]:
        return None
    return items[0][0]


def _menu_choice_for_state(
    state_id: int | None,
    menu: list[str],
    word_to_state: dict[str, int],
) -> tuple[int | None, str | None, str]:
    """Return (idx, word, reason) if ``state_id`` appears uniquely in ``menu``."""
    if state_id is None:
        return None, None, "no_state"
    menu_states: list[int | None] = [word_to_state.get(nav.key(w)) for w in menu]
    if any(s is None for s in menu_states):
        return None, None, "menu_unknown_word"
    matches = [i for i, s in enumerate(menu_states) if s == state_id]
    if len(matches) == 1:
        idx = matches[0]
        return idx, menu[idx], "chosen"
    if len(matches) == 0:
        return None, None, "off_menu"
    return None, None, "menu_duplicate_state"


def select_for_prompt(
    exemplar: str,
    menu: list[str],
    scores: dict[str, float],
    local_pool: list[dict[str, Any]],
    pool_complete: bool,
    word_to_state: dict[str, int],
    by_key: dict[str, np.ndarray],
    collisions: dict[str, list[str]],
) -> dict[str, Any]:
    """Pure selector for one prompt; no source, IDs, outcomes, or fixture order."""
    centroid_state = _unique_centroid_winner(scores)
    centroid_idx, centroid_word, centroid_reason = _menu_choice_for_state(
        centroid_state, menu, word_to_state
    )
    if centroid_state is None:
        centroid_reason = "centroid_tie_or_incomplete"

    ex_key = nav.key(exemplar)
    top4: list[dict[str, Any]] = []
    neighbor_status = "ok"
    neighbor_state: int | None = None

    if not pool_complete:
        neighbor_status = "incomplete_local_pool"
    elif ex_key in collisions:
        neighbor_status = "ambiguous_vector"
    elif ex_key not in by_key:
        neighbor_status = "missing_vector"
    else:
        q = np.asarray(by_key[ex_key], dtype=np.float64)
        ranked: list[tuple[float, str, dict[str, Any]]] = []
        for entry in local_pool:
            sim = float(np.dot(q, entry["vec"]))
            ranked.append((sim, entry["key"], entry))
        ranked.sort(key=lambda t: (-t[0], t[1]))

        top4 = [
            {
                "word": entry["word"],
                "key": entry["key"],
                "state_id": int(entry["state_id"]),
                "similarity": float(sim),
            }
            for sim, _k, entry in ranked[:4]
        ]
        if len(ranked) < 3:
            neighbor_status = "incomplete_local_pool"
        elif len(ranked) >= 4 and ranked[2][0] == ranked[3][0]:
            neighbor_status = "tie_rank_3_4"
        else:
            top3_states = [int(entry["state_id"]) for _sim, _k, entry in ranked[:3]]
            if len(set(top3_states)) == 1:
                neighbor_state = top3_states[0]
                neighbor_status = "unanimous"
            else:
                neighbor_status = "disagreement"

    # Control: neighbors_only
    if neighbor_status == "unanimous":
        nb_idx, nb_word, nb_reason = _menu_choice_for_state(
            neighbor_state, menu, word_to_state
        )
    else:
        nb_idx, nb_word, nb_reason = None, None, neighbor_status

    # Primary: neighbor_vote (unanimous top-3 == unique centroid winner, uniquely in menu)
    if neighbor_status != "unanimous":
        prim_idx, prim_word, prim_status = None, None, neighbor_status
    elif centroid_state is None:
        prim_idx, prim_word, prim_status = None, None, "centroid_tie_or_incomplete"
    elif neighbor_state != centroid_state:
        prim_idx, prim_word, prim_status = None, None, "neighbor_centroid_disagree"
    else:
        prim_idx, prim_word, prim_status = _menu_choice_for_state(
            neighbor_state, menu, word_to_state
        )

    return {
        "top4": top4,
        "neighbor_status": neighbor_status,
        "neighbor_state": neighbor_state,
        "centroid_state": centroid_state,
        "selected_idx": prim_idx,
        "selected_word": prim_word,
        "status": prim_status,
        "centroid_only_idx": centroid_idx,
        "centroid_only_word": centroid_word,
        "centroid_only_status": centroid_reason,
        "neighbors_only_idx": nb_idx,
        "neighbors_only_word": nb_word,
        "neighbors_only_status": nb_reason,
    }


def _score_policy(
    rows: list[dict[str, Any]],
    idx_field: str,
    coop_by_qid: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    automatic = 0
    deferred = 0
    correct = 0
    wrong = 0
    recoveries_covered = 0
    for row in rows:
        pred_idx = row[idx_field]
        ref = coop_by_qid[row["qid"]]
        gold_idx = ref["selected_idx"]
        is_recovery = ref["initial_reason"] == "unknown_goal" and ref["final_reason"] == "answered"
        if pred_idx is None:
            deferred += 1
        else:
            automatic += 1
            if pred_idx == gold_idx:
                correct += 1
                if is_recovery:
                    recoveries_covered += 1
            else:
                wrong += 1
    return {
        "automatic": automatic,
        "deferred": deferred,
        "correct": correct,
        "wrong": wrong,
        "recoveries_covered": recoveries_covered,
    }


def _exemplar_safety(
    rows: list[dict[str, Any]],
    coop_by_qid: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    by_ex: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_ex.setdefault(nav.key(row["exemplar"]), []).append(row)
    distinct = len(by_ex)
    repeated = len(rows) - distinct
    safe_all_correct = 0
    safe_all_deferred = 0
    any_wrong = 0
    for _k, grp in by_ex.items():
        wrongs = sum(
            1
            for r in grp
            if r["selected_idx"] is not None
            and r["selected_idx"] != coop_by_qid[r["qid"]]["selected_idx"]
        )
        chosen = sum(1 for r in grp if r["selected_idx"] is not None)
        if wrongs > 0:
            any_wrong += 1
        elif chosen > 0:
            safe_all_correct += 1
        else:
            safe_all_deferred += 1
    return {
        "total_callbacks": len(rows),
        "distinct_exemplars": distinct,
        "repeated_callbacks": repeated,
        "distinct_any_wrong": any_wrong,
        "distinct_chosen_no_wrong": safe_all_correct,
        "distinct_all_deferred": safe_all_deferred,
    }


def _build_markdown(result: dict[str, Any]) -> str:
    m = result["metrics"]
    ex = result["exemplar_stats"]
    gates = result["gates"]
    lines = [
        "# J137 Neighbor-Vote Selective Choice",
        "",
        f"- **Passed:** `{result['passed']}`",
        f"- **Local pool:** {result['local_pool']['valid_distinct_count']}/{result['local_pool']['input_count']} valid distinct (complete={result['local_pool']['complete']})",
        f"- **Distinct exemplars:** {ex['distinct_exemplars']} / {ex['total_callbacks']} callbacks ({ex['repeated_callbacks']} repeated)",
        f"- **Distinct exemplar safety (primary):** {ex['distinct_chosen_no_wrong']} chosen w/o wrong, {ex['distinct_all_deferred']} all deferred, {ex['distinct_any_wrong']} with any wrong",
        f"- **Local/external overlap:** {result['local_external_overlap']}",
        "",
        "## Results (46 J133 callbacks)",
        "",
        "| Policy | Automatic | Deferred | Correct | Wrong | Recoveries covered |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Primary (`neighbor_vote`) | {m['primary']['automatic']} | {m['primary']['deferred']} | {m['primary']['correct']} | {m['primary']['wrong']} | {m['primary']['recoveries_covered']}/24 |",
        f"| Control (`centroid_only`) | {m['centroid_only']['automatic']} | {m['centroid_only']['deferred']} | {m['centroid_only']['correct']} | {m['centroid_only']['wrong']} | {m['centroid_only']['recoveries_covered']}/24 |",
        f"| Control (`neighbors_only`) | {m['neighbors_only']['automatic']} | {m['neighbors_only']['deferred']} | {m['neighbors_only']['correct']} | {m['neighbors_only']['wrong']} | {m['neighbors_only']['recoveries_covered']}/24 |",
        "",
        "## Primary status breakdown",
        "",
    ]
    for status, count in sorted(result["status_counts"].items()):
        lines.append(f"- `{status}`: {count}")
    lines += [
        "",
        "## Gates",
        "",
    ]
    for k, v in gates.items():
        lines.append(f"- `{k}`: `{v}`")
    lines += [
        "",
        "## Limitations",
        "",
    ]
    for lim in result["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def run(
    data_root: Path,
    j135_path: Path = J135_JSON_PATH,
    j133_path: Path = J133_JSON_PATH,
    out_json_path: Path = OUT_JSON_PATH,
    out_md_path: Path = OUT_MD_PATH,
) -> dict[str, Any]:
    # 1. Load only allowed fields from J135
    j135_raw = json.loads(j135_path.read_text(encoding="utf-8"))
    local_items = [
        {"word": r["word"], "state_id": int(r["state_id"])}
        for r in j135_raw["local_loo"]
    ]
    prompts = [
        {
            "qid": int(r["qid"]),
            "exemplar": str(r["exemplar"]),
            "menu": [str(w) for w in r["menu"]],
            "scores": {str(k): float(v) for k, v in r["scores"].items()},
        }
        for r in j135_raw["external_predictions"]
    ]

    # 2. Load J97 static float64 unit vectors
    by_key, collisions = s97.load_static_name_vectors(data_root)
    local_pool, word_to_state, pool_info = _build_local_pool(local_items, by_key, collisions)

    local_keys = {nav.key(r["word"]) for r in local_items}
    ext_keys = {nav.key(p["exemplar"]) for p in prompts}
    overlap = len(local_keys & ext_keys)

    # 3. Freeze all primary, control, and reversed-menu choices BEFORE loading J133
    frozen_rows: list[dict[str, Any]] = []
    reversed_parity_ok = 0
    for p in prompts:
        sel = select_for_prompt(
            exemplar=p["exemplar"],
            menu=p["menu"],
            scores=p["scores"],
            local_pool=local_pool,
            pool_complete=pool_info["complete"],
            word_to_state=word_to_state,
            by_key=by_key,
            collisions=collisions,
        )
        rev_sel = select_for_prompt(
            exemplar=p["exemplar"],
            menu=list(reversed(p["menu"])),
            scores=p["scores"],
            local_pool=local_pool,
            pool_complete=pool_info["complete"],
            word_to_state=word_to_state,
            by_key=by_key,
            collisions=collisions,
        )
        if sel["selected_word"] == rev_sel["selected_word"]:
            reversed_parity_ok += 1
        frozen_rows.append(
            {
                "qid": p["qid"],
                "exemplar": p["exemplar"],
                "menu": p["menu"],
                "scores": p["scores"],
                "reversed_word": rev_sel["selected_word"],
                **sel,
            }
        )

    # 4. Score AFTER freeze against J133 cooperative_menu_cases
    j133_raw = json.loads(j133_path.read_text(encoding="utf-8"))
    schema = list(j133_raw["record_schema"])
    idx_qid = schema.index("qid")
    idx_sel = schema.index("selected_idx")
    idx_init = schema.index("initial_reason")
    idx_final = schema.index("final_reason")
    coop_by_qid: dict[int, dict[str, Any]] = {}
    for row in j133_raw["cooperative_menu_cases"]:
        qid = int(row[idx_qid])
        coop_by_qid[qid] = {
            "selected_idx": row[idx_sel],
            "initial_reason": row[idx_init],
            "final_reason": row[idx_final],
        }

    primary_metrics = _score_policy(frozen_rows, "selected_idx", coop_by_qid)
    centroid_metrics = _score_policy(frozen_rows, "centroid_only_idx", coop_by_qid)
    neighbors_metrics = _score_policy(frozen_rows, "neighbors_only_idx", coop_by_qid)
    ex_stats = _exemplar_safety(frozen_rows, coop_by_qid)

    status_counts: dict[str, int] = {}
    for r in frozen_rows:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

    gates = {
        "automatic_ge_23": primary_metrics["automatic"] >= MIN_AUTOMATIC,
        "recoveries_covered_ge_12": primary_metrics["recoveries_covered"] >= MIN_RECOVERIES_COVERED,
        "zero_wrong_choices": primary_metrics["wrong"] == 0,
        "exact_reversed_spelling_parity": reversed_parity_ok == len(frozen_rows),
        "no_local_external_exemplar_overlap": overlap == 0,
    }
    passed = all(gates.values())

    result: dict[str, Any] = {
        "experiment": "J137-neighbor-vote",
        "config": {
            "k_neighbors": 3,
            "local_pool_expected": EXPECTED_LOCAL_POOL_SIZE,
            "seeds": [23, 25, 31],
            "shuffle_seed": 96,
            "tie_rule": "defer_on_tie_across_ranks_3_4",
            "primary_rule": "unanimous_top3_eq_unique_centroid_winner_uniquely_in_menu",
        },
        "local_pool": pool_info,
        "local_external_overlap": overlap,
        "reversed_spelling_parity": f"{reversed_parity_ok}/{len(frozen_rows)}",
        "exemplar_stats": ex_stats,
        "status_counts": status_counts,
        "metrics": {
            "primary": primary_metrics,
            "centroid_only": centroid_metrics,
            "neighbors_only": neighbors_metrics,
        },
        "gates": gates,
        "passed": passed,
        "limitations": [
            "Fixed development fixture (46 J133 prompts from J135, shuffle 96).",
            "Cached J97 static vectors are shared by both centroid scores and nearest-neighbor lookup.",
            "Repeated exemplars exist (30 distinct exemplars across 46 callbacks).",
            "No live teacher execution, no new holdout, no generalization claim.",
        ],
        "choices": frozen_rows,
    }

    payload = json.dumps(result, separators=(",", ":"))
    if len(payload.encode("utf-8")) >= MAX_JSON_BYTES:
        raise ValueError(
            f"JSON output {len(payload.encode('utf-8'))} bytes exceeds limit {MAX_JSON_BYTES}"
        )
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(payload, encoding="utf-8")
    out_md_path.write_text(_build_markdown(result), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="J137 neighbor-vote selective choice")
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    args = parser.parse_args(argv)
    result = run(args.data_root)
    print(
        f"J137 passed={result['passed']} "
        f"primary={result['metrics']['primary']} "
        f"centroid_only={result['metrics']['centroid_only']} "
        f"neighbors_only={result['metrics']['neighbors_only']} "
        f"gates={result['gates']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
