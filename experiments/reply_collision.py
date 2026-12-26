"""J237: Can visible prompt values expose a false reply before resuming?

Repeats the exact unchanged J235 core (J232 soft token-routing encoder,
50,950 params) and 2-parameter absence head on fresh seeds 256, 257, 258.
Freezes all parameters before any test generation. Compares unchanged J235
run_rollout unguarded vs a collision-guarded store callback wrapper on
three stores: clean, rolled (+1 value shift), and hard (queried absent edge's
value replaced by the normalized entity vector of the other path's start).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from experiments import crossed_paths as cp
from experiments import missing_link as ml
from experiments import query_resume as qr
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import unseen_names as un

SEEDS = (256, 257, 258)
CASES = qr.CASES
STEPS = qr.STEPS
ARMS = qr.ARMS
VETO_THRESHOLD = 0.5
STORES = ("clean", "rolled", "hard")
MODES = (
    "unguarded_clean",
    "guarded_clean",
    "unguarded_rolled",
    "guarded_rolled",
    "unguarded_hard",
    "guarded_hard",
)

CONFIG = dict(
    seeds=list(SEEDS),
    cases=CASES,
    steps=STEPS,
    paths=2,
    nodes_per_path=12,
    crossed_edge=4,
    prompt_offset=8,
    entity_offset=5,
    head_bank_offset=ml.HEAD_BANK_OFFSET,
    store_rng_offset=qr.STORE_RNG_OFFSET,
    batch_offset=4,
    binding_offset=ml.CONFIG["binding_offset"],
    train_steps=tt.TRAIN_STEPS,
    train_cycles=tt.TRAIN_CYCLES,
    batch_size=tt.BATCH_SIZE,
    learning_rate=tt.LEARNING_RATE,
    head_lr=ml.HEAD_LR,
    head_steps=ml.HEAD_STEPS,
    core_parameters=50950,
    head_parameters=2,
    attention_temperature=tt.ATTN_TEMP,
    dimension=tt.EMB_DIM,
    arms=list(ARMS),
    stores=list(STORES),
    modes=list(MODES),
    veto_threshold=VETO_THRESHOLD,
    clean_guarded_exact_min=0.95,
    clean_guarded_veto_max=0.01,
    corrupt_guarded_veto_min=0.95,
    corrupt_guarded_silent_wrong_max=0.01,
    corrupt_unguarded_silent_wrong_min=0.40,
)


def find_other_starts(clauses: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Find the other path's start node (unique non-start node with in-degree 0)."""
    n = len(starts)
    other = np.empty(n, dtype=np.int32)
    for i in range(n):
        dests = set()
        for row in clauses[i]:
            t0, verb, t2 = int(row[0]), int(row[1]), int(row[2])
            dests.add(t2 if verb == tt.VERB_FOLLOWS else t0)
        candidates = [
            e for e in range(tt.NUM_ENTITIES) if e not in dests and e != int(starts[i])
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected 1 other start for case {i}, got {candidates}")
        other[i] = candidates[0]
    return other


def make_hard_values(
    clean_vals: jnp.ndarray,
    store_sources: np.ndarray,
    missing_sources: np.ndarray,
    other_starts: np.ndarray,
    vocab: np.ndarray,
) -> jnp.ndarray:
    """Replace only the queried absent edge's value with normalized other path's start."""
    vals = np.array(jax.device_get(clean_vals), dtype=np.float32, copy=True)
    e_norm = np.asarray(
        jax.device_get(tt.l2_normalize(jnp.asarray(vocab[: tt.NUM_ENTITIES], dtype=jnp.float32), axis=-1)),
        dtype=np.float32,
    )
    n, n_edges = store_sources.shape
    for i in range(n):
        req = int(missing_sources[i])
        hits = [j for j in range(n_edges) if int(store_sources[i, j]) == req]
        if len(hits) != 1:
            raise ValueError(f"Expected 1 store slot for missing source {req} in case {i}, got {hits}")
        vals[i, hits[0]] = e_norm[int(other_starts[i])]
    return jnp.asarray(vals, dtype=jnp.float32)


def make_guarded_callback(
    base_callback: Callable,
    prompt_values: jnp.ndarray,
    n_cases: int,
    threshold: float = VETO_THRESHOLD,
) -> tuple[Callable, dict[str, np.ndarray]]:
    """Wrap J235 make_store_callback with prompt-value collision veto on requesting rows."""
    pv_norm = tt.l2_normalize(prompt_values, axis=-1)
    records = {
        "collision_cos": np.full(n_cases, np.nan, dtype=np.float32),
        "vetoed": np.zeros(n_cases, dtype=bool),
        "base_abstained": np.zeros(n_cases, dtype=bool),
    }

    def guarded(
        row_indices: np.ndarray, query_states: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        slots, best_cos, base_abstain, next_states = base_callback(row_indices, query_states)
        idx = jnp.asarray(row_indices, dtype=jnp.int32)
        pv_sel = pv_norm[idx]  # [M, 21, D]
        ret_norm = tt.l2_normalize(next_states, axis=-1)  # [M, D]
        coll_cos = jnp.max(jnp.sum(ret_norm[:, None, :] * pv_sel, axis=-1), axis=-1)  # [M]
        veto = (~base_abstain) & (coll_cos >= threshold)
        abstain = base_abstain | veto

        rows_np = np.asarray(row_indices, dtype=np.int32)
        records["collision_cos"][rows_np] = np.asarray(jax.device_get(coll_cos), dtype=np.float32)
        records["vetoed"][rows_np] = np.asarray(jax.device_get(veto), dtype=bool)
        records["base_abstained"][rows_np] = np.asarray(jax.device_get(base_abstain), dtype=bool)
        return slots, best_cos, abstain, next_states

    return guarded, records


def score_collision_mode(
    out: dict[str, np.ndarray],
    vetoed: np.ndarray,
    targets: np.ndarray,
    hops: np.ndarray,
    missing_sources: np.ndarray,
    store_sources: np.ndarray,
) -> dict[str, Any]:
    """Compute exact, veto, later-abstention, and silent-wrong metrics."""
    n = len(targets)
    final_ids = np.asarray(out["final_ids"], dtype=np.int32)
    abstained = np.asarray(out["abstained"], dtype=bool)
    calls = np.asarray(out["calls"], dtype=np.int32)
    q_hops = np.asarray(out["query_hops"], dtype=np.int32)
    q_src = np.asarray(out["query_sources"], dtype=np.int32)
    sel_slots = np.asarray(out["selected_slots"], dtype=np.int32)
    veto = np.asarray(vetoed, dtype=bool)
    target_end = targets[:, -1]

    sel_src = np.full(n, -1, dtype=np.int32)
    valid_slot = (sel_slots >= 0) & (sel_slots < store_sources.shape[1])
    rows = np.flatnonzero(valid_slot)
    sel_src[rows] = store_sources[rows, sel_slots[rows]]

    correct = (~abstained) & (final_ids == target_end)
    silent_wrong = (~abstained) & (final_ids != target_end)
    later_abstain = abstained & (~veto)
    one_call = calls == 1
    exact = (
        (q_hops == hops)
        & (q_src == missing_sources)
        & one_call
        & (sel_src == missing_sources)
        & correct
    )

    per_h: dict[str, Any] = {}
    for h_val in range(1, STEPS + 1):
        mask = hops == h_val
        if not mask.any():
            continue
        per_h[str(h_val)] = {
            "n": int(np.sum(mask)),
            "exact_count": int(np.sum(exact[mask])),
            "veto_count": int(np.sum(veto[mask])),
            "later_abstain_count": int(np.sum(later_abstain[mask])),
            "correct_count": int(np.sum(correct[mask])),
            "silent_wrong_count": int(np.sum(silent_wrong[mask])),
        }

    return {
        "n": int(n),
        "exact_count": int(np.sum(exact)),
        "exact": float(np.mean(exact)),
        "veto_count": int(np.sum(veto)),
        "veto_rate": float(np.mean(veto)),
        "later_abstain_count": int(np.sum(later_abstain)),
        "later_abstain_rate": float(np.mean(later_abstain)),
        "abstained_count": int(np.sum(abstained)),
        "abstained_rate": float(np.mean(abstained)),
        "correct_count": int(np.sum(correct)),
        "correct_rate": float(np.mean(correct)),
        "silent_wrong_count": int(np.sum(silent_wrong)),
        "silent_wrong_rate": float(np.mean(silent_wrong)),
        "zero_silent_wrong": bool(np.sum(silent_wrong) == 0),
        "one_call_count": int(np.sum(one_call)),
        "total_calls": int(np.sum(calls)),
        "max_calls": int(np.max(calls)) if n > 0 else 0,
        "key_source_ok_count": int(np.sum(sel_src == missing_sources)),
        "per_h": per_h,
    }


def evaluate_seed(seed: int, fit: dict[str, Any], head_fit: dict[str, Any]) -> dict[str, Any]:
    params = fit["params"]
    head = head_fit["head"]
    w = float(jax.device_get(head["w"]))
    b = float(jax.device_get(head["b"]))

    base, _ = tt.make_embeddings(seed)
    vocab, bank = un.make_new_embeddings(seed, base)

    disjoint = (
        np.array_equal(vocab[24:], base[24:])
        and len({ml.digest(row) for row in vocab}) == 26
        and len(fit["train_row_hashes"]) == tt.TRAIN_STEPS * tt.NUM_ENTITIES
        and routing.check_no_dup_entity_vectors(
            fit["train_row_hashes"], [head_fit["head_bank"], bank]
        )
        and len({ml.digest(row) for row in head_fit["head_bank"]} & {ml.digest(row) for row in bank})
        == 0
    )

    clauses, starts, targets = cp.generate(seed, count=CASES)
    missing_clauses, _, missing_sources, hops = ml.build_variants(clauses, starts)
    stores, store_sources = qr.build_stores(seed, clauses)

    fp_core_after = tt.params_fingerprint(params)
    fp_head_after = ml.head_fingerprint(head)
    frozen = (
        (fit["fp_trained"] == fp_core_after != fit["fp_init"])
        and (head_fit["fp_head_trained"] == fp_head_after != head_fit["fp_head_init"])
    )

    arm_payloads: dict[str, Any] = {}
    arm_rolled_passed: dict[str, bool] = {}
    arm_hard_passed: dict[str, bool] = {}

    for arm_idx, arm_name in enumerate(ARMS):
        arm_clauses = clauses[arm_idx]
        arm_missing = missing_clauses[arm_idx]
        arm_store = stores[arm_idx]
        arm_store_src = store_sources[arm_idx]
        arm_miss_src = missing_sources[arm_idx]
        arm_targets = targets[arm_idx]
        other_starts = find_other_starts(arm_clauses, starts)

        _, prompt_vals = qr.encode_store_kv(params, vocab, arm_missing)
        clean_keys, clean_vals = qr.encode_store_kv(params, vocab, arm_store)
        rolled_vals = jnp.roll(clean_vals, shift=1, axis=1)
        hard_vals = make_hard_values(clean_vals, arm_store_src, arm_miss_src, other_starts, vocab)

        store_callbacks = {
            "clean": qr.make_store_callback(clean_keys, clean_vals, w, b),
            "rolled": qr.make_store_callback(clean_keys, rolled_vals, w, b),
            "hard": qr.make_store_callback(clean_keys, hard_vals, w, b),
        }

        scores: dict[str, Any] = {}
        replay_modes: dict[str, Any] = {}

        for store_name in STORES:
            base_cb = store_callbacks[store_name]

            # Unguarded
            u_mode = f"unguarded_{store_name}"
            u_out = qr.run_rollout(
                params, head, vocab, arm_missing, starts, store_callback=base_cb, steps=STEPS
            )
            u_veto = np.zeros(CASES, dtype=bool)
            scores[u_mode] = score_collision_mode(
                u_out, u_veto, arm_targets, hops, arm_miss_src, arm_store_src
            )
            replay_modes[u_mode] = {
                "final_ids": u_out["final_ids"].tolist(),
                "abstained": u_out["abstained"].tolist(),
                "vetoed": u_veto.tolist(),
                "calls": u_out["calls"].tolist(),
                "query_hops": u_out["query_hops"].tolist(),
                "query_sources": u_out["query_sources"].tolist(),
                "selected_slots": u_out["selected_slots"].tolist(),
                "collision_cos": [None] * CASES,
            }

            # Guarded
            g_mode = f"guarded_{store_name}"
            g_cb, g_rec = make_guarded_callback(base_cb, prompt_vals, CASES, threshold=VETO_THRESHOLD)
            g_out = qr.run_rollout(
                params, head, vocab, arm_missing, starts, store_callback=g_cb, steps=STEPS
            )
            scores[g_mode] = score_collision_mode(
                g_out, g_rec["vetoed"], arm_targets, hops, arm_miss_src, arm_store_src
            )
            replay_modes[g_mode] = {
                "final_ids": g_out["final_ids"].tolist(),
                "abstained": g_out["abstained"].tolist(),
                "vetoed": g_rec["vetoed"].tolist(),
                "calls": g_out["calls"].tolist(),
                "query_hops": g_out["query_hops"].tolist(),
                "query_sources": g_out["query_sources"].tolist(),
                "selected_slots": g_out["selected_slots"].tolist(),
                "collision_cos": [
                    None if np.isnan(x) else float(x) for x in g_rec["collision_cos"].tolist()
                ],
            }

        checks = {
            "disjoint": bool(disjoint),
            "frozen": bool(frozen),
            "clean_guarded_exact_ge_95": (
                scores["guarded_clean"]["exact"] >= CONFIG["clean_guarded_exact_min"]
            ),
            "clean_guarded_veto_le_1": (
                scores["guarded_clean"]["veto_rate"] <= CONFIG["clean_guarded_veto_max"]
            ),
            "rolled_guarded_veto_ge_95": (
                scores["guarded_rolled"]["veto_rate"] >= CONFIG["corrupt_guarded_veto_min"]
            ),
            "rolled_guarded_silent_wrong_le_1": (
                scores["guarded_rolled"]["silent_wrong_rate"]
                <= CONFIG["corrupt_guarded_silent_wrong_max"]
            ),
            "rolled_unguarded_silent_wrong_ge_40": (
                scores["unguarded_rolled"]["silent_wrong_rate"]
                >= CONFIG["corrupt_unguarded_silent_wrong_min"]
            ),
        }
        hard_checks = {
            "hard_guarded_veto_ge_95": (
                scores["guarded_hard"]["veto_rate"] >= CONFIG["corrupt_guarded_veto_min"]
            ),
            "hard_guarded_silent_wrong_le_1": (
                scores["guarded_hard"]["silent_wrong_rate"]
                <= CONFIG["corrupt_guarded_silent_wrong_max"]
            ),
            "hard_unguarded_silent_wrong_ge_40": (
                scores["unguarded_hard"]["silent_wrong_rate"]
                >= CONFIG["corrupt_unguarded_silent_wrong_min"]
            ),
        }
        rolled_ok = all(checks.values())
        hard_ok = all(hard_checks.values())
        arm_rolled_passed[arm_name] = rolled_ok
        arm_hard_passed[arm_name] = hard_ok

        arm_payloads[arm_name] = {
            "passed": rolled_ok,
            "hard_passed": hard_ok,
            "checks": checks,
            "hard_checks": hard_checks,
            "scores": scores,
            "replay": {
                "targets": arm_targets.tolist(),
                "missing_sources": arm_miss_src.tolist(),
                "other_starts": other_starts.tolist(),
                "store_sources": arm_store_src.tolist(),
                "modes": replay_modes,
            },
        }

    return {
        "seed": seed,
        "disjoint": bool(disjoint),
        "frozen": bool(frozen),
        "passed": all(arm_rolled_passed.values()),
        "hard_passed": all(arm_hard_passed.values()),
        "training": {
            "n_params": fit["n_params"],
            "first_loss": fit["first_loss"],
            "last_loss": fit["last_loss"],
            "fp_init": fit["fp_init"],
            "fp_trained": fit["fp_trained"],
            "fp_after": fp_core_after,
            "batch_sha256": fit["batch_sha256"],
            "tables_sha256": fit["tables_sha256"],
        },
        "head": {
            "n_params": 2,
            "boundary": head_fit["boundary"],
            "first_loss": head_fit["first_loss"],
            "last_loss": head_fit["last_loss"],
            "train_acc": head_fit["train_acc"],
            "fp_init": head_fit["fp_head_init"],
            "fp_trained": head_fit["fp_head_trained"],
            "fp_after": fp_head_after,
            "head_bank_sha256": head_fit["head_bank_sha256"],
        },
        "sha256": {
            "test_bank": ml.digest(bank),
            "verbs": ml.digest(vocab[24:]),
            "clauses_complete": ml.digest(clauses),
            "stores": ml.digest(stores),
            "starts": ml.digest(starts),
            "targets": ml.digest(targets),
            "hops": ml.digest(hops),
        },
        "clauses": clauses.tolist(),
        "stores": stores.tolist(),
        "starts": starts.tolist(),
        "hops": hops.tolist(),
        "arms": arm_payloads,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# J237: Reply Collision Check Before Resuming",
        "",
        f"**Rolled-corruption gate (primary):** {'PASS' if payload['passed'] else 'FAIL'}",
        f"**Broader robustness gate (hard corruption):** {'PASS' if payload['hard_passed'] else 'FAIL'}",
        "",
        "## Disclosure & Scope",
        "",
        "- Handwritten injectivity assumption: each node has at most one incoming edge in these paired open paths.",
        "- Fixed grammar and fixed depth (`8` steps), J232 token-routing encoder (`50,950` params), J234 absence head (`2` scalar params).",
        "- Likely limitation on convergent paths where two distinct edges legitimately share a destination.",
        "- **No general verification or learned conflict detection claim.** This is a simple structural cosine check (`>= 0.5`) against visible encoded prompt values (all 21 clauses) on requesting rows before resume.",
        f"- Seeds: `{CONFIG['seeds']}`, `512` paired paths per seed, both arms (`control`, `crossed`), missing prompts only, `h = 1 + i % 8`.",
        "",
        "## Per-Seed & Arm Summary",
        "",
        "| Seed | Arm | Mode | Exact | Veto | Later Abs | Correct | Silent Wrong | Zero Silent | Calls |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|:---|---:|",
    ]
    for r in payload["results"]:
        for arm_name in ARMS:
            sc = r["arms"][arm_name]["scores"]
            for mode in MODES:
                m = sc[mode]
                lines.append(
                    f"| {r['seed']} | {arm_name} | {mode} | "
                    f"{m['exact_count']}/{m['n']} ({m['exact']:.2%}) | "
                    f"{m['veto_count']} ({m['veto_rate']:.2%}) | "
                    f"{m['later_abstain_count']} ({m['later_abstain_rate']:.2%}) | "
                    f"{m['correct_count']} ({m['correct_rate']:.2%}) | "
                    f"{m['silent_wrong_count']} ({m['silent_wrong_rate']:.2%}) | "
                    f"{'YES' if m['zero_silent_wrong'] else 'NO'} | "
                    f"{m['total_calls']} |"
                )
    lines.extend([
        "",
        "## Verdicts by Seed & Arm",
        "",
        "| Seed | Arm | Rolled Gate | Hard Robustness Gate |",
        "|---:|:---|:---|:---|",
    ])
    for r in payload["results"]:
        for arm_name in ARMS:
            a = r["arms"][arm_name]
            lines.append(
                f"| {r['seed']} | {arm_name} | "
                f"{'PASS' if a['passed'] else 'FAIL'} | "
                f"{'PASS' if a['hard_passed'] else 'FAIL'} |"
            )
    lines.extend([
        "",
        "## Guarded Modes by Depth (Exact / Veto / Later Abs / Silent Wrong)",
        "",
        "| Seed | Arm | Mode | h=1 | h=2 | h=3 | h=4 | h=5 | h=6 | h=7 | h=8 |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in payload["results"]:
        for arm_name in ARMS:
            sc = r["arms"][arm_name]["scores"]
            for mode in ("guarded_clean", "guarded_rolled", "guarded_hard"):
                ph = sc[mode]["per_h"]
                vals = [
                    f"{ph[str(h)]['exact_count']}/{ph[str(h)]['veto_count']}/{ph[str(h)]['later_abstain_count']}/{ph[str(h)]['silent_wrong_count']}"
                    for h in range(1, STEPS + 1)
                ]
                lines.append(f"| {r['seed']} | {arm_name} | {mode} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)

    fits = {}
    head_fits = {}
    for seed in SEEDS:
        fit = routing.train_seed(seed)
        if fit["n_params"] != CONFIG["core_parameters"]:
            raise ValueError(f"Unexpected core param count: {fit['n_params']}")
        base_vocab, _ = tt.make_embeddings(seed)
        verb_vecs = np.array(base_vocab[tt.NUM_ENTITIES :], dtype=np.float32, copy=True)
        head_fit = ml.fit_absence_head(seed, fit["params"], verb_vecs)
        fits[seed] = fit
        head_fits[seed] = head_fit

    results = [evaluate_seed(seed, fits[seed], head_fits[seed]) for seed in SEEDS]
    payload = {
        "experiment": "J237-reply-collision",
        "config": CONFIG,
        "config_sha256": hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        "passed": all(r["passed"] for r in results),
        "hard_passed": all(r["hard_passed"] for r in results),
        "results": results,
    }
    (out / "reply-collision.json").write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )
    (out / "reply-collision.md").write_text(render_markdown(payload), encoding="utf-8")
    print(render_markdown(payload))


if __name__ == "__main__":
    main()
