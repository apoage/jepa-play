"""J238: Stream the live text reasoning state with each response.

Connects actual offline, resumed, and rejected J235/J237 responses to
asynchronous visual expression using ExpressionStream and LatentVisualRenderer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from experiments import crossed_paths as cp
from experiments import missing_link as ml
from experiments import query_resume as qr
from experiments import reply_collision as rc
from experiments import text_transitions as tt
from experiments import token_routing as routing
from experiments import unseen_names as un
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, RenderedTile, tile_digest

SEED = 259
CASES_PER_ARM = 16
RENDERER_SIZE = 16
RENDERER_SEED = 25
BARRIER_TIMEOUT_S = 10.0

ARMS = qr.ARMS
MODES = (
    "offline_complete",
    "offline_missing",
    "clean_missing",
    "unavailable_missing",
    "guarded_rolled_missing",
    "guarded_hard_missing",
)

CONFIG = dict(
    seed=SEED,
    full_cases=qr.CASES,
    cases_per_arm=CASES_PER_ARM,
    steps=qr.STEPS,
    arms=list(ARMS),
    modes=list(MODES),
    total_responses=len(ARMS) * len(MODES) * CASES_PER_ARM,
    renderer_size=RENDERER_SIZE,
    renderer_seed=RENDERER_SEED,
    latent_dim=tt.EMB_DIM,
    veto_threshold=rc.VETO_THRESHOLD,
    core_parameters=qr.CONFIG["core_parameters"],
    head_parameters=qr.CONFIG["head_parameters"],
    store_rng_offset=qr.STORE_RNG_OFFSET,
    head_bank_offset=ml.HEAD_BANK_OFFSET,
    barrier_timeout_s=BARRIER_TIMEOUT_S,
)


def state_hash(vec: np.ndarray) -> str:
    """Short deterministic hash of a continuous float32 latent vector."""
    arr = np.ascontiguousarray(np.asarray(vec, dtype=np.float32))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def format_response_text(final_id: int, abstained: bool) -> str:
    """Deterministic template text based on actual decision only."""
    if abstained:
        return "Abstain"
    return f"Endpoint: {int(final_id)}"


def _decisions_equal(off_out: dict[str, np.ndarray], on_out: dict[str, np.ndarray]) -> bool:
    """Check exact equality of all decision fields including calls and NaN positions."""
    keys = (
        "final_ids",
        "abstained",
        "calls",
        "query_hops",
        "query_sources",
        "selected_slots",
    )
    for k in keys:
        if not np.array_equal(off_out[k], on_out[k]):
            return False
    return bool(np.array_equal(off_out["query_best_cos"], on_out["query_best_cos"], equal_nan=True))


def verify_coverage_and_digests(
    segments: list[dict[str, Any]],
    tiles: list[RenderedTile],
    ref_digests: list[str],
) -> dict[str, Any]:
    """Verify 1:1 ordered segment-to-tile coverage and exact digest matching."""
    n = len(segments)
    count_ok = (len(tiles) == n) and (len(ref_digests) == n)
    order_ok = count_ok and all(
        (int(t.query_id), int(t.segment_index)) == (int(s["query_id"]), int(s["segment_index"]))
        for s, t in zip(segments, tiles)
    )
    digest_ok = count_ok and all(
        t.digest == ref and t.digest == s["tile_digest"]
        for s, t, ref in zip(segments, tiles, ref_digests)
    )
    unique_tiles = len({t.digest for t in tiles})
    distinct_ok = unique_tiles >= 2
    return {
        "n_segments": n,
        "n_tiles": len(tiles),
        "count_ok": bool(count_ok),
        "order_ok": bool(order_ok),
        "digest_ok": bool(digest_ok),
        "unique_tiles": int(unique_tiles),
        "distinct_ok": bool(distinct_ok),
        "coverage_ok": bool(count_ok and order_ok and digest_ok and distinct_ok),
    }


def _build_batch_specs(
    params: dict[str, jnp.ndarray],
    head: dict[str, jnp.ndarray],
    vocab: np.ndarray,
    clauses: np.ndarray,
    missing_clauses: np.ndarray,
    stores: np.ndarray,
    store_sources: np.ndarray,
    missing_sources: np.ndarray,
    other_starts: np.ndarray,
    slice_n: int,
) -> list[tuple[str, np.ndarray, Callable[[], tuple[Callable | None, dict[str, np.ndarray] | None]]]]:
    """Pre-encode stores for one arm (first slice_n cases) and return fresh-callback factories."""
    w = float(jax.device_get(head["w"]))
    b = float(jax.device_get(head["b"]))

    arm_clauses = clauses[:slice_n]
    arm_missing = missing_clauses[:slice_n]
    arm_store = stores[:slice_n]
    arm_store_src = store_sources[:slice_n]
    arm_miss_src = missing_sources[:slice_n]
    arm_other_starts = other_starts[:slice_n]

    _, prompt_vals = qr.encode_store_kv(params, vocab, arm_missing)
    clean_keys, clean_vals = qr.encode_store_kv(params, vocab, arm_store)
    rolled_vals = jnp.roll(clean_vals, shift=1, axis=1)
    hard_vals = rc.make_hard_values(
        clean_vals, arm_store_src, arm_miss_src, arm_other_starts, vocab
    )
    unavail_store, _ = qr.make_unavailable_store(arm_store, arm_store_src, arm_miss_src)
    unavail_keys, unavail_vals = qr.encode_store_kv(params, vocab, unavail_store)

    def none_factory():
        return None, None

    def clean_factory():
        return qr.make_store_callback(clean_keys, clean_vals, w, b), None

    def unavail_factory():
        return qr.make_store_callback(unavail_keys, unavail_vals, w, b), None

    def guarded_rolled_factory():
        base_cb = qr.make_store_callback(clean_keys, rolled_vals, w, b)
        return rc.make_guarded_callback(base_cb, prompt_vals, slice_n, threshold=rc.VETO_THRESHOLD)

    def guarded_hard_factory():
        base_cb = qr.make_store_callback(clean_keys, hard_vals, w, b)
        return rc.make_guarded_callback(base_cb, prompt_vals, slice_n, threshold=rc.VETO_THRESHOLD)

    return [
        ("offline_complete", arm_clauses, none_factory),
        ("offline_missing", arm_missing, none_factory),
        ("clean_missing", arm_missing, clean_factory),
        ("unavailable_missing", arm_missing, unavail_factory),
        ("guarded_rolled_missing", arm_missing, guarded_rolled_factory),
        ("guarded_hard_missing", arm_missing, guarded_hard_factory),
    ]


def _score_batch_summary(
    mode: str,
    out: dict[str, np.ndarray],
    targets: np.ndarray,
    hops: np.ndarray,
    missing_sources: np.ndarray,
    store_sources: np.ndarray,
    vetoed: np.ndarray | None,
) -> dict[str, Any]:
    n = len(targets)
    final_ids = np.asarray(out["final_ids"], dtype=np.int32)
    abstained = np.asarray(out["abstained"], dtype=bool)
    correct = (~abstained) & (final_ids == targets[:, -1])
    wrong = (~abstained) & (final_ids != targets[:, -1])
    veto_count = int(np.sum(vetoed)) if vetoed is not None else 0
    return {
        "n": int(n),
        "correct_count": int(np.sum(correct)),
        "accuracy": float(np.mean(correct)),
        "abstained_count": int(np.sum(abstained)),
        "abstention_rate": float(np.mean(abstained)),
        "hard_wrong_count": int(np.sum(wrong)),
        "veto_count": veto_count,
        "total_calls": int(np.sum(out["calls"])),
    }


def evaluate_seed(
    seed: int,
    fit: dict[str, Any],
    head_fit: dict[str, Any],
    *,
    cases_per_arm: int = CASES_PER_ARM,
    barrier_timeout_s: float = BARRIER_TIMEOUT_S,
) -> dict[str, Any]:
    params = fit["params"]
    head = head_fit["head"]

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

    clauses, starts, targets = cp.generate(seed, count=qr.CASES)
    missing_clauses, _, missing_sources, hops = ml.build_variants(clauses, starts)
    stores, store_sources = qr.build_stores(seed, clauses)

    starts_s = starts[:cases_per_arm]
    hops_s = hops[:cases_per_arm]

    fp_core_before = tt.params_fingerprint(params)
    fp_head_before = ml.head_fingerprint(head)

    arm_batches: list[tuple[str, int, list[tuple[str, np.ndarray, Callable]]]] = []
    arm_meta: dict[str, dict[str, np.ndarray]] = {}
    for arm_idx, arm_name in enumerate(ARMS):
        other_starts = rc.find_other_starts(clauses[arm_idx], starts)
        batches = _build_batch_specs(
            params,
            head,
            vocab,
            clauses[arm_idx],
            missing_clauses[arm_idx],
            stores[arm_idx],
            store_sources[arm_idx],
            missing_sources[arm_idx],
            other_starts,
            cases_per_arm,
        )
        arm_batches.append((arm_name, arm_idx, batches))
        arm_meta[arm_name] = {
            "targets": targets[arm_idx, :cases_per_arm],
            "missing_sources": missing_sources[arm_idx, :cases_per_arm],
            "store_sources": store_sources[arm_idx, :cases_per_arm],
        }

    # Exercise every callback and batch shape before either timed pass.
    for _, _, batches in arm_batches:
        for _, clauses_warm, factory in batches:
            for observer in (None, lambda _: None):
                callback, _ = factory()
                qr.run_rollout(params, head, vocab, clauses_warm, starts_s,
                               store_callback=callback, steps=qr.STEPS, observer=observer)

    off_text = []
    on_vetoed = []
    # 1. Observer OFF pass
    off_outputs: list[dict[str, np.ndarray]] = []
    off_vetoed: list[np.ndarray | None] = []
    t_off_start = time.perf_counter()
    for _arm_name, _arm_idx, batches in arm_batches:
        for _mode_name, mode_clauses, cb_factory in batches:
            cb, rec = cb_factory()
            out = qr.run_rollout(
                params, head, vocab, mode_clauses, starts_s, store_callback=cb, steps=qr.STEPS
            )
            off_text.extend(format_response_text(int(fid), bool(abstained))
                            for fid, abstained in zip(out["final_ids"], out["abstained"]))
            off_outputs.append(out)
            off_vetoed.append(rec["vetoed"] if rec is not None else None)
    text_latency_off_s = time.perf_counter() - t_off_start

    # 2. Observer ON pass with blocked renderer Event barrier
    renderer = LatentVisualRenderer(latent_dim=tt.EMB_DIM, size=RENDERER_SIZE, seed=RENDERER_SEED)
    worker_entered = threading.Event()
    release_barrier = threading.Event()

    def blocked_render(latent: np.ndarray) -> np.ndarray:
        if not worker_entered.is_set():
            worker_entered.set()
            if not release_barrier.wait(timeout=barrier_timeout_s):
                raise TimeoutError("Renderer barrier timed out before release")
        return renderer.render(latent)

    on_outputs: list[dict[str, np.ndarray]] = []
    captured_latents: list[np.ndarray] = []
    segments: list[dict[str, Any]] = []
    query_id = 0
    worker_entered_first_batch = False
    pending_before_release = 0
    tiles_before_release = 0
    all_text_sent_while_blocked = False

    with ExpressionStream(blocked_render, keep_tiles=True) as stream:
        t_on_start = time.perf_counter()
        batch_idx = 0
        for arm_name, _arm_idx, batches in arm_batches:
            for mode_name, mode_clauses, cb_factory in batches:
                cb, _rec = cb_factory()
                latest_cur: list[np.ndarray] = []

                def observe(cur_copy: np.ndarray, _holder: list[np.ndarray] = latest_cur) -> None:
                    _holder.append(cur_copy)

                out = qr.run_rollout(
                    params,
                    head,
                    vocab,
                    mode_clauses,
                    starts_s,
                    store_callback=cb,
                    steps=qr.STEPS,
                    observer=observe,
                )
                on_vetoed.append(_rec["vetoed"] if _rec is not None else None)
                on_outputs.append(out)
                cur_batch = latest_cur[0]
                for i in range(cases_per_arm):
                    fid = int(out["final_ids"][i])
                    abs_flag = bool(out["abstained"][i])
                    text = format_response_text(fid, abs_flag)
                    lat = np.array(cur_batch[i], dtype=np.float32, copy=True)
                    captured_latents.append(lat)
                    stream.submit(query_id, 0, lat)
                    segments.append(
                        {
                            "query_id": query_id,
                            "segment_index": 0,
                            "arm": arm_name,
                            "mode": mode_name,
                            "case_index": i,
                            "text": text,
                            "final_id": fid,
                            "abstained": abs_flag,
                            "state_hash": state_hash(lat),
                        }
                    )
                    query_id += 1
                if batch_idx == 0:
                    worker_entered_first_batch = worker_entered.wait(timeout=barrier_timeout_s)
                batch_idx += 1

        text_latency_on_s = time.perf_counter() - t_on_start
        pending_before_release = stream.pending_count
        tiles_before_release = len(stream.results())
        all_text_sent_while_blocked = bool(
            worker_entered_first_batch
            and tiles_before_release == 0
            and pending_before_release == (len(segments) - 1)
        )
        release_barrier.set()
        tiles = stream.drain()

    # Synchronous reference digests (outside latency timing)
    ref_digests: list[str] = []
    example_tiles: dict[str, dict[str, Any]] = {}
    for seg, tile, lat in zip(segments, tiles, captured_latents):
        ref_rgb = renderer.render(lat)
        ref_dig = tile_digest(ref_rgb)
        ref_digests.append(ref_dig)
        seg["tile_digest"] = tile.digest
        seg["ref_digest"] = ref_dig
        mode_name = seg["mode"]
        if mode_name not in example_tiles and tile.rgb is not None:
            example_tiles[mode_name] = {
                "query_id": seg["query_id"],
                "segment_index": seg["segment_index"],
                "arm": seg["arm"],
                "text": seg["text"],
                "digest": tile.digest,
                "rgb": tile.rgb.tolist(),
            }

    # Verify decisions on/off
    decisions_identical = off_text == [seg["text"] for seg in segments] and all(
        np.array_equal(a, b) for a, b in zip(off_vetoed, on_vetoed)
    ) and len(off_outputs) == len(on_outputs) and all(
        _decisions_equal(off_o, on_o) for off_o, on_o in zip(off_outputs, on_outputs)
    )

    # Verify coverage and digests
    coverage = verify_coverage_and_digests(segments, tiles, ref_digests)

    # Verify frozen fits
    fp_core_after = tt.params_fingerprint(params)
    fp_head_after = ml.head_fingerprint(head)
    frozen = (
        (fit["fp_trained"] == fp_core_before == fp_core_after != fit["fp_init"])
        and (head_fit["fp_head_trained"] == fp_head_before == fp_head_after != head_fit["fp_head_init"])
    )

    # Aggregate metrics by mode
    mode_metrics: dict[str, dict[str, Any]] = {}
    b_idx = 0
    for arm_name, _arm_idx, batches in arm_batches:
        meta = arm_meta[arm_name]
        for mode_name, _mode_clauses, _cb_factory in batches:
            summary = _score_batch_summary(
                mode_name,
                on_outputs[b_idx],
                meta["targets"],
                hops_s,
                meta["missing_sources"],
                meta["store_sources"],
                off_vetoed[b_idx],
            )
            agg = mode_metrics.setdefault(
                mode_name,
                {
                    "n": 0,
                    "correct_count": 0,
                    "abstained_count": 0,
                    "hard_wrong_count": 0,
                    "veto_count": 0,
                    "total_calls": 0,
                },
            )
            for k in agg:
                agg[k] += summary[k]
            b_idx += 1

    for m in mode_metrics.values():
        m["accuracy"] = float(m["correct_count"] / m["n"]) if m["n"] else 0.0
        m["abstention_rate"] = float(m["abstained_count"] / m["n"]) if m["n"] else 0.0

    checks = {
        "disjoint": bool(disjoint),
        "frozen": bool(frozen),
        "decisions_identical": bool(decisions_identical),
        "all_192_responses": len(segments) == CONFIG["total_responses"],
        "coverage_and_order": bool(coverage["count_ok"] and coverage["order_ok"]),
        "digests_match_reference": bool(coverage["digest_ok"]),
        "at_least_two_distinct_tiles": bool(coverage["distinct_ok"]),
        "worker_entered_first_batch": bool(worker_entered_first_batch),
        "all_text_sent_while_blocked": bool(all_text_sent_while_blocked),
    }
    passed = all(checks.values())

    return {
        "seed": seed,
        "passed": passed,
        "checks": checks,
        "training": {
            "n_params": fit["n_params"],
            "fp_init": fit["fp_init"],
            "fp_trained": fit["fp_trained"],
            "fp_after": fp_core_after,
            "first_loss": fit["first_loss"],
            "last_loss": fit["last_loss"],
        },
        "head": {
            "n_params": 2,
            "fp_init": head_fit["fp_head_init"],
            "fp_trained": head_fit["fp_head_trained"],
            "fp_after": fp_head_after,
            "train_acc": head_fit["train_acc"],
        },
        "timing": {
            "text_latency_off_s": float(text_latency_off_s),
            "text_latency_on_s": float(text_latency_on_s),
            "overhead_s": float(text_latency_on_s - text_latency_off_s),
            "pending_before_release": int(pending_before_release),
            "tiles_before_release": int(tiles_before_release),
        },
        "coverage": coverage,
        "decisions": {name: [{key: value.tolist() for key, value in batch.items()
                              if key != "query_best_cos"} for batch in outputs]
                      for name, outputs in (("off", off_outputs), ("on", on_outputs))},
        "mode_metrics": mode_metrics,
        "segments": segments,
        "example_tiles": example_tiles,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    r = payload["result"]
    lines = [
        "# J238: Query Expression (Asynchronous Visual Stream)",
        "",
        f"**Overall gate:** {'PASS' if payload['passed'] else 'FAIL'}",
        "",
        "## Config & Disclosure",
        "",
        f"- Seed: `{CONFIG['seed']}` (unchanged J235 core `50,950` params, J234 head `2` params, frozen before test).",
        f"- Evaluated first `{CONFIG['cases_per_arm']}` cases per arm (`{len(ARMS)}` arms × `{len(MODES)}` modes = `{CONFIG['total_responses']}` responses).",
        f"- Renderer: `LatentVisualRenderer(latent_dim={CONFIG['latent_dim']}, size={CONFIG['renderer_size']}, seed={CONFIG['renderer_seed']})` on a dedicated `ExpressionStream` worker thread.",
        "- No truth, mode, ids, or status passed as pixel input. Renders actual continuous final state, including stopped state for abstentions. No claim of trust or language progress.",
        "",
        "## Checks",
        "",
        "| Check | Status |",
        "|:---|:---|",
    ]
    for k, v in r["checks"].items():
        lines.append(f"| `{k}` | {'PASS' if v else 'FAIL'} |")

    t = r["timing"]
    c = r["coverage"]
    lines.extend([
        "",
        "## Latency & Coverage (Descriptive)",
        "",
        f"- Text latency observer OFF: `{t['text_latency_off_s']:.4f} s`",
        f"- Text latency observer ON (while renderer blocked): `{t['text_latency_on_s']:.4f} s`",
        f"- Batch time difference (ON - OFF): `{t['overhead_s']:+.4f} s`",
        f"- Pending before barrier release: `{t['pending_before_release']}` / `{c['n_segments']}` (tiles completed before release: `{t['tiles_before_release']}`)",
        f"- Coverage: `{c['n_tiles']}` / `{c['n_segments']}` tiles, unique digests: `{c['unique_tiles']}`",
        "",
        "## Metrics by Mode",
        "",
        "| Mode | n | Correct | Accuracy | Abstained | Abstain Rate | Hard Wrong | Veto | Calls |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for mode in MODES:
        m = r["mode_metrics"][mode]
        lines.append(
            f"| `{mode}` | {m['n']} | {m['correct_count']} | {m['accuracy']:.2%} | "
            f"{m['abstained_count']} | {m['abstention_rate']:.2%} | "
            f"{m['hard_wrong_count']} | {m['veto_count']} | {m['total_calls']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("notes/results"))
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)

    fit = routing.train_seed(SEED)
    if fit["n_params"] != CONFIG["core_parameters"]:
        raise ValueError(f"Unexpected core param count: {fit['n_params']}")
    base_vocab, _ = tt.make_embeddings(SEED)
    verb_vecs = np.array(base_vocab[tt.NUM_ENTITIES :], dtype=np.float32, copy=True)
    head_fit = ml.fit_absence_head(SEED, fit["params"], verb_vecs)

    result = evaluate_seed(SEED, fit, head_fit)
    payload = {
        "experiment": "J238-query-expression",
        "config": CONFIG,
        "config_sha256": hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        "passed": bool(result["passed"]),
        "result": result,
    }
    (out / "query-expression.json").write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )
    (out / "query-expression.md").write_text(render_markdown(payload), encoding="utf-8")
    print(render_markdown(payload))


if __name__ == "__main__":
    main()
