"""CPU unit tests for J238 query expression integration (no training)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import query_expression as qe
from experiments import query_resume as qr
from experiments import text_transitions as tt
from experiments import token_routing as routing
from jepa_play.expression import ExpressionStream, LatentVisualRenderer, RenderedTile, tile_digest


def _tiny_rollout_inputs():
    rng = np.random.default_rng(7)
    vocab = rng.normal(size=(tt.NUM_ENTITIES + 2, tt.EMB_DIM)).astype(np.float32)
    params = routing.init_params(7)
    head = {"w": jnp.asarray(-1.0, dtype=jnp.float32), "b": jnp.asarray(0.0, dtype=jnp.float32)}
    clauses = np.array(
        [[[0, tt.VERB_FOLLOWS, 1], [1, tt.VERB_FOLLOWS, 2]], [[2, tt.VERB_FOLLOWS, 3], [3, tt.VERB_FOLLOWS, 4]]],
        dtype=np.int32,
    )
    starts = np.array([0, 2], dtype=np.int32)
    return params, head, vocab, clauses, starts


def test_observer_copy_isolation():
    params, head, vocab, clauses, starts = _tiny_rollout_inputs()
    out_off = qr.run_rollout(params, head, vocab, clauses, starts, steps=2)

    captured: list[np.ndarray] = []

    def mutating_observer(cur_copy: np.ndarray) -> None:
        captured.append(cur_copy.copy())
        cur_copy[:] = 999.0

    out_on = qr.run_rollout(
        params, head, vocab, clauses, starts, steps=2, observer=mutating_observer
    )
    assert len(captured) == 1
    assert captured[0].shape == (2, tt.EMB_DIM)
    assert np.array_equal(out_off["final_ids"], out_on["final_ids"])
    assert np.array_equal(out_off["abstained"], out_on["abstained"])
    assert np.array_equal(out_off["calls"], out_on["calls"])


def test_blocked_worker_text_delivery_and_timeout():
    renderer = LatentVisualRenderer(latent_dim=8, size=16, seed=25)
    entered = threading.Event()
    release = threading.Event()

    def blocked_render(latent: np.ndarray) -> np.ndarray:
        if not entered.is_set():
            entered.set()
            if not release.wait(timeout=5.0):
                raise TimeoutError("barrier timeout")
        return renderer.render(latent)

    latents = [np.linspace(-1.0, 1.0, 8, dtype=np.float32) + i * 0.25 for i in range(4)]
    with ExpressionStream(blocked_render, keep_tiles=True) as stream:
        for i, lat in enumerate(latents):
            stream.submit(i, 0, lat)
        assert entered.wait(timeout=2.0)
        assert len(stream.results()) == 0
        assert stream.pending_count == len(latents) - 1
        release.set()
        tiles = stream.drain()

    assert len(tiles) == len(latents)
    for i, (tile, lat) in enumerate(zip(tiles, latents)):
        assert tile.query_id == i
        assert tile.segment_index == 0
        assert tile.digest == tile_digest(renderer.render(lat))

    # Finite timeout fails safely and surfaces TimeoutError on drain
    def timeout_render(_latent: np.ndarray) -> np.ndarray:
        ev = threading.Event()
        if not ev.wait(timeout=0.05):
            raise TimeoutError("finite timeout")
        return np.zeros((16, 16, 3), dtype=np.uint8)

    with pytest.raises(TimeoutError):
        with ExpressionStream(timeout_render, keep_tiles=True) as stream:
            stream.submit(0, 0, latents[0])
            stream.drain()


def test_coverage_order_and_digest_mutation_rejection():
    segs = [
        {"query_id": 0, "segment_index": 0, "tile_digest": "aaa"},
        {"query_id": 1, "segment_index": 0, "tile_digest": "bbb"},
    ]
    tiles = [
        RenderedTile(query_id=0, segment_index=0, digest="aaa"),
        RenderedTile(query_id=1, segment_index=0, digest="bbb"),
    ]
    refs = ["aaa", "bbb"]
    ok = qe.verify_coverage_and_digests(segs, tiles, refs)
    assert ok["coverage_ok"] is True

    # Swapped order rejected
    swapped = qe.verify_coverage_and_digests(segs, list(reversed(tiles)), refs)
    assert swapped["order_ok"] is False
    assert swapped["coverage_ok"] is False

    # Mutated digest rejected
    mutated = qe.verify_coverage_and_digests(segs, tiles, ["aaa", "ccc"])
    assert mutated["digest_ok"] is False
    assert mutated["coverage_ok"] is False

    # Identical tiles (< 2 distinct) rejected
    same_segs = [
        {"query_id": 0, "segment_index": 0, "tile_digest": "aaa"},
        {"query_id": 1, "segment_index": 0, "tile_digest": "aaa"},
    ]
    same_tiles = [
        RenderedTile(query_id=0, segment_index=0, digest="aaa"),
        RenderedTile(query_id=1, segment_index=0, digest="aaa"),
    ]
    distinct = qe.verify_coverage_and_digests(same_segs, same_tiles, ["aaa", "aaa"])
    assert distinct["distinct_ok"] is False
    assert distinct["coverage_ok"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_persisted_replay_verdict_and_hard_errors(suffix):
    path = Path(f"notes/results/query-expression{suffix}.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["experiment"] == "J238-query-expression"
    assert isinstance(payload["passed"], bool)
    res = payload["result"]
    assert len(res["segments"]) == qe.CONFIG["total_responses"]
    assert res["checks"]["decisions_identical"] is True
    assert res["checks"]["all_text_sent_while_blocked"] is True
    assert res["coverage"]["coverage_ok"] is True
    for mode in qe.MODES:
        m = res["mode_metrics"][mode]
        assert "hard_wrong_count" in m
        assert m["n"] == len(qe.ARMS) * qe.CASES_PER_ARM
        assert mode in res["example_tiles"]
        rgb = np.asarray(res["example_tiles"][mode]["rgb"], dtype=np.uint8)
        assert rgb.shape == (qe.RENDERER_SIZE, qe.RENDERER_SIZE, 3)
        assert tile_digest(rgb) == res["example_tiles"][mode]["digest"]
        example = res["example_tiles"][mode]
        assert example["digest"] == res["segments"][example["query_id"]]["tile_digest"]
    assert payload["passed"] and res["passed"] and all(res["checks"].values())
    assert res["timing"]["pending_before_release"] == 191
    assert res["timing"]["tiles_before_release"] == 0
    assert res["decisions"]["off"] == res["decisions"]["on"]
    assert len(res["decisions"]["on"]) == 12
    _, _, targets = qe.cp.generate(qe.SEED, count=qr.CASES)
    counts = {mode: np.zeros(4, dtype=int) for mode in qe.MODES}
    for q, seg in enumerate(res["segments"]):
        batch, case = divmod(q, 16)
        arm, mode_idx = divmod(batch, 6)
        mode = qe.MODES[mode_idx]
        assert (seg["query_id"], seg["segment_index"]) == (q, 0)
        assert (seg["arm"], seg["mode"], seg["case_index"]) == (qe.ARMS[arm], mode, case)
        decision = res["decisions"]["on"][batch]
        fid, abstain = decision["final_ids"][case], decision["abstained"][case]
        assert (seg["final_id"], seg["abstained"]) == (fid, abstain)
        assert seg["text"] == qe.format_response_text(fid, abstain)
        assert seg["tile_digest"] == seg["ref_digest"]
        correct = fid == targets[arm, case, -1]
        counts[mode] += [correct, abstain, not (abstain or correct), decision["calls"][case]]
    for mode, totals in counts.items():
        assert totals.tolist() == [res["mode_metrics"][mode][k] for k in
            ("correct_count", "abstained_count", "hard_wrong_count", "total_calls")]
