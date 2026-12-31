"""Greedy residual capture for the validated local Qwen3 donors, via jepa_play.donor_capture.

The adapter wraps ``experiments.qwen_forward.forward``: one call is one greedy-generation move
on the growing sequence, with the boundary residuals of the last position (the state that
produces the next token). ``step_patched`` injects through the forward pass's ``pulse`` hook for
boundaries 1..L, and through ``start=1`` with a modified embedding state for boundary 0, so the
endpoint interventions of ``jepa_play.endpoints`` run unchanged against a real donor.

Generation side only: the CLI takes anonymous prompts and writes captures. Task labels stay
local and are joined by example id afterwards.

    --mode generate  --model M --root R --manifest F --jobs jobs.json --output OUT
                     [--n-tokens 32] [--chunk 8] [--max-bytes BYTES]

jobs.json: [{"item_id": ..., "prompt": ...}] - prompt text, no grading data. OUT becomes a
``jepa_play.donor_capture.CaptureStore`` (chunk .npz files plus manifest.json).
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from jepa_play.donor_capture import CaptureJob, capture_resume


class QwenAdapter:
    """The validated Qwen3 forward pass as a DonorAdapter."""

    def __init__(
        self, config: dict, get: Callable[[str], Any], num_layers: int, max_seq_len: int = 512, jitted=None
    ):
        self.jitted = jitted  # experiments.qwen_jit.JittedForward; None: the validated op-by-op path
        self.config = config
        self.get = get
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

    def _check(self, ids: Sequence[int]) -> np.ndarray:
        arr = np.asarray(list(ids), dtype=np.int32)
        if arr.ndim != 1 or arr.shape[0] < 1:
            raise ValueError("ids must be a non-empty 1D array")
        if arr.shape[0] + 1 > self.max_seq_len:
            raise ValueError("sequence would exceed the context limit")
        return arr

    def _stack(self, captured: dict[int, np.ndarray]) -> np.ndarray:
        return np.stack([captured[b] for b in range(self.num_layers + 1)]).astype(np.float32)

    def step(self, ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        from experiments.qwen_forward import forward

        arr = self._check(ids)
        if self.jitted is not None:
            logits, boundaries = self.jitted(arr)
            return logits.astype(np.float32), boundaries.astype(np.float32)
        captured: dict[int, np.ndarray] = {}

        def tap(boundary: int, residual) -> None:
            captured[boundary] = np.asarray(residual)[-1]

        logits = np.asarray(forward(self.config, self.get, arr, tap=tap))
        return logits.astype(np.float32), self._stack(captured)

    def step_patched(
        self, ids: Sequence[int], boundary: int, position: int, vector: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """One step with a residual replaced. ``position`` is -1 (the generating position) or a
        sequence index for boundary 0 patches."""
        from experiments.qwen_forward import _as_f32, forward

        arr = self._check(ids)
        if boundary < 0 or boundary > self.num_layers:
            raise ValueError(f"boundary {boundary} out of range")
        vector = np.asarray(vector, dtype=np.float32)
        pos = arr.shape[0] - 1 if position == -1 else position
        if not 0 <= pos < arr.shape[0]:
            raise ValueError(f"patch position {position} out of range")
        captured: dict[int, np.ndarray] = {}

        def tap(b: int, residual) -> None:
            captured[b] = np.asarray(residual)[-1]

        if boundary == 0:
            state = np.array(_as_f32(self.get, "model.embed_tokens.weight")[arr])
            state[pos] = vector
            logits = np.asarray(forward(self.config, self.get, arr, start=1, state=state, tap=tap))
        else:

            def pulse(b: int, residual):
                if b == boundary:
                    residual = residual.at[pos].set(vector)
                return residual

            logits = np.asarray(forward(self.config, self.get, arr, pulse=pulse, tap=tap))
        return logits.astype(np.float32), self._stack(captured)


def build_adapter_factory(model: str, root, manifest):
    """Verified loader -> (factory, n_boundaries, hidden). The factory maps a capture job to a
    fresh QwenAdapter and runs the full-vocabulary parity check on the first job."""
    import functools

    from experiments import qwen_decide
    from experiments.qwen_reader import reader

    import jax

    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("one leased GPU device required")
    model_root = root / model
    qwen_decide.verify_model_root(model, model_root, manifest)
    weights = reader(model_root)
    get = functools.lru_cache(None)(weights)
    num_layers = weights.config["num_hidden_layers"]
    hidden = weights.config["hidden_size"]
    from experiments.qwen_jit import JittedForward, check_parity

    parity_done = {"done": False}
    jitted = JittedForward(weights.config, get)

    def factory(job: CaptureJob) -> QwenAdapter:
        adapter = QwenAdapter(weights.config, get, num_layers, jitted=jitted)
        if not parity_done["done"]:
            from experiments.qwen_forward import forward
            from experiments.qwen_reference import reference

            ids = np.asarray(job.prompt_ids, dtype=np.int32)
            with jax.default_matmul_precision("highest"):
                logits = np.asarray(forward(weights.config, get, ids))
                ref = np.asarray(reference(weights.config, get, ids))
            error = float(np.max(np.abs(logits - ref)))
            if error > qwen_decide.REF_MAX_ABS_TOL:
                raise ValueError(f"parity error {error} on the first capture")
            with jax.default_matmul_precision("highest"):
                check_parity(jitted, weights.config, get, ids, qwen_decide.REF_MAX_ABS_TOL)
            parity_done["done"] = True
            print(model, "capture parity", error, flush=True)
        return adapter

    return factory, num_layers + 1, hidden


def tokenize_jobs(rows: list[dict], model: str, encode, n_tokens: int, max_seq_len: int) -> list[CaptureJob]:
    """Capture jobs from anonymous prompt rows; the item id becomes the example id."""
    from experiments import qwen_decide

    jobs = []
    for row in rows:
        ids = tuple(encode(qwen_decide.format_prompt(model, row["prompt"])))
        if len(ids) + n_tokens >= max_seq_len:
            raise ValueError(f"prompt {row['item_id']} too long for {n_tokens} tokens")
        jobs.append(CaptureJob(example_id=row["item_id"], task_id="", prompt_ids=ids))
    return jobs


def main(argv=None) -> int:
    import argparse
    import json
    from pathlib import Path

    import jax

    from jepa_play.donor_capture import CaptureStore

    parser = argparse.ArgumentParser(description="Greedy residual capture on a real donor.")
    parser.add_argument("--model", required=True, choices=("Qwen3-4B-Instruct-2507", "Qwen3-8B"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--jobs", required=True, type=Path, help="jobs.json with item_id and prompt text")
    parser.add_argument("--output", required=True, type=Path, help="CaptureStore directory; an existing one is resumed")
    parser.add_argument("--n-tokens", type=int, default=32)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--max-bytes", type=int, default=512 * 1024 * 1024)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    from experiments import qwen_decide

    rows = json.loads(args.jobs.read_text())
    if args.limit is not None:
        rows = rows[: args.limit]
    if len({row["item_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate item_id in jobs.json")
    model_root = args.root / args.model
    tok = qwen_decide.load_tokenizer(model_root)
    vocab = tok.get_vocab()
    eos = vocab.get("<|im_end|>")
    if eos is None:
        raise ValueError("no <|im_end|> token in the tokenizer")

    tokenized = tokenize_jobs(
        rows, args.model, lambda text: qwen_decide.encode_text(tok, text), args.n_tokens, qwen_decide.MAX_SEQ_LEN
    )

    factory, n_boundaries, hidden = build_adapter_factory(args.model, args.root, args.manifest)
    per_example = args.n_tokens * n_boundaries * hidden * 2
    print(
        args.model, "capture:", len(tokenized), "examples,", n_boundaries, "boundaries,",
        f"{per_example / 1e6:.1f} MB/example", flush=True,
    )
    with jax.default_matmul_precision("highest"):
        store = CaptureStore(args.output)
        capture_resume(
            factory,
            tokenized,
            store,
            args.n_tokens,
            eos_id=eos,
            chunk_size=args.chunk,
            max_bytes=args.max_bytes,
            n_boundaries=n_boundaries,
            d=hidden,
        )
    print("captured", len(store.captured_ids()), "examples ->", args.output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
