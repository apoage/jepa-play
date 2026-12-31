"""Greedy donor capture: residual streams per layer per generated token, float16, chunked and resumable.

A donor adapter is anything with:

    step(ids)            -> (logits [vocab], residuals [n_layers+1, d])
    step_patched(ids, boundary, position, vector) -> (logits, residuals)

``step`` is one greedy-generation move on the growing sequence; ``residuals`` are the boundary
residuals of the state that produces the next token, boundary 0 being the input and boundary
``n_layers`` the last one. The Qwen adapter lives in ``experiments/qwen_capture.py``; the
synthetic donor provides one in ``jepa_play.synthetic_donor``.

Captures are written as one .npz per chunk plus a manifest, so a long run can stop and resume
without recomputing finished examples. Nothing here grades or labels; the caller owns task ids.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

MANIFEST_NAME = "manifest.json"
STORE_VERSION = 2  # 2: per-example lengths, arrays right-padded to the chunk maximum


class DonorAdapter(Protocol):
    """The minimal donor interface capture and interventions run against."""

    def step(self, ids: np.ndarray | list[int]) -> tuple[np.ndarray, np.ndarray]: ...

    def step_patched(
        self, ids: np.ndarray | list[int], boundary: int, position: int, vector: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class CaptureExample:
    """One greedy generation with its residual stream.

    ``residuals[n, l]`` is the residual at boundary ``l`` of the forward pass that emitted
    ``generated_ids[n]``, stored as float16.
    """

    example_id: str
    prompt_ids: tuple[int, ...]
    generated_ids: tuple[int, ...]
    residuals: np.ndarray  # [n_tokens, n_layers+1, d] float16


@dataclass(frozen=True)
class CaptureJob:
    example_id: str
    task_id: str
    prompt_ids: tuple[int, ...]


def estimate_bytes(n_examples: int, n_tokens: int, n_boundaries: int, d: int) -> int:
    """Storage size of ``n_examples`` captures at float16."""
    per_example = n_tokens * n_boundaries * d * 2
    return int(n_examples * per_example + n_examples * 4 * 2)


def greedy_capture(
    adapter: DonorAdapter,
    job: CaptureJob,
    n_tokens: int,
    *,
    eos_id: int | None = None,
) -> CaptureExample:
    """Run one prompt greedily for up to ``n_tokens`` tokens, keeping every boundary residual."""
    ids = list(job.prompt_ids)
    prompt_len = len(ids)
    generated: list[int] = []
    residuals: list[np.ndarray] = []
    for _ in range(n_tokens):
        logits, boundaries = adapter.step(ids)
        boundaries = np.asarray(boundaries, dtype=np.float32)
        if boundaries.ndim != 2 or boundaries.shape[0] < 1:
            raise ValueError(
                f"adapter residuals must be [n_boundaries, d], got {boundaries.shape}"
            )
        token = int(np.argmax(logits))
        generated.append(token)
        with np.errstate(over="ignore"):
            half = boundaries.astype(np.float16)
        if not np.isfinite(half).all():
            raise ValueError(f"residual of {job.example_id} is not finite in float16")
        residuals.append(half)
        ids.append(token)
        if eos_id is not None and token == eos_id:
            break
    return CaptureExample(
        example_id=job.example_id,
        prompt_ids=tuple(int(i) for i in job.prompt_ids),
        generated_ids=tuple(generated),
        residuals=np.stack(residuals) if residuals else np.zeros((0, 0, 0), np.float16),
    )


class CaptureStore:
    """A directory of chunk files plus a manifest. Appending is the only write."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / MANIFEST_NAME
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text())
        else:
            self.manifest = {"version": STORE_VERSION, "chunks": []}

    def _write_manifest(self) -> None:
        partial = self.manifest_path.with_name(MANIFEST_NAME + ".part")
        partial.write_text(json.dumps(self.manifest, indent=1) + "\n")
        os.replace(partial, self.manifest_path)

    def chunk_path(self, chunk_index: int) -> Path:
        return self.root / f"chunk-{chunk_index:04d}.npz"

    def write_chunk(
        self,
        chunk_index: int,
        examples: Sequence[CaptureExample],
        task_ids: Sequence[str] | None = None,
    ) -> None:
        """Write one chunk file and record it in the manifest. Refuses to overwrite.

        ``task_ids`` are local metadata aligned with ``examples``; they travel with the store but
        never reach the generation side.
        """
        path = self.chunk_path(chunk_index)
        # an unrecorded file is the leftover of a stopped run and may be replaced
        if any(chunk["chunk"] == chunk_index for chunk in self.manifest["chunks"]):
            raise FileExistsError(f"chunk {chunk_index} already exists at {path}")
        if not examples:
            raise ValueError("refusing to write an empty chunk")
        if task_ids is not None and len(task_ids) != len(examples):
            raise ValueError("task_ids must align with examples")
        prompt_lengths = np.array([len(e.prompt_ids) for e in examples], np.int32)
        n_tokens = np.array([len(e.generated_ids) for e in examples], np.int32)
        prompts = np.zeros((len(examples), int(prompt_lengths.max())), np.int32)
        generated = np.zeros((len(examples), int(n_tokens.max())), np.int32)
        residuals = np.zeros(generated.shape + examples[0].residuals.shape[1:], np.float16)
        for i, e in enumerate(examples):
            prompts[i, : prompt_lengths[i]] = e.prompt_ids
            generated[i, : n_tokens[i]] = e.generated_ids
            residuals[i, : n_tokens[i]] = e.residuals
        partial = path.with_name(path.name + ".part")
        with partial.open("wb") as stream:
            np.savez(
                stream,
                example_ids=np.array([e.example_id for e in examples]),
                task_ids=np.array(list(task_ids) if task_ids is not None else [""] * len(examples)),
                prompt_ids=prompts,
                prompt_lengths=prompt_lengths,
                generated_ids=generated,
                n_tokens=n_tokens,
                residuals=residuals,
            )
        os.replace(partial, path)
        self.manifest["chunks"].append(
            {
                "chunk": chunk_index,
                "n_examples": len(examples),
                "example_ids": [e.example_id for e in examples],
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        self._write_manifest()

    def captured_ids(self) -> set[str]:
        return {eid for chunk in self.manifest["chunks"] for eid in chunk["example_ids"]}

    def read_all(self) -> list[CaptureExample]:
        """Every captured example, in chunk order."""
        out: list[CaptureExample] = []
        for chunk in self.manifest["chunks"]:
            data = np.load(self.chunk_path(chunk["chunk"]), allow_pickle=False)
            prompts = data["prompt_ids"]
            generated = data["generated_ids"]
            residuals = data["residuals"]
            prompt_lengths = data["prompt_lengths"]
            n_tokens = data["n_tokens"]
            for i, eid in enumerate(data["example_ids"]):
                n = int(n_tokens[i])
                out.append(
                    CaptureExample(
                        example_id=str(eid),
                        prompt_ids=tuple(int(x) for x in prompts[i][: int(prompt_lengths[i])]),
                        generated_ids=tuple(int(x) for x in generated[i][:n]),
                        residuals=residuals[i][:n],
                    )
                )
        return out


def plan_chunks(jobs: Sequence[CaptureJob], budget_bytes: int, n_tokens: int, n_boundaries: int, d: int) -> int:
    """Largest number of examples per chunk whose captures fit in ``budget_bytes``."""
    per = estimate_bytes(1, n_tokens, n_boundaries, d)
    if per <= 0:
        raise ValueError("estimate must be positive")
    return max(1, budget_bytes // per)


def capture_chunk(
    adapter_factory,
    jobs: Sequence[CaptureJob],
    n_tokens: int,
    *,
    eos_id: int | None = None,
) -> list[CaptureExample]:
    """Capture a run of jobs with one adapter per job, built by ``adapter_factory(job)``."""
    return [greedy_capture(adapter_factory(job), job, n_tokens, eos_id=eos_id) for job in jobs]


def capture_resume(
    adapter_factory,
    jobs: Sequence[CaptureJob],
    store: CaptureStore,
    n_tokens: int,
    *,
    eos_id: int | None = None,
    chunk_size: int = 8,
    max_bytes: int | None = None,
    n_boundaries: int | None = None,
    d: int | None = None,
    task_ids: dict[str, str] | None = None,
) -> list[CaptureExample]:
    """Capture only the jobs the store is missing, appending one chunk per run.

    With ``max_bytes`` the chunk size is also capped by the per-example estimate, so a larger
    donor or longer generation cannot silently blow the budget. ``task_ids`` maps example ids to
    local task labels that are stored alongside the captures.
    """
    done = store.captured_ids()
    missing = [job for job in jobs if job.example_id not in done]
    if max_bytes is not None and missing:
        if n_boundaries is None or d is None:
            raise ValueError("max_bytes needs n_boundaries and d")
        limit = plan_chunks(missing, max_bytes, n_tokens, n_boundaries, d)
        chunk_size = min(chunk_size, limit)
    out: list[CaptureExample] = []
    for start in range(0, len(missing), chunk_size):
        batch = missing[start : start + chunk_size]
        chunk_index = len(store.manifest["chunks"])
        examples = capture_chunk(adapter_factory, batch, n_tokens, eos_id=eos_id)
        labels = None if task_ids is None else [task_ids[job.example_id] for job in batch]
        store.write_chunk(chunk_index, examples, task_ids=labels)
        out.extend(examples)
    return out
