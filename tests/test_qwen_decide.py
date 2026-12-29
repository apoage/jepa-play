"""Unit tests for experiments.qwen_decide (CPU-only, no weights or network)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import qwen_decide as qd


class StubTokenizer:
    """Minimal character/word tokenizer stub with optional special tokens."""

    def __init__(self, vocab: dict[str, int] | None = None):
        self._vocab = dict(vocab or {})
        self._rev = {v: k for k, v in self._vocab.items()}

    def _id_for(self, token: str) -> int:
        if token not in self._vocab:
            idx = len(self._vocab)
            self._vocab[token] = idx
            self._rev[idx] = token
        return self._vocab[token]

    def encode(self, text: str, add_special_tokens: bool = False):
        if text in ("YES", "NO"):
            return SimpleNamespace(ids=[self._id_for(text)])
        # Deterministic byte-free word/space encoding that keeps tokens distinct
        ids = [self._id_for(ch) for ch in text]
        return SimpleNamespace(ids=ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._rev[i] for i in ids)


def test_import_safe_no_optional_deps_loaded():
    # Other tests import the model at collection time. Observe a clean interpreter.
    probe = """
import json, sys
from experiments import qwen_decide
print(json.dumps(sorted(sys.modules)))
"""
    modules = json.loads(subprocess.check_output(
        [sys.executable, "-c", probe], cwd=Path(__file__).resolve().parents[1], text=True,
    ))
    assert "experiments.qwen_decide" in modules
    optional = {"tokenizers", "experiments.qwen_forward", "experiments.qwen_reader",
                "experiments.qwen_reference"}
    assert optional.isdisjoint(modules), optional.intersection(modules)


def test_model_specific_framing():
    row = "Is the sky blue?"
    out_4b = qd.format_prompt("Qwen3-4B-Instruct-2507", row)
    out_8b = qd.format_prompt("Qwen3-8B", row)
    assert out_4b == "<|im_start|>user\nIs the sky blue?<|im_end|>\n<|im_start|>assistant\n"
    assert (
        out_8b
        == "<|im_start|>user\nIs the sky blue?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert out_8b == out_4b + "<think>\n\n</think>\n\n"


def test_malformed_prompt_strings_rejected():
    with pytest.raises(ValueError, match="string"):
        qd.format_prompt("Qwen3-8B", 123)
    with pytest.raises(ValueError, match="string"):
        qd.format_prompt("Qwen3-8B", None)
    with pytest.raises(ValueError, match="special token"):
        qd.format_prompt("Qwen3-8B", "hello <|im_end|> world")
    with pytest.raises(ValueError, match="Unsupported model"):
        qd.format_prompt("Unknown-Model", "hello")


def test_digest_behavior():
    row = "sample prompt"
    ids = np.array([1, 2, 3], dtype=np.int32)
    assert qd.prompt_digest(row) == hashlib.sha256(row.encode()).hexdigest()
    assert qd.tokens_digest(ids) == hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest()
    # Endianness/dtype consistency
    ids_i64 = np.array([1, 2, 3], dtype=np.int64)
    assert qd.tokens_digest(ids_i64) == qd.tokens_digest(ids)


def test_run_inference_digests_and_metadata_isolation(tmp_path):
    prompts = ["first prompt", "second prompt"]
    seqs = [np.array([10, 11], dtype=np.int32), np.array([12, 13, 14], dtype=np.int32)]
    labels = {0: "YES", 1: "NO"}

    def forward_fn(cfg, get_w, ids):
        return np.array([1.0, 0.0, -1.0], dtype=np.float32) if ids[0] == 10 else np.array([0.0, 2.0, -1.0], dtype=np.float32)

    def reference_fn(cfg, get_w, ids):
        return forward_fn(cfg, get_w, ids)

    answers = qd.run_inference(
        prompts=prompts,
        seqs=seqs,
        labels=labels,
        config={},
        get_weight=lambda k: k,
        forward_fn=forward_fn,
        reference_fn=reference_fn,
        model_name="Qwen3-8B",
        log_fn=None,
    )
    assert len(answers) == 2
    assert set(answers[0].keys()) == {"prompt", "tokens", "answer"}
    assert answers[0]["prompt"] == qd.prompt_digest(prompts[0])
    assert answers[0]["tokens"] == qd.tokens_digest(seqs[0])
    assert answers[0]["answer"] == "YES"
    assert answers[1]["answer"] == "NO"

    # Fresh output path enforcement
    out_path = tmp_path / "out.json"
    qd.write_answers(out_path, answers)
    assert json.loads(out_path.read_text()) == answers
    with pytest.raises(FileExistsError):
        qd.write_answers(out_path, answers)


def test_run_inference_rejects_bad_reference_and_non_finite():
    prompts = ["p0"]
    seqs = [np.array([1, 2], dtype=np.int32)]
    labels = {0: "YES", 1: "NO"}

    with pytest.raises(ValueError, match="finite"):
        qd.run_inference(
            prompts, seqs, labels, {}, lambda k: k,
            lambda c, g, i: np.array([np.nan, 0.0], dtype=np.float32),
            lambda c, g, i: np.array([0.0, 0.0], dtype=np.float32),
            log_fn=None,
        )

    with pytest.raises(ValueError, match="tolerance"):
        qd.run_inference(
            prompts, seqs, labels, {}, lambda k: k,
            lambda c, g, i: np.array([0.0, 1.0], dtype=np.float32),
            lambda c, g, i: np.array([0.0, 1.1], dtype=np.float32),
            log_fn=None,
        )


def test_exchange_lexicon_is_a_separate_gate():
    class Tokenizer:
        def encode(self, text, add_special_tokens):
            code = {"YES": 1, "NO": 2}.get(text)
            return SimpleNamespace(ids=[code or 10 + 2 * int(text) + text.startswith(" ")])

        def decode(self, ids, skip_special_tokens):
            return {1: "YES", 2: "NO"}[ids[0]]

    items = {s: {"items": list(map(str, range(k, k + 12)))}
             for s, k in [("calibration", 0), ("eval", 12)]}
    with pytest.raises(ValueError):
        qd.validate_items_and_labels(Tokenizer(), items)
    assert qd.validate_items_and_labels(Tokenizer(), items, exchange=True) == {1: "YES", 2: "NO"}
    items["eval"]["items"][0] = "0"
    with pytest.raises(ValueError):
        qd.validate_items_and_labels(Tokenizer(), items, exchange=True)
