"""Private offline single-token next-answer screen. Receives no grading data."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

ALLOWED_MODELS = ("Qwen3-4B-Instruct-2507", "Qwen3-8B")
TOKENIZER_CONFIG_SHA256 = {
    "Qwen3-8B": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "Qwen3-4B-Instruct-2507": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",
}
VOCAB_LIMIT = 151936
EXPECTED_GROUP_SIZES = [80, 82]
EXPECTED_PROMPT_COUNT = 128
MAX_SEQ_LEN = 512
REF_MAX_ABS_TOL = 1e-5
LABELS = ("YES", "NO")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prompt_digest(row: str) -> str:
    return sha256_bytes(row.encode())


def tokens_digest(ids: np.ndarray) -> str:
    return sha256_bytes(np.asarray(ids, dtype="<i4").tobytes())


def assistant_suffix(model_name: str) -> str:
    require(model_name in ALLOWED_MODELS, f"Unsupported model: {model_name}")
    return "<think>\n\n</think>\n\n" if model_name == "Qwen3-8B" else ""


def format_prompt(model_name: str, row: Any) -> str:
    require(isinstance(row, str), "Prompt row must be a string")
    require("<|" not in row, "Prompt row must not contain special token delimiter '<|'")
    suffix = assistant_suffix(model_name)
    return f"<|im_start|>user\n{row}<|im_end|>\n<|im_start|>assistant\n{suffix}"


def verify_model_root(model_name: str, model_root: Path, manifest_path: Path) -> None:
    require(model_name in ALLOWED_MODELS, f"Unsupported model: {model_name}")
    spec = manifest_path.read_text().splitlines()
    parsed: list[tuple[str, str]] = []
    for line in spec:
        parts = line.split()
        require(len(parts) == 2, f"Malformed manifest line: {line!r}")
        parsed.append((parts[0], parts[1]))

    actual_safetensors = {p.name for p in model_root.glob("*.safetensors")}
    expected_safetensors = {key for _, key in parsed if key.endswith(".safetensors")}
    require(
        actual_safetensors == expected_safetensors,
        "Safetensors files in model root do not match manifest",
    )

    resolved_root = model_root.resolve()
    for sha, key in parsed:
        f = model_root / key
        require(
            f.resolve().is_relative_to(resolved_root),
            f"Manifest path escapes model root: {key!r}",
        )
        with f.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        require(digest == sha, f"SHA-256 mismatch for {key!r}")

    require(
        "Apache License" in (model_root / "LICENSE").read_text()[:250],
        "Missing Apache License header in LICENSE",
    )
    require(
        "license: apache-2.0" in (model_root / "README.md").read_text()[:1024],
        "Missing apache-2.0 license metadata in README.md",
    )
    tok_cfg_sha = sha256_bytes((model_root / "tokenizer_config.json").read_bytes())
    require(
        tok_cfg_sha == TOKENIZER_CONFIG_SHA256[model_name],
        f"tokenizer_config.json SHA-256 mismatch for {model_name}",
    )


def encode_text(tok: Any, text: str) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False).ids
    require(
        bool(ids) and all(0 <= i < VOCAB_LIMIT for i in ids),
        "Encoded token IDs must be non-empty and within vocab bounds",
    )
    return list(ids)


def validate_items_and_labels(tok: Any, items_data: dict[str, Any], *, exchange=False) -> dict[int, str]:
    require(isinstance(items_data, dict), "Items data must be a JSON object")
    groups = [
        {i for word in group["items"] for pre in ("", " ") for i in encode_text(tok, pre + word)}
        for group in items_data.values()
    ]
    expected = [24, 24] if exchange else EXPECTED_GROUP_SIZES
    require([len(g) for g in groups] == expected and groups[0].isdisjoint(groups[1]),
            f"Item token groups must have sizes {expected} and be disjoint")

    labels: dict[int, str] = {}
    for word in LABELS:
        ids = encode_text(tok, word)
        require(
            len(ids) == 1 and tok.decode(ids, skip_special_tokens=False) == word,
            f"Label {word!r} must map to a single round-tripping token",
        )
        labels[ids[0]] = word
    require(len(labels) == 2, "Expected exactly two distinct label tokens")
    return labels


def render_prompts(tok: Any, model_name: str, prompts: Any) -> list[np.ndarray]:
    require(
        isinstance(prompts, list) and len(prompts) == EXPECTED_PROMPT_COUNT,
        f"Expected exactly {EXPECTED_PROMPT_COUNT} prompts",
    )
    seqs = [np.array(encode_text(tok, format_prompt(model_name, row)), np.int32) for row in prompts]
    require(max(map(len, seqs)) < MAX_SEQ_LEN, f"Sequence length must be < {MAX_SEQ_LEN}")
    return seqs


def run_inference(
    prompts: Sequence[str],
    seqs: Sequence[np.ndarray],
    labels: dict[int, str],
    config: Any,
    get_weight: Callable[[Any], Any],
    forward_fn: Callable[[Any, Callable[[Any], Any], np.ndarray], Any],
    reference_fn: Callable[[Any, Callable[[Any], Any], np.ndarray], Any],
    model_name: str | None = None,
    log_fn: Callable[..., Any] | None = print,
) -> list[dict[str, str | None]]:
    answers: list[dict[str, str | None]] = []
    for i, (row, ids) in enumerate(zip(prompts, seqs, strict=True)):
        a = np.asarray(forward_fn(config, get_weight, ids))
        require(np.isfinite(a).all() and a.ndim == 1, "Forward output must be finite 1-D array")
        if i == 0:
            b = np.asarray(reference_fn(config, get_weight, ids))
            require(
                np.max(np.abs(a - b)) <= REF_MAX_ABS_TOL,
                "Forward output exceeds tolerance against reference",
            )
            require(
                np.array_equal(a, np.asarray(forward_fn(config, get_weight, ids))),
                "Forward output is not deterministic",
            )
        answer = labels.get(int(a.argmax()))
        answers.append(
            {
                "prompt": prompt_digest(row),
                "tokens": tokens_digest(ids),
                "answer": answer,
            }
        )
        if log_fn is not None and (i + 1) % 16 == 0:
            log_fn(model_name, i + 1, flush=True)
    return answers


def write_answers(output_path: Path, answers: list[dict[str, str | None]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as out:
        json.dump(answers, out)


def load_tokenizer(model_root: Path) -> Any:
    import tokenizers

    tok = tokenizers.Tokenizer.from_file(str(model_root / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    return tok


def load_runtime() -> tuple[Any, Any, Any, Any]:
    import jax
    from experiments.qwen_forward import forward
    from experiments.qwen_reader import reader
    from experiments.qwen_reference import reference

    return jax, forward, reader, reference


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline single-token next-answer screen.")
    parser.add_argument("--model", required=True, choices=ALLOWED_MODELS)
    parser.add_argument("--root", required=True, type=Path, help="Parent directory containing model dir.")
    parser.add_argument("--manifest", required=True, type=Path, help="Path to <model>.sha256 manifest.")
    parser.add_argument("--items", required=True, type=Path, help="Path to items JSON file.")
    parser.add_argument("--prompts", required=True, type=Path, help="Path to prompts JSON file.")
    parser.add_argument("--exchange", action="store_true", help="Use the round 168 lexical gate.")
    parser.add_argument("--output", required=True, type=Path, help="Fresh output JSON file path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import tokenizers

    jax, forward, reader, reference = load_runtime()
    require(
        jax.default_backend() == "gpu" and len(jax.devices()) == 1,
        "Expected a single GPU JAX backend",
    )

    model_root = args.root / args.model
    verify_model_root(args.model, model_root, args.manifest)

    tok = load_tokenizer(model_root)
    items_data = json.loads(args.items.read_text())
    labels = validate_items_and_labels(tok, items_data, exchange=args.exchange)

    prompts = json.loads(args.prompts.read_text())
    seqs = render_prompts(tok, args.model, prompts)
    print(
        args.model,
        args.prompts.stem,
        tokenizers.__version__,
        len(set(map(len, seqs))),
        min(map(len, seqs)),
        max(map(len, seqs)),
        flush=True,
    )

    r = reader(model_root)
    get = functools.lru_cache(None)(r)
    print(jax.__version__, jax.devices()[0].device_kind, labels, flush=True)

    with jax.default_matmul_precision("highest"):
        answers = run_inference(
            prompts=prompts,
            seqs=seqs,
            labels=labels,
            config=r.config,
            get_weight=get,
            forward_fn=forward,
            reference_fn=reference,
            model_name=args.model,
        )

    write_answers(args.output, answers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
