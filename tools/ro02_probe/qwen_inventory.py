#!/usr/bin/env python3
"""Read-only, stdlib-only metadata preflight for local Qwen3 model directories.

Does NOT load weights, follow symlinks outside the given root, fetch anything,
dump tensor lists, or emit private filesystem paths or raw README text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any

DEFAULT_MAX_HEADER_BYTES = 16 * 1024 * 1024  # 16 MiB
DEFAULT_MAX_METADATA_FILE_BYTES = 64 * 1024 * 1024  # 64 MiB

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
)
GENERATION_FILE = "generation_config.json"

CONFIG_SCALAR_FIELDS = (
    "model_type",
    "num_hidden_layers",
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "max_position_embeddings",
    "tie_word_embeddings",
    "torch_dtype",
    "dtype",
    "rms_norm_eps",
    "rope_theta",
)

QUANT_SUMMARY_FIELDS = (
    "quant_method",
    "activation_scheme",
    "fmt",
    "weight_block_size",
    "bits",
    "group_size",
)

_SAFE_TOKEN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._+ -]*")
_QWEN_ID = re.compile(r"Qwen/Qwen[A-Za-z0-9._-]+")


def _sanitize_short_token(value: Any, max_len: int = 80) -> str | None:
    if value is None:
        return None
    text = str(value).strip().strip("'\"")
    if not text:
        return None
    return text if len(text) <= max_len and _SAFE_TOKEN_RE.fullmatch(text) else None


def _safe_resolve_under(root_resolved: Path, candidate: Path) -> Path | None:
    """Resolve candidate and ensure it remains strictly inside root_resolved."""
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    try:
        resolved.relative_to(root_resolved)
    except ValueError:
        return None
    return resolved


def _sha256_file(path: Path, max_bytes: int = DEFAULT_MAX_METADATA_FILE_BYTES) -> str | None:
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size > max_bytes:
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_json_file(path: Path, max_bytes: int = 8 * 1024 * 1024) -> tuple[dict[str, Any] | None, str | None]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        return None, f"stat_error:{type(exc).__name__}"
    if size > max_bytes:
        return None, "file_too_large"
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"json_error:{type(exc).__name__}"
    if not isinstance(data, dict):
        return None, "json_not_object"
    return data, None


def _inspect_config(root_resolved: Path) -> dict[str, Any]:
    candidate = root_resolved / "config.json"
    resolved = _safe_resolve_under(root_resolved, candidate)
    if resolved is None:
        return {"present": False, "error": "missing_or_outside_root"}
    data, err = _read_json_file(resolved)
    if err is not None or data is None:
        return {"present": True, "error": err}

    fields: dict[str, Any] = {}
    for key in CONFIG_SCALAR_FIELDS:
        if key in data:
            val = data[key]
            if isinstance(val, (bool, int, float)) or val is None:
                fields[key] = val
            else:
                fields[key] = _sanitize_short_token(val)

    archs = data.get("architectures")
    if isinstance(archs, list):
        fields["architectures"] = [
            s for s in (_sanitize_short_token(a) for a in archs[:8]) if s is not None
        ]

    quant = data.get("quantization_config")
    quant_summary: dict[str, Any] | None = None
    if isinstance(quant, dict):
        quant_summary = {}
        for key in QUANT_SUMMARY_FIELDS:
            if key in quant:
                val = quant[key]
                if isinstance(val, (bool, int, float)) or val is None:
                    quant_summary[key] = val
                elif isinstance(val, list) and all(isinstance(x, (int, float)) for x in val[:4]):
                    quant_summary[key] = list(val[:4])
                else:
                    quant_summary[key] = _sanitize_short_token(val)

    return {
        "present": True,
        "fields": fields,
        "quantization_config": quant_summary,
    }


def _inspect_tokenizer(root_resolved: Path) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for name in (*TOKENIZER_FILES, GENERATION_FILE):
        candidate = root_resolved / name
        if not candidate.exists() and not candidate.is_symlink():
            files[name] = {"present": False}
            continue
        resolved = _safe_resolve_under(root_resolved, candidate)
        if resolved is None:
            files[name] = {"present": False, "rejected": "symlink_outside_root_or_broken"}
            continue
        if not resolved.is_file():
            files[name] = {"present": False, "rejected": "not_regular_file"}
            continue
        try:
            digest = _sha256_file(resolved)
            size = resolved.stat().st_size
        except OSError:
            files[name] = {"present": True, "error": "read_error"}
            continue
        files[name] = {
            "present": True,
            "size_bytes": size,
            "sha256": digest,
        }
    return files


def _inspect_readme(root_resolved: Path) -> dict[str, Any]:
    candidate = root_resolved / "README.md"
    if not candidate.exists() and not candidate.is_symlink():
        return {"present": False}
    resolved = _safe_resolve_under(root_resolved, candidate)
    if resolved is None:
        return {"present": False, "rejected": "symlink_outside_root_or_broken"}
    try:
        with resolved.open("r", encoding="utf-8", errors="replace") as f:
            head = f.read(32768)
    except OSError:
        return {"present": True, "error": "read_error"}

    declarations: dict[str, Any] = {
        "license": None,
        "license_name": None,
        "base_model": None,
        "base_model_relation": None,
    }
    lines = head.splitlines()
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            stripped = line.strip()
            if stripped == "---":
                break
            if ":" not in stripped or stripped.startswith("#"):
                continue
            key, raw_val = stripped.split(":", 1)
            key = key.strip().lower()
            if key in declarations:
                value = raw_val.strip().strip("'\"")
                if key == "base_model" and len(value) <= 80 and _QWEN_ID.fullmatch(value):
                    declarations[key] = value
                else:
                    declarations[key] = _sanitize_short_token(value)

    return {
        "present": True,
        "declarations": declarations,
        "has_frontmatter": bool(lines and lines[0].strip() == "---"),
    }


def _read_safetensors_header(
    path: Path, max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        return None, f"stat_error:{type(exc).__name__}"
    if file_size < 8:
        return None, "file_too_small"
    try:
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                return None, "short_length_prefix"
            (header_len,) = struct.unpack("<Q", raw_len)
            if header_len == 0 or header_len > max_header_bytes:
                return None, f"header_length_out_of_bounds:{header_len}"
            if 8 + header_len > file_size:
                return None, "header_exceeds_file_size"
            raw_header = f.read(header_len)
            if len(raw_header) != header_len:
                return None, "short_header_read"
    except OSError as exc:
        return None, f"read_error:{type(exc).__name__}"

    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"header_json_error:{type(exc).__name__}"
    if not isinstance(header, dict):
        return None, "header_not_object"
    return header, None


def _inspect_safetensors(
    root_resolved: Path, max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES
) -> dict[str, Any]:
    index_candidate = root_resolved / "model.safetensors.index.json"
    expected_shards: list[str] = []
    missing_shards: list[str] = []
    index_present = False
    index_error: str | None = None

    if index_candidate.exists() or index_candidate.is_symlink():
        index_resolved = _safe_resolve_under(root_resolved, index_candidate)
        if index_resolved is None:
            index_error = "index_outside_root_or_broken"
        else:
            index_present = True
            idx_data, err = _read_json_file(index_resolved)
            if err is not None or idx_data is None:
                index_error = err or "index_invalid"
            else:
                weight_map = idx_data.get("weight_map")
                if (isinstance(weight_map, dict) and weight_map
                        and all(isinstance(v, str) and v for v in weight_map.values())):
                    expected_shards = sorted(set(weight_map.values()))
                else:
                    index_error = "invalid_weight_map"

    # Discover top-level .safetensors files without following symlinks outside root
    present_shards: list[str] = []
    rejected_symlinks: list[str] = []
    try:
        entries = sorted(root_resolved.iterdir(), key=lambda p: p.name)
    except OSError:
        entries = []
    for entry in entries:
        if not entry.name.endswith(".safetensors"):
            continue
        resolved = _safe_resolve_under(root_resolved, entry)
        if resolved is None or not resolved.is_file():
            rejected_symlinks.append(entry.name)
            continue
        present_shards.append(entry.name)

    if expected_shards:
        present_set = set(present_shards)
        missing_shards = sorted(s for s in expected_shards if s not in present_set)

    dtype_counts: dict[str, int] = {}
    tensor_count = 0
    header_errors: dict[str, str] = {}
    shape_entries: list[str] = []
    metadata_keys: set[str] = set()

    for i, shard_name in enumerate(present_shards):
        diagnostic = _sanitize_short_token(shard_name) or f"<shard_{i}>"
        shard_resolved = _safe_resolve_under(root_resolved, root_resolved / shard_name)
        if shard_resolved is None:
            header_errors[diagnostic] = "outside_root"
            continue
        header, err = _read_safetensors_header(shard_resolved, max_header_bytes=max_header_bytes)
        if err is not None or header is None:
            header_errors[diagnostic] = err or "unknown_error"
            continue
        if not header.keys() - {"__metadata__"}:
            header_errors[diagnostic] = "no_tensor_entries"
        for key, info in header.items():
            if key == "__metadata__":
                if isinstance(info, dict):
                    metadata_keys.update(s for k in info if (s := _sanitize_short_token(k)))
                continue
            dtype = _sanitize_short_token(info.get("dtype")) if isinstance(info, dict) else None
            shape = info.get("shape") if isinstance(info, dict) else None
            if (not dtype or not isinstance(shape, list)
                    or not all(type(d) is int and d >= 0 for d in shape)):
                header_errors[diagnostic] = "invalid_tensor_entry"
                continue
            dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
            tensor_count += 1
            shape_entries.append(f"{key}:{shape}")

    shape_entries.sort()
    shape_signature = hashlib.sha256("\n".join(shape_entries).encode("utf-8")).hexdigest() if shape_entries else None

    return {
        "index_present": index_present,
        "index_error": index_error,
        "expected_shard_count": len(expected_shards) if expected_shards else None,
        "present_shard_count": len(present_shards),
        "missing_shards": [_sanitize_short_token(s) or "<redacted>" for s in missing_shards],
        "rejected_symlink_count": len(rejected_symlinks),
        "header_errors": header_errors,
        "tensor_count": tensor_count,
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "shape_signature_sha256": shape_signature,
        "metadata_key_names": sorted(metadata_keys),
    }


def inspect_directory(
    root: Path,
    label: str,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
) -> dict[str, Any]:
    label = _sanitize_short_token(label) or "<redacted>"
    if not root.exists() or not root.is_dir():
        return {
            "label": label,
            "accessible": False,
            "error": "directory_missing_or_not_dir",
        }
    root_resolved = root.resolve(strict=True)
    return {
        "label": label,
        "accessible": True,
        "config": _inspect_config(root_resolved),
        "tokenizer": _inspect_tokenizer(root_resolved),
        "readme": _inspect_readme(root_resolved),
        "safetensors": _inspect_safetensors(root_resolved, max_header_bytes=max_header_bytes),
    }


def _compare_pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    if not a.get("accessible") or not b.get("accessible"):
        return {
            "pair": [a["label"], b["label"]],
            "comparable": False,
            "same_checkpoint_evidence": "no",
            "reason": "inaccessible_directory",
        }

    configs = [entry["config"].get("fields", {}) for entry in (a, b)]
    dimensions = ("num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size")
    arch_match = None
    if all(isinstance(cfg.get("model_type"), str)
           and all(type(cfg.get(k)) is int and cfg[k] > 0 for k in dimensions)
           for cfg in configs):
        arch_match = all(configs[0][k] == configs[1][k] for k in ("model_type", *dimensions))

    st_a, st_b = a["safetensors"], b["safetensors"]
    headers_ok = all(
        st["tensor_count"] > 0 and st["shape_signature_sha256"] and st["dtype_counts"]
        and not st["index_error"] and not st["missing_shards"]
        and not st["rejected_symlink_count"] and not st["header_errors"]
        and (not st["index_present"] or st["expected_shard_count"] == st["present_shard_count"])
        for st in (st_a, st_b)
    )

    def digest_match(name: str) -> bool | None:
        files = [entry["tokenizer"].get(name, {}) for entry in (a, b)]
        if not all(f.get("present") and f.get("sha256") for f in files):
            return None
        return files[0]["sha256"] == files[1]["sha256"]

    # Optional files can be absent on both sides. A one-sided file or
    # rejected symlink prevents a claim of equivalent tokenizer assets.
    matches = [
        digest_match(name) for name in TOKENIZER_FILES
        if name == "tokenizer.json" or any(
            entry["tokenizer"].get(name, {}).get("present")
            or entry["tokenizer"].get(name, {}).get("rejected") for entry in (a, b)
        )
    ]
    tokenizer_match = None if None in matches else all(matches)
    comparable = headers_ok and arch_match is not None and tokenizer_match is not None
    return {
        "pair": [a["label"], b["label"]],
        "comparable": comparable,
        "arch_match": arch_match,
        "tensor_count_match": st_a["tensor_count"] == st_b["tensor_count"] if headers_ok else None,
        "shape_signature_match": (
            st_a["shape_signature_sha256"] == st_b["shape_signature_sha256"] if headers_ok else None
        ),
        "dtype_match": st_a["dtype_counts"] == st_b["dtype_counts"] if headers_ok else None,
        "tokenizer_digests_match": tokenizer_match,
        "generation_config_match": digest_match(GENERATION_FILE),
        "same_checkpoint_evidence": "no",
        "reason": "metadata_and_headers_only_no_weight_hashes" if comparable else "incomplete_evidence",
    }


def build_inventory(
    targets: list[tuple[str, Path]],
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
) -> dict[str, Any]:
    entries = [inspect_directory(path, label, max_header_bytes=max_header_bytes) for label, path in targets]
    comparisons: list[dict[str, Any]] = []
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            comparisons.append(_compare_pair(entries[i], entries[j]))
    return {
        "schema_version": 2,
        "same_checkpoint_default": "no",
        "directories": entries,
        "comparisons": comparisons,
    }


def _parse_target(raw: str, idx: int) -> tuple[str, Path]:
    if "=" in raw:
        label, path_str = raw.split("=", 1)
        clean_label = _sanitize_short_token(label) or f"dir_{idx}"
        return clean_label, Path(path_str)
    return f"dir_{idx}", Path(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only metadata preflight for local Qwen3 directories."
    )
    parser.add_argument(
        "targets",
        nargs="+",
        help="Directories to inspect, as PATH or LABEL=PATH.",
    )
    parser.add_argument(
        "--max-header-bytes",
        type=int,
        default=DEFAULT_MAX_HEADER_BYTES,
        help="Maximum safetensors JSON header length in bytes.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for JSON report.",
    )
    args = parser.parse_args(argv)

    targets = [_parse_target(raw, i) for i, raw in enumerate(args.targets)]
    report = build_inventory(targets, max_header_bytes=args.max_header_bytes)
    rendered = json.dumps(report, indent=2, sort_keys=True)

    if args.out is not None:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    return 0 if all(d.get("accessible") for d in report["directories"]) else 1


if __name__ == "__main__":
    sys.exit(main())
