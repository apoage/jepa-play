"""Synthetic-fixture tests for tools/ro02_probe/qwen_inventory.py."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools" / "ro02_probe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "ro02_probe"))

import qwen_inventory  # noqa: E402


def _write_safetensors(path: Path, header: dict, payload_size: int = 16) -> None:
    raw_header = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)
        f.write(b"\x00" * payload_size)


def _make_synthetic_model(
    model_dir: Path,
    *,
    hidden_size: int = 1024,
    dtype: str = "BF16",
    quant_config: dict | None = None,
    with_index: bool = False,
    missing_shard: bool = False,
    license_val: str = "apache-2.0",
    base_model: str | None = None,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    config: dict = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 2,
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size * 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16" if dtype == "BF16" else "float8_e4m3fn",
    }
    if quant_config is not None:
        config["quantization_config"] = quant_config
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    (model_dir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text('{"model_max_length":32768}', encoding="utf-8")

    fm_lines = ["---", f"license: {license_val}"]
    if base_model is not None:
        fm_lines.append(f"base_model: {base_model}")
    fm_lines.append("---")
    fm_lines.append("SECRET RAW PROSE THAT MUST NEVER APPEAR IN OUTPUT.")
    (model_dir / "README.md").write_text("\n".join(fm_lines) + "\n", encoding="utf-8")

    header_1 = {
        "__metadata__": {"format": "pt"},
        "model.embed_tokens.weight": {"dtype": dtype, "shape": [151936, hidden_size], "data_offsets": [0, 8]},
    }
    header_2 = {
        "model.layers.0.mlp.weight": {"dtype": dtype, "shape": [hidden_size, hidden_size], "data_offsets": [0, 8]},
    }

    if with_index:
        index = {
            "metadata": {"total_size": 16},
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.mlp.weight": "model-00002-of-00002.safetensors",
            },
        }
        (model_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
        _write_safetensors(model_dir / "model-00001-of-00002.safetensors", header_1)
        if not missing_shard:
            _write_safetensors(model_dir / "model-00002-of-00002.safetensors", header_2)
    else:
        merged = dict(header_1)
        merged.update(header_2)
        _write_safetensors(model_dir / "model.safetensors", merged)


def test_inventory_bf16_and_fp8_comparison(tmp_path: Path) -> None:
    bf16_dir = tmp_path / "private_secret_dir_bf16"
    fp8_dir = tmp_path / "private_secret_dir_fp8"
    _make_synthetic_model(bf16_dir, hidden_size=4096, dtype="BF16", with_index=True)
    _make_synthetic_model(
        fp8_dir,
        hidden_size=4096,
        dtype="F8_E4M3",
        with_index=True,
        quant_config={"quant_method": "fp8", "activation_scheme": "dynamic"},
        base_model="Qwen/Qwen3-8B",
    )

    report = qwen_inventory.build_inventory([("8b_bf16", bf16_dir), ("8b_fp8", fp8_dir)])
    rendered = json.dumps(report)

    assert "private_secret_dir" not in rendered
    assert "SECRET RAW PROSE" not in rendered
    assert report["same_checkpoint_default"] == "no"

    comp = report["comparisons"][0]
    assert comp["arch_match"] is True
    assert comp["tensor_count_match"] is True
    assert comp["shape_signature_match"] is True
    assert comp["dtype_match"] is False
    assert comp["tokenizer_digests_match"] is True
    assert comp["same_checkpoint_evidence"] == "no"


def test_missing_shard_detection(tmp_path: Path) -> None:
    model_dir = tmp_path / "m_missing"
    _make_synthetic_model(model_dir, with_index=True, missing_shard=True)

    info = qwen_inventory.inspect_directory(model_dir, "missing_test")
    st = info["safetensors"]
    assert st["expected_shard_count"] == 2
    assert st["present_shard_count"] == 1
    assert st["missing_shards"] == ["model-00002-of-00002.safetensors"]


def test_symlink_outside_root_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside.safetensors"
    _write_safetensors(outside, {"x": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}})

    model_dir = tmp_path / "m_symlink"
    _make_synthetic_model(model_dir)
    (model_dir / "escape.safetensors").symlink_to(outside)

    info = qwen_inventory.inspect_directory(model_dir, "sym_test")
    assert info["safetensors"]["rejected_symlink_count"] == 1
    assert info["safetensors"]["tensor_count"] == 2


def test_oversized_safetensors_header_rejected(tmp_path: Path) -> None:
    model_dir = tmp_path / "m_big_hdr"
    _make_synthetic_model(model_dir)
    bad_shard = model_dir / "bad.safetensors"
    with bad_shard.open("wb") as f:
        f.write(struct.pack("<Q", 1024))
        f.write(b"{}" + b" " * 1022)

    info = qwen_inventory.inspect_directory(model_dir, "hdr_test", max_header_bytes=128)
    assert "bad.safetensors" in info["safetensors"]["header_errors"]
    assert "header_length_out_of_bounds" in info["safetensors"]["header_errors"]["bad.safetensors"]


def test_cli_writes_json_report(tmp_path: Path) -> None:
    m0 = tmp_path / "q06"
    _make_synthetic_model(m0, hidden_size=1024, dtype="BF16")
    out_file = tmp_path / "report.json"

    rc = qwen_inventory.main([f"0.6b={m0}", "--out", str(out_file)])
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["directories"][0]["label"] == "0.6b"
    assert data["directories"][0]["readme"]["declarations"]["license"] == "apache-2.0"


def test_path_declarations_and_shard_diagnostics(tmp_path: Path) -> None:
    _make_synthetic_model(tmp_path, base_model="/private_marker/model", with_index=True)
    (tmp_path / "README.md").write_text(
        "---\nbase_model: /private_marker/model\nlicense_name: C:\\private_marker\\name\n---\n"
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../private_marker/model.safetensors"}})
    )
    (tmp_path / "config.json").write_text('{"model_type": "/private_marker/config"}')
    (tmp_path / "C:\\private_marker.safetensors").write_bytes(b"bad")
    _write_safetensors(tmp_path / "extra.safetensors", {"__metadata__": {"/private_marker": 1}})
    info = qwen_inventory.inspect_directory(tmp_path, "/private_marker/label")
    assert "private_marker" not in json.dumps(info)
    assert info["safetensors"]["missing_shards"]
    assert info["safetensors"]["header_errors"]


def test_incomplete_pairs(tmp_path: Path, monkeypatch) -> None:
    def compare():
        return qwen_inventory.build_inventory([("a", tmp_path), ("b", tmp_path)])["comparisons"][0]

    empty = compare()
    assert empty["comparable"] is False
    for field in ("arch_match", "tensor_count_match", "dtype_match", "shape_signature_match",
                  "tokenizer_digests_match"):
        assert empty[field] is None
    _make_synthetic_model(tmp_path)
    assert compare()["comparable"] is True
    (tmp_path / "config.json").rename(tmp_path / "saved_config")
    assert compare()["arch_match"] is None
    (tmp_path / "saved_config").rename(tmp_path / "config.json")
    (tmp_path / "tokenizer.json").rename(tmp_path / "saved_tokenizer")
    assert compare()["tokenizer_digests_match"] is None
    (tmp_path / "saved_tokenizer").rename(tmp_path / "tokenizer.json")
    monkeypatch.setattr(qwen_inventory, "_sha256_file", lambda path: None)
    assert compare()["tokenizer_digests_match"] is None
    (tmp_path / "model.safetensors").write_bytes(b"bad")
    assert compare()["tensor_count_match"] is None


def test_partial_headers_and_generation_settings(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for path in (a, b):
        _make_synthetic_model(path, with_index=True, missing_shard=True, base_model="Qwen/Qwen3-8B")
        (path / "generation_config.json").write_text(json.dumps({"name": path.name}))
    report = qwen_inventory.build_inventory([("a", a), ("b", b)])
    assert report["directories"][0]["readme"]["declarations"]["base_model"] == "Qwen/Qwen3-8B"
    pair = report["comparisons"][0]
    assert pair["comparable"] is False
    assert pair["dtype_match"] is None
    assert pair["tokenizer_digests_match"] is True
    assert pair["generation_config_match"] is False
