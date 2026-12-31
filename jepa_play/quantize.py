"""8-bit export of the scaled core's weights: symmetric per output channel, scales in FP32.

For a matrix of shape [out, in], every output channel (row) is stored as int8 with one FP32 scale:
q = round(w / s) with s = max|row| / 127, clipped to [-127, 127]; the loader multiplies back. The drift of
that representation is what experiments/quantized_drift.py measures.

Vectors (norms, biases, the start vector) stay FP32: they are a rounding of the tail, not a matrix product.
Named matrices can be kept in FP32 (--fp32 step head) when drift says the 8 bits hurt there - the predictor
block ("the state") and the head are the candidates the brief allows to keep.

    .venv/bin/python -m jepa_play.quantize --checkpoint CKPT.npz [--out EXPORT.npz] [--fp32 step head]

Without --out the export goes next to the checkpoint directory, into <directory>-export, never into it.
"""
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

FORMAT = "jepa-play int8 export v1"
LEVELS = 127  # symmetric, no -128: q and -q are the same distance from the scale


def _path_of(keys):
    """The tree path of a leaf as a string: blocks/3/to_qkv/weight."""
    def part(key):
        name = getattr(key, "name", None)  # GetAttrKey
        if name is not None:
            return str(name)
        idx = getattr(key, "idx", None)  # SequenceKey
        if idx is not None:
            return str(idx)
        return str(getattr(key, "key", key))  # DictKey and the rest

    return "/".join(part(key) for key in keys)


def quantize_leaves(params, keep_fp32=()):
    """One entry per leaf: int8 values plus an FP32 scale per output channel, or FP32 when kept.

    A leaf stays FP32 when it is not a matrix of [out, in] (norms, biases, the start vector) or when its path
    contains one of `keep_fp32` (for example "step" keeps the predictor block, "head" the head). An all-zero
    row gets scale 1, so its bytes stay meaningful.
    """
    entries = []
    for keys, leaf in jax.tree_util.tree_flatten_with_path(params)[0]:
        leaf = np.asarray(leaf)
        name = _path_of(keys)
        if leaf.ndim != 2 or any(kept in name for kept in keep_fp32):
            entries.append({"path": name, "kind": "f32", "shape": list(leaf.shape), "values": leaf})
            continue
        scale = np.maximum(np.abs(leaf).max(1) / LEVELS, np.finfo(np.float32).tiny).astype(np.float32)
        values = np.clip(np.rint(leaf / scale[:, None]), -LEVELS, LEVELS).astype(np.int8)
        entries.append({"path": name, "kind": "q", "shape": list(leaf.shape), "values": values, "scale": scale})
    return entries


def dequantize(entry):
    """The FP32 matrix the export holds: q * scale. A second quantization gives the same bytes again."""
    if entry["kind"] == "f32":
        return entry["values"]
    return entry["values"].astype(np.float32) * entry["scale"][:, None]


def default_export_path(checkpoint):
    """<dir>-export/ckpt_N.int8.npz: outside the checkpoint directory, where the trainer resumes and prunes."""
    checkpoint = Path(checkpoint).resolve()
    return checkpoint.parent.with_name(checkpoint.parent.name + "-export") / f"{checkpoint.stem}.int8.npz"


def export_facts(checkpoint, keep_fp32):
    """What an export was made from; a reused export must say the same."""
    with open(checkpoint, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": digest, "keep_fp32": sorted(set(keep_fp32))}


def save_export(path, entries, config=None, extra=None):
    """EXPORT.npz (q/<path>, s/<path>, f/<path>) next to EXPORT.json with the manifest."""
    arrays, tensors = {}, []
    for entry in entries:
        prefix = "f" if entry["kind"] == "f32" else "q"
        arrays[f"{prefix}/{entry['path']}"] = entry["values"]
        if entry["kind"] == "q":
            arrays[f"s/{entry['path']}"] = entry["scale"]
        tensors.append({key: value for key, value in entry.items() if key not in ("values", "scale")})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    manifest = {"format": FORMAT, "tensors": tensors, "byte_report": byte_report(entries)}
    if config is not None:
        manifest["config"] = asdict(config)
    if extra:
        manifest.update(extra)
    Path(path).with_suffix(".json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def load_export(path, config):
    """The parameters as the loader sees them: q * scale, exactly the values the export holds.

    The tree is rebuilt from the config and filled in the order of its leaves, which is the order the export
    was written in; a manifest that does not fit the config fails here and not later.
    """
    from jepa_play import core_scale

    path = Path(path)
    manifest = json.loads(path.with_suffix(".json").read_text())
    saved = manifest["tensors"]
    want = core_scale.Config(**manifest["config"]) if "config" in manifest else config
    fresh_paths = [_path_of(keys) for keys, _ in jax.tree_util.tree_flatten_with_path(
        core_scale.start(want, jax.random.key(0))[0])[0]]
    if [entry["path"] for entry in saved] != fresh_paths:
        raise ValueError("the manifest does not fit this config: the tensors come in another order or number")
    with np.load(path) as file:
        leaves = []
        for entry in saved:
            if entry["kind"] == "f32":
                leaves.append(jnp.asarray(file[f"f/{entry['path']}"], jnp.float32))
            else:
                leaves.append(jnp.asarray(dequantize({**entry, "values": file[f"q/{entry['path']}"],
                                                      "scale": file[f"s/{entry['path']}"]})))
    _, tree = jax.tree_util.tree_flatten(core_scale.start(want, jax.random.key(0))[0])
    return jax.tree_util.tree_unflatten(tree, leaves)


def byte_report(entries):
    """Bytes of the export per tensor and in total, against the same numbers in FP32."""
    rows = []
    for entry in entries:
        n = int(np.prod(entry["shape"])) if entry["shape"] else 1
        export = n + entry["shape"][0] * 4 if entry["kind"] == "q" else n * 4  # int8 values + one FP32 scale per row
        rows.append({"path": entry["path"], "kind": entry["kind"], "shape": entry["shape"],
                     "bytes": export, "fp32_bytes": n * 4})
    total, fp32 = sum(row["bytes"] for row in rows), sum(row["fp32_bytes"] for row in rows)
    return {"tensors": rows, "bytes": total, "fp32_bytes": fp32, "share": total / fp32 if fp32 else 1.0}


def load_training_checkpoint(path, key=0):
    """(params, config) of a training checkpoint of experiments.train_core_scale: its sidecar holds the config."""
    from jepa_play import core_scale

    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    config = core_scale.Config(**meta["config"])
    fresh = core_scale.start(config, jax.random.key(key))[0]
    leaves, tree = jax.tree_util.tree_flatten(fresh)
    with np.load(path) as file:
        values = [jnp.asarray(file[f"p{i}"]) for i in range(len(leaves))]
    return jax.tree_util.tree_unflatten(tree, values), config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="ckpt_<step>.npz of train_core_scale")
    parser.add_argument("--out", help="the export to write, .npz; default <checkpoint dir>-export/")
    parser.add_argument("--fp32", nargs="*", default=[], help="path parts kept in FP32, e.g. step head")
    a = parser.parse_args()
    params, config = load_training_checkpoint(a.checkpoint)
    entries = quantize_leaves(params, keep_fp32=tuple(a.fp32))
    a.out = a.out or default_export_path(a.checkpoint)
    save_export(a.out, entries, config=config, extra=export_facts(a.checkpoint, a.fp32))
    report = byte_report(entries)
    print(f"export {a.out}: {report['bytes']:,} bytes for {report['fp32_bytes']:,} FP32 bytes ({report['share']:.3f})")
    for row in report["tensors"]:
        if row["kind"] == "f32":
            print(f"  FP32 {row['path']} {row['shape']} {row['bytes']:,}")
    print(f"byte report in {Path(a.out).with_suffix('.json')}")
