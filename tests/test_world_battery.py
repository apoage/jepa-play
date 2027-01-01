"""M5BW: the battery, the paired rule and the gate of the world corpus. Retired seed 0 for everything that needs eval
splits (vectors are made up); the local small build of seed 101, train and dev only, for the planted checkpoint of the
plan's build."""
import argparse
import copy
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from experiments import battery as B
from experiments import build_world
from experiments import train_core_scale as trainer
from experiments import world_battery as WB
from jepa_play import controls, core_scale
from jepa_play import corpus as C

# The local small build of seed 101 (a worktree's data, not in Git): JEPA_WORLD_SMALL names it; unset, these tests skip.
SMALL_101 = Path(os.environ.get("JEPA_WORLD_SMALL", ""))


def plant(corpus, directory, seed, arm="infonce"):
    """A few CPU steps of the smallest core on the corpus: a checkpoint with its sidecar, as the trainer writes it."""
    trainer.train(argparse.Namespace(
        corpus=str(corpus), preset=None, loss=arm, precision="fp32", seed=seed, batch=8, steps=4, hours=None,
        ckpt_dir=str(directory), ckpt_minutes=0.0, chunk=2, slots=core_scale.SLOTS, width=32, depth=1, rate=None,
        weight_decay=None, heads=2, thinking=None, dropout=None, temperature=None, sigreg_weight=None,
        goal_rule="a test", fresh=False))
    return directory / "ckpt_00000004.npz"


@pytest.fixture(scope="module")
def seed_0(tmp_path_factory):
    """The small world of retired seed 0 with made-up vectors, and a planted checkpoint of it."""
    base = tmp_path_factory.mktemp("world0")
    root = base / "seed0"
    build_world.build(root, "small", 0, picture_size=32)
    rng = np.random.default_rng(0)
    answers = json.loads((root / "answers.json").read_text())
    vectors = rng.normal(size=(len(answers), 768)).astype(np.float32)
    for name in C.SPLITS:
        with np.load(root / f"{name}.npz") as saved:
            arrays = dict(saved)
        arrays["answer_vec"] = vectors[arrays["answer_id"]]
        arrays["input_vec"] = rng.normal(size=(len(arrays["answer_id"]), 768)).astype(np.float32)
        arrays["input_vec"][arrays["input_kind"] == 0] = 0
        np.savez(root / f"{name}.npz", **arrays)
    plant(root, base / "ckpt0", 0)
    return base


@pytest.fixture(scope="module")
def result_0(seed_0):
    return WB.world_battery(str(seed_0 / "ckpt{s}" / "ckpt_00000004.npz"), str(seed_0 / "seed{s}"), seeds=[0])


def test_world_readiness_before_scoring(seed_0, tmp_path, monkeypatch):
    from test_readiness import exercise_interlock

    def run(checkpoint, manifest, *args):
        return B.main(["--core", "scale", "--ckpt", checkpoint, "--corpus", str(seed_0 / "seed{s}"),
                       "--ready-manifest", str(manifest), "--quiet", "--out", str(tmp_path / "ready.json"), *args])

    exercise_interlock(tmp_path, seed_0 / "ckpt0" / "ckpt_00000004.npz", "world", monkeypatch, run)


def view_of_101(out):
    """Train and dev of the small build of seed 101, nothing else: no eval file is opened."""
    if not (SMALL_101 / "meta.json").exists():
        pytest.skip("the local small build of seed 101 is not on this machine")
    out.mkdir(parents=True)
    meta = json.loads((SMALL_101 / "meta.json").read_text())
    meta["splits"] = {name: meta["splits"][name] for name in ("train", "dev")}
    (out / "meta.json").write_text(json.dumps(meta))
    questions = json.loads((SMALL_101 / "questions.json").read_text())
    (out / "questions.json").write_text(json.dumps({name: questions[name] for name in meta["splits"]}))
    for name in ("vocab.json", "answers.json", "train.npz", "dev.npz"):
        shutil.copy(SMALL_101 / name, out / name)
    return out


def test_world_planted_checkpoint_of_seed_101_scores_train_and_dev(tmp_path):
    root = view_of_101(tmp_path / "seed101")
    plant(root, tmp_path / "ckpt101", 101)
    out = tmp_path / "battery.json"
    B.main(["--core", "scale", "--ckpt", str(tmp_path / "ckpt{s}" / "ckpt_00000004.npz"), "--corpus",
            str(tmp_path / "seed{s}"), "--seeds", "101", "--out", str(out)])
    result = json.loads(out.read_text())
    assert result["world"] and result["splits"] == ["train", "dev"] and result["arm"] == "infonce"
    cells = result["cells"]
    assert round(cells["train"]["bar"]["mean"], 3) == 0.699 and round(cells["dev"]["bar"]["mean"], 3) == 0.593
    assert cells["dev"]["script, information only"] == [1.0]
    for cell in ("dev | ask_on", "dev | form_held_out", "dev | picture_on", f"dev | {WB.PAIR_SIBLING}",
                 f"dev | {WB.PAIR_MISSING}", f"dev | {WB.PAIR_BOTH}"):
        assert cell in cells
    assert set(cells["dev"]) >= {"core", "core minus bar", "verdict", "core, K=1", "core, K=8"}
    # the top-1 is the share of the scored rows whose picked answer is answer_id
    run = WB.one_seed(tmp_path / "ckpt101" / "ckpt_00000004.npz", root, 101)
    data = run["data"]
    rows = C.scored_rows(data, "dev")
    assert cells["dev"]["core"]["mean"] == pytest.approx(
        float((run["picked"]["dev"][4][rows] == data.split("dev").answer_id[rows]).mean()))
    # a gate on an unfinished, partial, one-seed battery gives no verdict
    gate = WB.world_gate(result, result, result, result)
    assert gate["outcome"] == WB.NO_VERDICT and gate["why"]


def test_world_checkpoint_of_other_data_or_split_without_vectors_is_refused(seed_0, tmp_path):
    other = tmp_path / "seed0"
    shutil.copytree(seed_0 / "seed0", other)
    meta = json.loads((other / "meta.json").read_text())
    meta["made"] = "another day"
    (other / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="was trained on"):
        WB.one_seed(seed_0 / "ckpt0" / "ckpt_00000004.npz", other, 0)
    build_world.build(tmp_path / "bare", "small", 0, picture_size=32)
    with pytest.raises(ValueError, match="no vectors"):
        WB.one_seed(seed_0 / "ckpt0" / "ckpt_00000004.npz", tmp_path / "bare", 0)


def test_world_every_gate_cell_exists_and_the_bars_are_controls_bars(seed_0, result_0):
    assert set(WB.WORLD_CELLS) <= set(result_0["cells"])
    assert result_0["leakage"] == ["clean"]
    data = C.load(seed_0 / "seed0")
    bars = controls.bars(data)
    for name in C.SPLITS:
        assert result_0["cells"][name]["bar"]["mean"] == pytest.approx(bars[name][0])
    assert result_0["cells"]["eval_missing"]["floor only"]
    assert result_0["cells"][f"eval_missing | {WB.PAIR_BOTH}"]["bar"]["mean"] == 0.5


def changed(a, b):
    return len(a - b), len(b - a)


def test_world_paired_rule_finds_a_sibling_or_says_none(seed_0):
    data = C.load(seed_0 / "seed0")
    split = data.split("eval_missing")
    names = set(data.meta["objects"])
    seen = WB.train_keys(data)
    rows, found, none = WB.siblings(data, "eval_missing", seen)
    assert len(found) + none == len(split) and len(found) > 0.75 * len(split)
    held = {data.meta["objects"][int(i)] for i in data.meta["plan"]["objects_held_out"]}
    for row, one in zip(rows, found):
        facts, ask = C.read_question(split.texts[row], names)
        new_facts, new_ask = C.read_question(one["text"], names)
        assert len(new_facts) == len(facts)  # the same number of facts
        assert C.recipe_key(one["text"], names) not in seen
        assert controls.solve_text(new_facts, new_ask) == one["answer"] != C.CANNOT_TELL
        assert not held & {n for _, a, b in new_facts for n in (a, b)}
        if len(facts) == 1:
            assert new_ask == ask and changed(facts, new_facts) == (1, 1)
        else:
            assert changed(facts, new_facts) == (1, 1)
    assert WB.siblings(data, "eval_missing", seen)[1] == found  # fixed by the item and the seed
    # with every candidate told in train there is none, and the item leaves both halves
    class Everything:
        def __contains__(self, key):
            return True

    rows, found, none = WB.siblings(data, "eval_missing", Everything())
    assert not found and none == len(split)


def test_world_paired_rule_on_dev_of_seed_101(tmp_path):
    data = C.load(view_of_101(tmp_path / "v"))
    rows, found, none = WB.siblings(data, "dev")
    assert len(found) + none == int((data.split("dev").label_kind != 0).sum()) == 84
    lazy, script = WB.sibling_controls(data, "dev", rows, found)
    assert script == 1.0
    assert lazy["always_abstain"] == {WB.PAIR_SIBLING: 0.0, WB.PAIR_MISSING: 1.0}


def fake(result, arm, size, values):
    """A battery that passes the blockers, made from a real one; `values` sets cells to per-seed scores."""
    b = copy.deepcopy(result)
    seeds = WB.WORLD_SEEDS
    b.update(seeds=seeds, arm=arm, batch=[WB.WORLD_BATCH] * 3, leakage=["clean"] * 3)
    b["final step"], b["corpus fingerprints"] = [True] * 3, [{"x": s} for s in seeds]
    b["config"] = {**b["config"], **WB.WORLD_SIZES[size], "steps": WB.WORLD_STEPS, "arm": arm}
    b["pairs"] = [b["pairs"][0]] * 3
    for row in b["cells"].values():
        row["bar"]["seeds"] = [0.5] * 3
    b["per seed"] = [{"seed": s, "scores": {f"core, K={WB.WORLD_K}": {
        c: {"top1": values.get(c, [0.6] * 3)[i]} for c in b["cells"]}}} for i, s in enumerate(seeds)]
    return b


def four(result, big=None, small=None, big_twin=None, small_twin=None):
    return (fake(result, "infonce", "new", big or {}), fake(result, "infonce", "reference", small or {}),
            fake(result, "classes", "new", big_twin or {}), fake(result, "classes", "reference", small_twin or {}))


def test_world_gate_outcomes(result_0):
    deciding = WB.WORLD_DECIDING
    up, up_more = {deciding: [0.70, 0.71, 0.72]}, {deciding: [0.80, 0.81, 0.82]}
    assert WB.world_gate(*four(result_0, big=up, big_twin=up_more))["outcome"] == WB.PASS
    assert WB.world_gate(*four(result_0, big=up))["outcome"] == WB.TEACHER_GAIN
    for cell in (*WB.WORLD_FLOOR, *WB.WORLD_TRANSFER, *WB.WORLD_PAIR):
        lost = {**up, cell: [0.3, 0.31, 0.32]}
        out = WB.world_gate(*four(result_0, big=lost, big_twin=up_more))
        assert out["outcome"] == WB.FAIL_LOST and out["lost"] == [cell]
    beside = {"eval_transfer": [0.70, 0.71, 0.72]}
    assert WB.world_gate(*four(result_0, big=beside))["outcome"] == WB.BESIDE_ONLY
    noisy = {deciding: [0.5, 0.7, 0.9]}  # mean above both, the two-degree interval spans zero
    assert WB.world_gate(*four(result_0, big=noisy))["outcome"] == WB.INCONCLUSIVE
    assert WB.world_gate(*four(result_0))["outcome"] == WB.FAIL_NO_GAIN
    assert WB.world_gate(*four(result_0)[:3], None)["outcome"] == WB.NO_VERDICT


def test_world_gate_blockers(result_0):
    def why(mutate):
        batteries = list(four(result_0))
        mutate(batteries[0])
        out = WB.world_gate(*batteries)
        assert out["outcome"] == WB.NO_VERDICT
        return "; ".join(out["why"])

    assert "three are needed" in why(lambda b: b.update(seeds=[101]))
    assert "batch" in why(lambda b: b.update(batch=[64] * 3))
    assert "last step" in why(lambda b: b.update({"final step": [True, False, True]}))
    assert "leakage" in why(lambda b: b.update(leakage=["not checked: the corpus lacks splits"] * 3))
    assert "same corpora" in why(lambda b: b.update({"corpus fingerprints": [{}] * 3}))
    assert "parameters" in why(lambda b: b["config"].update(width=384))
    assert "differ in more" in why(lambda b: b["config"].update(rate=2e-3))
    assert "without a sibling" in why(lambda b: b.update(pairs=[{"eval_missing": {"items": 200, "without a sibling": 200}}] * 3))


def test_world_interval_uses_two_degrees_of_freedom():
    one = WB.interval([0.05, 0.06, 0.07])
    assert one["high"] - one["mean"] == pytest.approx(4.303 * 0.01 / np.sqrt(3))
    assert WB.verdict([0.05, 0.06, 0.07]) == "won" and WB.verdict([0.0, 0.05, 0.10]) == "inconclusive"
