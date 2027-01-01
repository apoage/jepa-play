"""The battery: cells, controls, the planted readers, and the J08 reproduction when the data is there."""
import copy
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from experiments import battery as B
from experiments import ladder_corpus
from experiments import tiny_core as j08
from jepa_play import core
from jepa_play.cards.ladder import CANNOT_TELL, make_ladder

# The checkout that holds the J08 checkpoints and J07's data: JEPA_PLAY_MAIN, or this one.
MAIN = Path(os.environ.get("JEPA_PLAY_MAIN", Path(__file__).resolve().parents[1]))

SEEDS_3 = [0, 1, 2]


@pytest.fixture(scope="module")
def solved_dir():
    """J07's data directory, wherever it is on this machine. Tests that need it skip when it is absent."""
    for place in (Path(__file__).resolve().parents[1] / ".data" / "solved", MAIN / ".data" / "solved"):
        if (place / "predictions_seed0.npz").exists():
            B.use_data(place)
            return place
    pytest.skip("J07's saved answer vectors are not on this machine")


# --- cells, without J07's data ---


def test_cells_are_j07_s_plus_the_j08_sub_cells():
    cards = make_ladder(0)
    table = {"card": np.array([i for i, c in enumerate(cards) for _ in c["questions"]])}
    names = B.all_names(cards)
    cells = {}
    for card, rows in B.rows_by_card(table).items():
        for name in names[card]:
            cells.setdefault(name, []).extend(rows)
    assert len(cells) == len({n for one in names for n in one})
    assert "2 | test_combination, new pair | on | no leaning object" in cells
    assert "3 | test_longer | length 5" in cells and "3 | test_longer | answer cannot tell, end facts agree" in cells
    # every text lies in at least one cell, and no text lies in a cell of another level
    level = np.array([c["level"] for c in cards for _ in c["questions"]])
    for name, rows in cells.items():
        assert (level[rows] == int(name[0])).all(), name


def test_partial_readers_are_the_end_fact_readers():
    """one_fact repeats the fact about x; end_facts agrees with it unless x and y lean different ways."""
    level_3 = [c for c in make_ladder(0) if c["level"] == 3]
    readers = B.lazy_readers(level_3, 3)["test_longer"]
    for i in [i for i, c in enumerate(level_3) if c["split"] == "test_longer"]:
        card = level_3[i]
        facts, (_, x, y) = card["recipe"]
        x_side = ["left" if a == x else "right" for a, _, b in facts if x in (a, b)][0]
        assert readers["one_fact"][i] == [x_side] * len(card["questions"])
        assert readers["end_facts"][i][0] in (x_side, CANNOT_TELL)


# --- the planted readers, with J07's data ---


def test_perfect_reader_scores_100_everywhere(solved_dir):
    result = B.battery("planted", None, None, "perfect", SEEDS_3)
    assert set(result["won"]) | set(result["tied"]) == set(result["cells"])
    assert not result["lost"] and not result["inconclusive"]
    for cell, row in result["cells"].items():
        assert row["core"]["mean"] == pytest.approx(1.0), cell
        assert row["core minus lazy"]["mean"] == pytest.approx(row["bar"]["mean"] * -1 + 1.0)


def test_end_facts_reader_ties_the_bar_on_chains_and_never_beats_itself(solved_dir):
    """The planted core that reads only the end facts scores exactly like the end_facts control everywhere at level 3.
    On longer chains end_facts is the bar, so the core ties it. On a triple end_facts is the whole task and is not in
    the bar (one_fact is), so a reader of the end facts wins there. Where both end facts agree but the chain turns,
    it scores 0 like its control and loses to the word counter: the battery sees that it reads too little."""
    result = B.battery("planted", None, None, "end_facts", SEEDS_3)
    triple, longer = "3 | test_combination, new triple", "3 | test_longer"
    for cell in (triple, longer, "3 | test_wording"):
        assert result["cells"][cell]["core"]["mean"] == pytest.approx(result["cells"][cell]["controls"]["end_facts"]["mean"])
    assert result["cells"][longer]["verdict"] == "tied"
    assert set(result["cells"][longer]["strongest lazy"]) == {"end_facts"}
    assert result["cells"][triple]["verdict"] == "won" and set(result["cells"][triple]["strongest lazy"]) == {"one_fact"}
    agree = result["cells"]["3 | test_longer | answer cannot tell, end facts agree"]
    assert agree["core"]["mean"] == pytest.approx(0.0)  # it reads too little: both ends agree, the chain turns
    # never above the bar in any seed; the bar is noisy there, so three seeds need not give a "lost" interval
    assert agree["verdict"] in ("lost", "inconclusive") and all(gap <= 0 for gap in agree["core minus lazy"]["seeds"])
    assert "3 | test_longer | answer cannot tell, end facts agree" not in result["won"] and len(result["lost"]) <= 1


def test_the_bar_is_the_strongest_lazy_reader_and_matches_j08(solved_dir):
    """Every lazy reader's score in every eval cell equals J08's `lazy_of` on the same cards, with one exception that
    is J07's: `word_bag_kind` on an 'of' cell is reported there as the whole split's score. The bar on longer chains
    is the end-facts reader."""
    for seed in SEEDS_3:
        run = B.one_seed(seed, "planted", None, None, "perfect")
        right, cards = run["right"], run["cards"]
        for cell, rows in run["cells"].items():
            if cell.endswith(" | train") or " | train | " in cell:
                continue  # J07's lazy_of fits a train split in place; train cells decide nothing
            for name, theirs in B.lazy_of_cell(cell, cards).items():
                if name not in B.LAZY or (name == "word_bag_kind" and cell.endswith(" | of")):
                    continue  # `chance` is no reader; the "of" exception is documented in the plan
                one = B.score(run["controls"][name], run["cells"], right, run["answers"])[cell]
                if one is None:
                    continue
                assert one["top1"] == pytest.approx(theirs, abs=1e-9), (seed, cell, name)
        rows = run["cells"]["3 | test_longer"]
        scores = {name: float((run["controls"][name][rows] == right[rows]).mean()) for name in B.LAZY if (run["controls"][name][rows] >= 0).all()}
        assert max(scores, key=scores.get) == "end_facts"


def test_verdicts_apart_from_equal():
    assert B.verdict([0.1, 0.2, 0.15, 0.12, 0.18]) == "won"
    assert B.verdict([-0.1, -0.2, -0.15, -0.12, -0.18]) == "lost"
    assert B.verdict([0.0, 0.0, 0.0, 0.0, 0.0]) == "tied"
    assert B.verdict([0.3, -0.2, 0.1, -0.1, 0.0]) == "inconclusive"  # not "equal"
    assert B.verdict([0.0, 0.1, -0.1, 0.05, -0.05]) == "inconclusive"


def test_undefined_controls_are_none_not_zero():
    cells = {"a": np.array([0, 1, 2]), "b": np.array([3, 4])}
    picked = np.array([1, 1, 1, -1, -1])
    right = np.array([1, 1, 0, 0, 0])
    out = B.score(picked, cells, right, ["x", "y"])
    assert out["a"]["top1"] == pytest.approx(2 / 3) and out["b"] is None
    assert B.defined([out, out], "b") is None and B.defined([out, out], "a") == [2 / 3, 2 / 3]


def test_slim_staging_data_gives_the_same_tables(solved_dir, tmp_path):
    """The staging copy of J07's data (answers, vectors, mean only) gives the same tables as the full files."""
    full = B.one_seed(0, "planted", None, None, "perfect")
    slim = B.slim_data(solved_dir, tmp_path / "slim", [0, 1, 2])
    B.use_data(slim)
    try:
        run = B.one_seed(0, "planted", None, None, "perfect")
        assert run["texts"] == full["texts"]
        assert (run["right"] == full["right"]).all() and run["answers"] == full["answers"]
        assert {k: v.tolist() for k, v in run["cells"].items()} == {k: v.tolist() for k, v in full["cells"].items()}
        assert (run["controls"]["average vector"] == full["controls"]["average vector"]).all()
    finally:
        B.use_data(solved_dir)


# --- the J08 reproduction, when the checkpoints are there too ---


def test_j08_checkpoints_reproduce_the_saved_answers(solved_dir):
    """Every J08 checkpoint gives the answers J08 saved, at every K, all but a few near-ties: J08 saved them from a GPU
    run and this is CPU arithmetic (2 to 8 of 78,000 texts differed on 31 December 2026). The data files hold
    `trained, K=<k>` for k = 1, 2, 4, 8; the saved file of a seed is read from the same data directory."""
    main = MAIN
    data = main / ".data" / "core"
    for arm in ("infonce", "mse", "sigreg", "classes"):
        ckpt = main / ".checkpoints/tiny_core" / f"{arm}_seed{{s}}.eqx"
        if not ckpt.with_name(f"{arm}_seed0.eqx").exists() or not (data / f"{arm}_seed0.npz").exists():
            pytest.skip(f"J08's {arm} checkpoints or saved answers are not on this machine")
        for seed in (0, 3):  # two seeds, each arm: the first and a later one
            run = B.one_seed(seed, "tiny", Path(str(ckpt).format(s=seed)), arm, None)
            with np.load(data / f"{arm}_seed{seed}.npz") as saved:
                assert saved["texts"].tolist() == list(run["texts"])
                for k in (1, 2, 4, 8):
                    differing = int((run["core"][k] != saved[f"trained, K={k}"].astype(int)).sum())
                    assert differing <= 2e-4 * len(run["texts"]), (arm, seed, k, differing)
    assert B.count_parameters("infonce") == 1_310_848


def test_j08_infonce_verdicts_are_the_known_ones(solved_dir):
    """J08's verdicts for infonce over its five seeds: chains lost to the end-facts reader, triples and new pairs won.
    With three seeds the chain interval includes zero; J08's verdicts are five-seed verdicts, so five are used. Reads
    the saved battery of the first run when it is there; computes it otherwise."""
    saved = Path(__file__).resolve().parents[1] / "notes" / "results" / "battery-j08-infonce.json"
    if saved.exists():
        result = json.loads(saved.read_text())
        assert result["seeds"] == [0, 1, 2, 3, 4] and result["arm"] == "infonce"
    else:
        main = MAIN
        ckpt = main / ".checkpoints/tiny_core/infonce_seed{s}.eqx"
        if not ckpt.with_name("infonce_seed0.eqx").exists():
            pytest.skip("J08's checkpoints are not on this machine")
        result = B.battery("tiny", str(ckpt), "infonce", None, [0, 1, 2, 3, 4])
    assert result["teacher"]["model"] == "google/embeddinggemma-2"
    cells = result["cells"]
    longer, triple = cells["3 | test_longer"], cells["3 | test_combination, new triple"]
    assert longer["verdict"] == "lost" and set(longer["strongest lazy"]) == {"end_facts"}
    assert longer["core"]["mean"] == pytest.approx(0.603, abs=0.001) and longer["bar"]["mean"] == pytest.approx(0.879, abs=0.001)
    assert longer["core minus lazy"]["low"] == pytest.approx(-0.509, abs=0.002)  # J08: -50.9 to -4.2
    assert triple["verdict"] == "won" and set(triple["strongest lazy"]) == {"one_fact"}
    assert triple["core minus lazy"]["mean"] == pytest.approx(0.307, abs=0.001)
    assert cells["2 | test_combination, new pair | on"]["verdict"] == "won"
    assert cells["2 | test_combination, new pair | on"]["core minus lazy"]["mean"] == pytest.approx(0.394, abs=0.001)


# --- the G9 gate (M5C) ---


def test_of_cells_are_marked_a_floor_and_the_coin_is_never_below_the_bar_there(solved_dir):
    result = B.battery("planted", None, None, "perfect", SEEDS_3)
    for cell, row in result["cells"].items():
        assert row["floor only"] == cell.endswith("| of"), cell
        if row["floor only"]:
            assert row["bar"]["mean"] == pytest.approx(1.0), cell
    assert set(B.GATE_CELLS) <= set(result["cells"])
    assert all(c in B.GATE_FLOOR for c in result["cells"] if c in B.GATE_CELLS and c.endswith("| of"))


def test_every_outcome_of_the_rule():
    won, lost, tied, wide = "won", "lost", "tied", "inconclusive"
    assert B.outcome_of([], won, won, won, []) == B.PASS
    assert B.outcome_of(["3 | test_longer"], won, won, won, ["3 | test_wording"]) == B.FAIL_LOST
    for twin in (lost, tied, wide):
        assert B.outcome_of([], won, won, twin, []) == B.TEACHER_GAIN
    assert B.outcome_of([], tied, wide, won, ["3 | test_wording"]) == B.PARAPHRASE
    assert B.outcome_of([], wide, won, won, []) == B.INCONCLUSIVE
    assert B.outcome_of([], won, wide, won, []) == B.INCONCLUSIVE
    for gain, above in ((tied, won), (won, lost), (wide, lost), (tied, wide), (lost, won), (won, tied)):
        assert B.outcome_of([], gain, above, won, []) == B.FAIL_NO_GAIN, (gain, above)
    for gain in (won, lost, tied, wide):  # every combination has an outcome, and only a full gain passes
        for above in (won, lost, tied, wide):
            for twin in (won, lost, tied, wide):
                out = B.outcome_of([], gain, above, twin, [])
                assert out is not None and (out == B.PASS) == (gain == above == twin == won)


def dressed(result, core, arm):
    """A planted battery under the labels of a gate battery. Its scores stay the planted reader's."""
    out = copy.deepcopy(result)
    size = {"new": B.GATE_SIZE, "reference": B.GATE_REFERENCE}.get(core)
    out.update({"core": "scale" if size else core, "arm": arm, "final step": [True] * len(out["seeds"]),
                "config": {**size, "thinking": 4, "steps": 100} if size else {},
                "batch": 128 if size else None, "corpus fingerprints": list("abcde") if size else None})
    return out


@pytest.fixture(scope="module")
def planted_five(solved_dir):
    return {plant: B.battery("planted", None, None, plant, B.SEEDS) for plant in ("perfect", "end_facts")}


def four(planted_five, new, reference):
    return (dressed(planted_five[new], "new", "infonce"), dressed(planted_five[reference], "reference", "infonce"),
            dressed(planted_five[new], "new", "classes"), dressed(planted_five[reference], "reference", "classes"))


def test_the_gate_on_two_planted_batteries(planted_five, capsys):
    """A recomposer against a reader of the end facts passes. The reader of the end facts passes against nothing:
    against itself there is no gain, against the recomposer it loses cells."""
    result = B.gate(*four(planted_five, "perfect", "end_facts"))
    assert result["outcome"] == B.PASS and not result["lost"] and result["why"] == []
    longer = result["cells"]["3 | test_longer"]["difference"]
    by_hand = np.subtract(planted_five["perfect"]["cells"]["3 | test_longer"]["core"]["seeds"],
                          planted_five["end_facts"]["cells"]["3 | test_longer"]["core"]["seeds"])
    assert longer["seeds"] == pytest.approx(by_hand.tolist()) and longer["verdict"] == "won"
    assert B.gate(*four(planted_five, "end_facts", "end_facts"))["outcome"] == B.FAIL_NO_GAIN
    lost = B.gate(*four(planted_five, "end_facts", "perfect"))
    assert lost["outcome"] == B.FAIL_LOST and "3 | test_longer" in lost["lost"]
    new, ref, _, ref_twin = four(planted_five, "perfect", "end_facts")
    same = dressed(planted_five["end_facts"], "new", "classes")  # the twin does not show the gain
    assert B.gate(new, ref, same, ref_twin)["outcome"] == B.TEACHER_GAIN
    capsys.readouterr()
    B.print_gate(result)
    assert capsys.readouterr().out.startswith("G9: pass\n")


def test_no_verdict_without_everything(planted_five, capsys, tmp_path):
    new, ref, new_twin, ref_twin = four(planted_five, "perfect", "end_facts")
    one_short = copy.deepcopy(new)
    one_short["seeds"], one_short["per seed"] = one_short["seeds"][:4], one_short["per seed"][:4]
    unfinished = {**new, "final step": [True] * 4 + [False]}
    small = {**new, "config": {**new["config"], "width": 384}}
    wrong_arm = {**new, "arm": "mse"}
    for args in ((one_short, ref, new_twin, ref_twin), (unfinished, ref, new_twin, ref_twin), (small, ref, new_twin, ref_twin),
                 (wrong_arm, ref, new_twin, ref_twin), (new, ref, None, ref_twin), (new, None, new_twin, ref_twin),
                 (ref, ref, new_twin, ref_twin)):
        result = B.gate(*args)
        assert result["outcome"] == B.NO_VERDICT and result["why"]
        capsys.readouterr()
        B.print_gate(result)
        assert capsys.readouterr().out.startswith("G9: no G9 verdict (")
    # from the command line, with a reference battery file that is not there
    path = tmp_path / "new.json"
    path.write_text(json.dumps(new))
    out = B.main(["--battery", str(path), "--against", str(tmp_path / "absent.json"), "--out", str(tmp_path / "gate.json")])
    assert out["outcome"] == B.NO_VERDICT and "the reference battery is missing" in out["why"]
    assert capsys.readouterr().out.startswith("G9: no G9 verdict")


def test_the_gate_gives_no_verdict_for_a_reference_of_another_recipe_or_budget(planted_five):
    new, ref, new_twin, ref_twin = four(planted_five, "perfect", "end_facts")
    of_j08 = (dressed(planted_five["end_facts"], "tiny", "infonce"), dressed(planted_five["end_facts"], "tiny", "classes"))
    result = B.gate(new, of_j08[0], new_twin, of_j08[1])
    assert result["outcome"] == B.NO_VERDICT
    assert any(why.startswith("reference: a tiny core") and "trained the same way" in why for why in result["why"])
    for change, said in (({"batch": 32}, "batch 32"), ({"config": {**ref["config"], "steps": 50}}, "steps 50")):
        result = B.gate(new, {**ref, **change}, new_twin, ref_twin)
        assert result["outcome"] == B.NO_VERDICT
        assert [why for why in result["why"] if why.startswith("reference: another budget") and said in why]
        assert B.gate(new, ref, new_twin, {**ref_twin, **change})["outcome"] == B.NO_VERDICT
    other_size = {**ref, "config": {**ref["config"], "state": 256}}
    assert B.gate(new, other_size, new_twin, ref_twin)["outcome"] == B.NO_VERDICT
    elsewhere = {**ref, "corpus fingerprints": list("abcdx")}
    assert any("another corpus" in why for why in B.gate(new, elsewhere, new_twin, ref_twin)["why"])


def test_the_gate_counts_a_loss_on_a_new_wording_cell(planted_five, capsys):
    new, ref, new_twin, ref_twin = four(planted_five, "perfect", "end_facts")
    cell = "2 | test_wording | on"
    for k, one in enumerate(new["per seed"]):
        one["scores"]["core, K=4"][cell]["top1"] = ref["per seed"][k]["scores"]["core, K=4"][cell]["top1"] - 0.1
    result = B.gate(new, ref, new_twin, ref_twin)
    assert result["cells"]["3 | test_longer"]["difference"]["verdict"] == "won"
    assert result["outcome"] == B.FAIL_LOST and result["lost"] == [cell]
    assert result["cells"][cell]["roles"] == ["floor", "new form"]
    assert result["cells"]["3 | test_wording"]["roles"] == ["floor", "new form"]
    capsys.readouterr()
    B.print_gate(result)
    assert capsys.readouterr().out.startswith(f"G9: fail: cells lost ({cell})\n")


def test_the_gate_prints_j08_for_information_and_it_decides_nothing(planted_five, capsys, tmp_path):
    batteries = dict(zip(("new", "ref", "new_twin", "ref_twin"), four(planted_five, "perfect", "end_facts")))
    batteries["j08"] = dressed(planted_five["perfect"], "tiny", "infonce")
    paths = {}
    for name, one in batteries.items():
        paths[name] = str(tmp_path / f"{name}.json")
        Path(paths[name]).write_text(json.dumps(one))
    out = B.main(["--battery", paths["new"], "--against", paths["ref"], "--twin", paths["new_twin"], paths["ref_twin"],
                  "--j08", paths["j08"], str(tmp_path / "absent.json"), "--out", str(tmp_path / "gate.json")])
    assert out["outcome"] == B.PASS  # the J08 core equals the new one: as a reference it would give no gain
    table = out["j08 (for information; decides nothing)"]
    assert table[paths["j08"]]["cells"]["3 | test_longer"]["verdict"] == "tied"
    assert table[str(tmp_path / "absent.json")] is None
    printed = capsys.readouterr().out
    assert printed.startswith("G9: pass\n") and "for information; decides nothing" in printed


def test_a_missing_checkpoint_is_said_in_the_first_line(solved_dir, tmp_path, capsys):
    ckpt = MAIN / ".checkpoints/tiny_core/infonce_seed0.eqx"
    if not ckpt.exists():
        pytest.skip("J08's checkpoints are not on this machine")
    shutil.copy(ckpt, tmp_path / ckpt.name)
    result = B.battery("tiny", str(tmp_path / "infonce_seed{s}.eqx"), "infonce", None, [0, 1])
    assert result["seeds"] == [0] and result["missing seeds"] == [1]
    capsys.readouterr()
    B.print_table(result)
    assert capsys.readouterr().out.startswith("no G9 verdict")


# --- the ladder as a corpus, and a scale core ---


@pytest.fixture(scope="module")
def corpus_dir(solved_dir, tmp_path_factory):
    pytest.importorskip("jepa_play.core_scale", reason="M1's scaled core is not on the path")
    return ladder_corpus.export(0, tmp_path_factory.mktemp("corpus") / "seed0", solved_dir)


def test_the_corpus_holds_the_j08_training_texts(corpus_dir):
    from experiments import train_core_scale as trainer

    table = j08.make_rows(0)
    vocab = json.loads((corpus_dir / "vocab.json").read_text())
    j08_vocabulary = j08.training_data(table)[1]
    assert vocab[:4] == ["<pad>", "<bos>", "<eos>", "<unk>"]
    assert all(vocab[number + 2] == word for word, number in j08_vocabulary.items())  # J08's i + 2 is id i + 4
    data = trainer.load_corpus(corpus_dir, slots=2048)  # accepts the directory
    train = data["splits"]["train"]
    texts = [table["texts"][i] for i in np.flatnonzero(table["train"])]
    assert train["tokens"].shape == (len(texts), j08.TRAIN_LENGTH)
    assert [[vocab[t] for t in row if t] for row in train["tokens"]] == [core.split_words(t) for t in texts]
    assert ladder_corpus.encode(["the zzyzx ."], vocab, 5)[0].tolist()[1] == 3
    assert not list(corpus_dir.glob("eval_*")) and {p.stem for p in corpus_dir.glob("*.npz")} == {"train", "dev"}
    assert json.loads((corpus_dir / "meta.json").read_text())["splits"]["dev"] == int(table["tune"].sum())
    B.check_corpus(data, table, 0)
    with pytest.raises(ValueError):
        B.check_corpus(data, table, 1)


def test_the_corpus_targets_are_the_trainers_and_not_quite_j08s(corpus_dir):
    """`answer_targets` centres on the mean over the answers, J08 on J07's mean answer (over training rows). So the
    scales differ by about 1.4 % and the offsets too: a scale core is picked against the trainer's targets."""
    from experiments import train_core_scale as trainer

    table = j08.make_rows(0)
    data = trainer.load_corpus(corpus_dir, slots=2048)
    targets, mean, scale, known = trainer.answer_targets(data)
    vectors = table["answer_vectors"].astype(np.float32)
    want, want_scale = core.scaled_targets(vectors, vectors.mean(0))
    assert known.all() and scale == pytest.approx(want_scale, rel=1e-5) and np.allclose(targets, want, atol=1e-4)
    j08_scale = core.scaled_targets(table["answer_vectors"], table["mean"])[1]
    assert 0.005 < abs(scale / j08_scale - 1) < 0.03


def test_the_leakage_check_sees_a_held_out_card(solved_dir):
    table = j08.make_rows(0)
    ladder_corpus.check_leakage(table)
    for split in ("test_combination", "test_wording", "test_longer"):
        leaked = dict(table)
        leaked["train"] = table["train"] | ((table["split"] == split) & (np.arange(len(table["split"])) % 7 == 0))
        with pytest.raises(ValueError, match="leakage"):
            ladder_corpus.check_leakage(leaked)


def test_a_planted_scale_checkpoint_scores_end_to_end(corpus_dir, solved_dir, tmp_path, monkeypatch):
    """A few CPU steps of a very small core_scale on the exported corpus, then the whole battery and `--against`."""
    import argparse

    import equinox as eqx

    from experiments import train_core_scale as trainer
    from jepa_play import core_scale

    ckpts = tmp_path / "ckpts_seed0"
    trainer.train(argparse.Namespace(
        corpus=str(corpus_dir), preset=None, loss="infonce", precision="fp32", seed=0, batch=8, steps=4, hours=None,
        ckpt_dir=str(ckpts), ckpt_minutes=0.0, chunk=2, slots=core_scale.SLOTS, width=32, depth=1, rate=None,
        weight_decay=None, heads=2, thinking=None, dropout=None, temperature=None, sigreg_weight=None, goal_rule="a test",
        fresh=False))
    template = str(tmp_path / "ckpts_seed{s}" / "ckpt_00000004.npz")
    corpus = str(corpus_dir.parent / "seed{s}")
    result = B.battery("scale", template, None, None, [0], corpus=corpus)
    assert result["arm"] == "infonce" and result["final step"] == [True] and result["missing seeds"] == []
    assert result["parameters"] == core_scale.param_count(core_scale.Config(**result["config"]))
    assert set(result["per seed"][0]["scores"]) >= {f"core, K={k}" for k in (1, 2, 4, 8)}
    assert set(B.GATE_CELLS) <= set(result["cells"])
    # one encoder pass for all K gives what core_scale.run gives per K, and an unseen word is an empty place
    model, config, _ = B.load_scale(template.format(s=0), 0)
    vocab = json.loads((corpus_dir / "vocab.json").read_text())
    tokens = ladder_corpus.encode(j08.make_rows(0)["texts"][:20], vocab, j08.FULL_LENGTH)
    outputs = B.scale_outputs(model, tokens, (1, 2, 4, 8), chunk=32)
    for k in (1, 8):
        direct = core_scale.run(model, tokens, np.zeros((20, config.dim), np.float32), np.zeros(20, bool), k, chunk=32)[1]
        np.testing.assert_allclose(outputs[k], direct, atol=1e-4)
    unknown = tokens.copy()
    unknown[:, 0] = ladder_corpus.UNK
    louder = eqx.tree_at(lambda m: m.words, model, model.words.at[ladder_corpus.UNK].add(100.0))
    np.testing.assert_allclose(B.scale_outputs(louder, unknown, (4,), chunk=32)[4],  # <unk> is an empty place
                               B.scale_outputs(model, unknown, (4,), chunk=32)[4], atol=1e-5)
    # the reference's geometry through the trainer (--preset none): the size the gate asks for
    small = tmp_path / "small_seed0"
    trainer.train(argparse.Namespace(
        corpus=str(corpus_dir), preset=None, loss="infonce", precision="fp32", seed=0, batch=8, steps=4, hours=None,
        ckpt_dir=str(small), ckpt_minutes=0.0, chunk=2, slots=core_scale.SLOTS, width=128, depth=4, rate=None,
        weight_decay=None, heads=4, thinking=None, dropout=None, temperature=None, sigreg_weight=None,
        goal_rule="a test", fresh=False))
    built = B.battery("scale", str(tmp_path / "small_seed{s}" / "ckpt_00000004.npz"), None, None, [0], corpus=corpus)
    assert {name: built["config"][name] for name in B.GATE_REFERENCE} == B.GATE_REFERENCE
    assert built["parameters"] == 3_371_776 and built["batch"] == 8
    why = B.gate(result, built)["why"]
    assert not any(one.startswith("reference:") and ("parameters" in one or "budget" in one or "corpus" in one)
                   for one in why), why
    # --against between a scale and a tiny battery
    reference = B.battery("planted", None, None, "perfect", [0])
    gate = B.gate(result, reference)
    assert gate["outcome"] == B.NO_VERDICT and set(B.GATE_CELLS) <= set(gate["cells"])
    # another seed's corpus or a corpus the core did not train on is refused
    other = ladder_corpus.export(1, tmp_path / "other", solved_dir)
    with pytest.raises(ValueError):
        B.battery("scale", template, None, None, [0], corpus=str(other))

    from test_readiness import exercise_interlock

    def run(checkpoint, manifest, *args):
        return B.main(["--core", "scale", "--ckpt", checkpoint, "--corpus", corpus, "--solved", str(solved_dir),
                       "--ready-manifest", str(manifest), "--quiet", "--out", str(tmp_path / "ready.json"), *args])

    exercise_interlock(tmp_path, Path(template.format(s=0)), "ladder", monkeypatch, run)
