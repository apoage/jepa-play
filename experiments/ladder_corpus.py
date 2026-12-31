"""The J08 ladder as a corpus of orch/tasks/SPEC-corpus.md v0, with the teacher's real answer vectors.

    JAX_PLATFORMS=cpu python -m experiments.ladder_corpus --seed S --out DIR --solved .data/solved

`train` is the J08 training rows of the seed, `dev` its tune rows. Nothing else is written: the trainer refuses
`eval_*`, and the battery takes the test cells from the ladder itself.

Words: `["<pad>", "<bos>", "<eos>", "<unk>"]` + the J08 training vocabulary in J08's order, so the word J08 numbers
i + 2 gets id i + 4 and an unknown word gets 3. Splitter and length are J08's. `answer_vec` is J07's teacher vector of
the row's answer, unscaled (the trainer scales). `form_id` is the wording template id of the level, `group` the card
index, `objects` indices into `meta.json`'s `objects`.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import battery
from experiments import solved_toddler as j07
from experiments import tiny_core as j08
from jepa_play import core
from jepa_play.cards.ladder import PAIRS
from jepa_play.cards.shapes import OBJECTS

VERSION = 0
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
UNK = 3
OBJECT_NAMES = sorted(set(PAIRS) | set(OBJECTS))  # the same for every seed


def training_vocabulary(table):
    """The vocab.json of a seed: the special tokens, then J08's training words in J08's order."""
    numbered = core.make_vocabulary([table["texts"][i] for i in np.flatnonzero(table["train"])])
    return SPECIAL + sorted(numbered, key=numbered.get)


def encode(texts, vocab, length):
    """[texts, length] token ids of the corpus, padded with 0. A word outside `vocab` is 3."""
    ids = {word: i for i, word in enumerate(vocab) if i >= len(SPECIAL)}
    rows = np.zeros((len(texts), length), np.int32)
    for row, text in enumerate(texts):
        numbers = [ids.get(word, UNK) for word in core.split_words(text)]
        if len(numbers) > length:
            raise ValueError(f"{len(numbers)} words, room for {length}: {text!r}")
        rows[row, : len(numbers)] = numbers
    return rows


def card_objects(card):
    """The object words of a card: the cue at level 1, the objects of the facts at levels 2 and 3."""
    facts, ask = card["recipe"]
    if card["level"] == 1:
        return [ask[1]]
    return sorted({name for a, _, b in facts for name in (a, b)})


def check_leakage(table):
    """The training rows of a seed against what the ladder holds out for it. Raises on any overlap."""
    cards, rows = table["cards"], np.flatnonzero(table["train"])
    trained = [cards[i] for i in np.unique(table["card"][rows])]
    held = [c for c in cards if c["split"].startswith("test_")]
    texts = {table["texts"][i] for i in rows}
    found = []
    if any(c["split"] != "train" for c in trained):
        found.append("a training row is not of a train card")
    if texts & {t for c in held for t in c["questions"]}:
        found.append("a training text is also a test text")
    forms = {(c["level"], w) for c in trained for w in c["wordings"]}
    if forms & {(c["level"], w) for c in held if c["split"] == "test_wording" for w in c["wordings"]}:
        found.append("a held-out wording is trained")
    facts = {(c["level"], c["recipe"][0]) for c in trained if c["level"] > 1}
    if facts & {(c["level"], c["recipe"][0]) for c in held if c["split"] in ("test_combination", "test_longer")}:
        found.append("a held-out set of facts is trained")
    two = [c for c in trained if c["level"] == 2]
    pairs = {frozenset(j07.objects_of(c)) for c in two}
    places = set().union(*(j07.places_of(c) for c in two))
    for card in held:
        if card["held_out"] == "pair" and frozenset(j07.objects_of(card)) in pairs:
            found.append("a held-out pair is trained")
            break
    for card in held:
        # a held-out scene keeps at least one (object, side) that training never showed; the question may ask the other
        if card["held_out"] == "object_side" and not j07.places_of(card) - places:
            found.append("a held-out object and side is trained")
            break
    if found:
        raise ValueError("leakage: " + "; ".join(found))


def arrays_of(table, rows, vocab):
    cards = table["cards"]
    card = table["card"][rows]
    wording = _wording_of(table)[rows]
    objects = np.full((len(rows), max(len(card_objects(c)) for c in cards)), -1, np.int32)
    for row, one in enumerate(card):
        names = card_objects(cards[one])
        objects[row, : len(names)] = [OBJECT_NAMES.index(n) for n in names]
    return {
        "tokens": encode([table["texts"][i] for i in rows], vocab, j08.TRAIN_LENGTH),
        "answer_id": table["answer_id"][rows].astype(np.int32),
        "answer_vec": np.asarray(table["answer_vectors"], np.float32)[table["answer_id"][rows]],
        "input_kind": np.zeros(len(rows), np.int8),
        "input_vec": np.zeros((len(rows), table["answer_vectors"].shape[1]), np.float32),
        "level": table["level"][rows].astype(np.int8),
        "form_id": np.array([cards[c]["wordings"][w] for c, w in zip(card, wording)], np.int16),
        "objects": objects,
        "label_kind": np.zeros(len(rows), np.int8),
        "group": card.astype(np.int64),
    }


def _wording_of(table):
    """Per row, which of its card's questions it is (rows of a card are in order)."""
    seen, out = {}, []
    for card in table["card"]:
        out.append(seen.get(int(card), 0))
        seen[int(card)] = out[-1] + 1
    return np.array(out)


def export(seed, directory, solved_dir):
    """Write the corpus of one seed. Returns the directory."""
    battery.use_data(solved_dir)
    table = j08.make_rows(seed)
    check_leakage(table)
    vocab = training_vocabulary(table)
    splits = {"train": np.flatnonzero(table["train"]), "dev": np.flatnonzero(table["tune"])}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta = {"version": VERSION, "teacher": battery.teacher_record(), "dim": int(table["answer_vectors"].shape[1]),
            "seed": int(seed), "world": "the J08 ladder, make_ladder(seed): train = J08 training rows, dev = J08 tune rows",
            "splits": {name: int(len(rows)) for name, rows in splits.items()}, "objects": OBJECT_NAMES}
    (directory / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    (directory / "vocab.json").write_text(json.dumps(vocab, indent=1) + "\n")
    (directory / "answers.json").write_text(json.dumps(table["answers"], indent=1) + "\n")
    for name, rows in splits.items():
        np.savez_compressed(directory / f"{name}.npz", **arrays_of(table, rows, vocab))
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True, help="the corpus directory of this seed")
    parser.add_argument("--solved", default=str(ROOT / ".data" / "solved"), help="J07's data directory")
    a = parser.parse_args(argv)
    directory = export(a.seed, a.out, a.solved)
    size = sum(f.stat().st_size for f in directory.iterdir())
    print(f"{directory}: {json.loads((directory / 'meta.json').read_text())['splits']}, {size} bytes")
    return directory


if __name__ == "__main__":
    main()
