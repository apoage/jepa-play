"""A small synthetic corpus in the format of orch/tasks/SPEC-corpus.md, until M4's corpus.py lands.

The world is sides: objects stand on the left or the right of a line, or in a chain (A left of B left of C).
Levels 1 to 4, four wording templates per level, of which number 3 is held out of `train` so a reader can check
that held-out forms are absent from training. label_kind 1 asks about an empty side ("cannot tell"), 2 puts two
objects on the same side ("contradiction"). A share of the items are pictures: the scene lives in `input_vec`
(same scene, same vector), `tokens` carry a caption without any object word and the question.

Only `train` and `dev` are written: the eval_* splits are M4's job, and M1 must never open one. The answer
vectors and picture vectors are fixed seeded numbers, a stand-in for the teacher: content is not the point
here, the format is.
"""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np

from jepa_play.core import split_words

VERSION = 0
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
OBJECTS = ("robin", "otter", "heron", "vole", "moth", "crab", "wren", "toad", "eel", "lynx", "ibex", "crow",
           "dove", "hare", "seal", "wasp", "koi", "owl", "bee", "fox", "elk", "tern", "puma", "orca")
CANNOT_TELL, CONTRADICTION = "cannot tell", "contradiction"
HELD_OUT_FORM = 3  # of every level: this wording never appears in train


def _scene_vector(scene, dim):
    """Same scene, same vector: the teacher's picture embedding is a fixed number of the facts."""
    rng = np.random.default_rng(zlib.crc32(" | ".join(sorted(scene)).encode()))
    return rng.standard_normal(dim).astype(np.float32)


def _items(rng, n, pic_share, allow_held_out):
    """`n` items as dicts. Form 3 goes in only when `allow_held_out` (dev)."""
    items = []
    while len(items) < n:
        level = int(rng.choice(4, p=(0.35, 0.3, 0.2, 0.15))) + 1
        form = int(rng.integers(4))
        if form == HELD_OUT_FORM and not allow_held_out:
            continue
        a, b, c, d = (OBJECTS[i] for i in rng.choice(len(OBJECTS), size=4, replace=False))
        chain = (a, b, c) if level == 3 else (a, b, c, d)
        label, scene, objects, answer, text = 0, (), (), None, ""
        if level == 1:
            if rng.random() < 0.1:  # a fact is missing: the asked side is empty
                label, scene, objects, answer = 1, (f"{a} right",), (a,), CANNOT_TELL
                text = f"the {a} is on the right. what is on the left?"
            else:
                scene, objects, answer = (f"{a} left",), (a,), a
                text = f"the {a} is on the left. what is on the left?"
        elif level == 2:
            objects = (a, b)
            if rng.random() < 0.1:
                label, scene, answer = 2, (f"{a} left", f"{b} left"), CONTRADICTION
                text = f"the {a} is on the left. the {b} is on the left. what is on the left?"
            elif rng.random() < 0.15:
                label, scene, answer = 1, (f"{a} left",), CANNOT_TELL
                text = f"the {a} is on the left. what is on the right?"
            else:
                side = ("left", "right")[int(rng.integers(2))]
                scene = (f"{a} left", f"{b} right")
                answer = a if side == "left" else b
                text = f"the {a} is on the left, the {b} is on the right. what is on the {side}?"
        else:
            scene, objects = tuple(f"{x} < {y}" for x, y in zip(chain, chain[1:])), chain
            pick = int(rng.integers(3))
            if pick == 0:
                answer = chain[-2]
                text = f"{' '.join(f'the {x} is left of the {y}.' for x, y in zip(chain, chain[1:]))} what is left of the {chain[-1]}?"
            elif pick == 1:
                answer = chain[1]
                text = f"{' '.join(f'the {x} is left of the {y}.' for x, y in zip(chain, chain[1:]))} what is right of the {chain[0]}?"
            elif rng.random() < 0.5:  # nothing beyond that end: the fact is missing
                answer, label = CANNOT_TELL, 1
                text = f"{' '.join(f'the {x} is left of the {y}.' for x, y in zip(chain, chain[1:]))} what is right of the {chain[-1]}?"
            else:  # two facts disagree about the same place
                answer, label = CONTRADICTION, 2
                text = f"the {chain[0]} is left of the {chain[1]}. the {chain[2]} is left of the {chain[1]}. what is left of the {chain[1]}?"
        picture = rng.random() < pic_share
        if picture:  # the caption must not contain the answer word, so it names no object at all
            text = "a scene with some things on a line. " + text.rsplit(". ", 1)[-1]
        items.append({"level": level, "form": form, "text": text, "answer": answer, "scene": scene,
                      "label": label, "picture": picture, "objects": objects})
    return items


def make_corpus(seed, n_train, n_dev, dim, pic_share=0.25):
    """The corpus as arrays: {split: {name: array}}, plus vocab, answers and meta."""
    rng = np.random.default_rng(seed)
    train = _items(rng, n_train, pic_share, allow_held_out=False)
    dev = _items(rng, n_dev, pic_share, allow_held_out=True)
    answers = sorted({i["answer"] for i in train} | {i["answer"] for i in dev})
    words = sorted({t for i in [*train, *dev] for t in split_words(i["text"])})
    vocab = [PAD, BOS, EOS, UNK] + words
    vectors = rng.standard_normal((len(answers), dim)).astype(np.float32)  # the teacher's fixed answer vectors
    answer_id = {a: i for i, a in enumerate(answers)}
    object_id = {o: i for i, o in enumerate(OBJECTS)}
    everything = [*train, *dev]
    longest, widest = max(len(split_words(i["text"])) for i in everything), max(len(i["objects"]) for i in everything)
    splits, group_next = {}, 1
    for name, items in (("train", train), ("dev", dev)):
        n = len(items)
        tokens = np.zeros((n, longest), np.int32)
        answer_vec = np.zeros((n, dim), np.float32)
        input_vec = np.zeros((n, dim), np.float32)
        group = np.zeros(n, np.int64)
        for row, item in enumerate(items):
            tokens[row, : len(split_words(item["text"]))] = [vocab.index(t) for t in split_words(item["text"])]
            answer_vec[row] = vectors[answer_id[item["answer"]]]
            if item["picture"]:
                input_vec[row] = _scene_vector(item["scene"], dim)
        # Rows of the same scene share a group id (paired scoring), everything else is 0.
        by_scene = {}
        for row, item in enumerate(items):
            if item["label"] == 0:
                if item["scene"] not in by_scene:
                    by_scene[item["scene"]] = group_next
                    group_next += 1
                group[row] = by_scene[item["scene"]]
        splits[name] = {
            "tokens": tokens,
            "answer_id": np.array([answer_id[i["answer"]] for i in items], np.int32),
            "answer_vec": answer_vec,
            "input_kind": np.array([i["picture"] for i in items], np.int8),
            "input_vec": input_vec,
            "level": np.array([i["level"] for i in items], np.int8),
            "form_id": np.array([i["form"] for i in items], np.int16),
            "objects": np.full((n, widest), -1, np.int32),
            "label_kind": np.array([i["label"] for i in items], np.int8),
            "group": group,
        }
        for row, item in enumerate(items):
            splits[name]["objects"][row, : len(item["objects"])] = [object_id[o] for o in item["objects"]]
    meta = {"version": VERSION, "teacher": "fixed seeded vectors (stand-in, no real teacher)", "dim": dim, "seed": seed,
            "world": "sides, levels 1 to 4, wording forms 0 to 3, form 3 held out of train",
            "splits": {"train": len(train), "dev": len(dev)}}
    return {"splits": splits, "vocab": vocab, "answers": answers, "meta": meta}


def write_corpus(corpus, directory):
    """The one directory of SPEC-corpus v0. eval_* splits are not written: M4 owns them."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meta.json").write_text(json.dumps(corpus["meta"], indent=1, sort_keys=True))
    (directory / "vocab.json").write_text(json.dumps(corpus["vocab"], indent=1))
    (directory / "answers.json").write_text(json.dumps(corpus["answers"], indent=1))
    for name, arrays in corpus["splits"].items():
        np.savez_compressed(directory / f"{name}.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train", type=int, default=4000)
    parser.add_argument("--dev", type=int, default=800)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--pic-share", type=float, default=0.25)
    a = parser.parse_args()
    write_corpus(make_corpus(a.seed, a.train, a.dev, a.dim, a.pic_share), a.dir)
    print(f"corpus in {a.dir}: train {a.train}, dev {a.dev}, dim {a.dim}, seed {a.seed}")
