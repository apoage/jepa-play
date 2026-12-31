"""Build the world corpus of M4 in the format of orch/tasks/SPEC-corpus.md.

    .venv/bin/python -m experiments.build_world --out .data/world/small --size small --seed 101

(CPU, a few seconds, no teacher.) Writes under <out>/:
    meta.json       version, teacher, dim, seed, size, the plan, and the splits with their item counts
    vocab.json      the token strings; the index is the id; 0 pad, 1 bos, 2 eos, 3 unk
    answers.json    the answer strings; the index is the answer id
    questions.json  the question text of every item, per split, for the embedder and for reading
    pictures/       the picture input of every item with input_kind 1, <picture_size> square uint8, as <split>.npz
    <split>.npz     the arrays of the spec; answer_vec and input_vec are added by experiments/embed_world.py

The vocabulary is made from the training questions only, with the words of core.py (`split_words`), plus the
thirty object names (M4R, change 2): every name of every form has its own input, so a held-out object is never
the unk token. The words of a held-out form stay unk, exactly as a core will see them.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_play import world as W
from jepa_play.core import split_words

VERSION = "m4-world-v2"
SEEDS = (101, 102, 103)  # the frozen set of v2; 0, 1, 2 (v0) are retired, their eval items were seen
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
LENGTH = 72  # tokens per question; the longest chain question has about 60
K = 6  # object ids stored per item: the longest chain names five objects


def make_vocab(texts, extra=()):
    """The training words plus `extra` (the object names), sorted, after the four specials."""
    words = sorted({word for text in texts for word in split_words(text)} | set(extra))
    vocab = {word: i + len(SPECIALS) for i, word in enumerate(words)}
    return [*SPECIALS, *words], vocab


def encode(texts, vocab, length=LENGTH):
    rows = np.full((len(texts), length), PAD, np.int32)
    for row, text in enumerate(texts):
        numbers = [BOS, *[vocab.get(word, UNK) for word in split_words(text)], EOS]
        if len(numbers) > length:
            raise ValueError(f"{len(numbers)} tokens, room for {length}: {text!r}")
        rows[row, : len(numbers)] = numbers
    return rows


def object_ids(names, k=K):
    ids = sorted(W.OBJECTS.index(name) for name in names)
    return (ids + [-1] * k)[:k]


def plan_summary(world):
    plan = world.plan
    return {
        "forms_held_out": {str(level): one["held_out"] for level, one in plan["forms"].items()},
        "forms_train": {str(level): one["train"] for level, one in plan["forms"].items()},
        "objects_held_out": plan["objects"]["held_out"], "objects_transfer": plan["objects"]["transfer"],
        "pairs_held_out": sorted(sorted(p) for p in plan["pairs"]["eval_new_pair"]),
        "triples_held_out": sorted(sorted(t) for t in plan["triples"]["eval_new_triple"]),
        "n_pairs_train": len(plan["pairs"]["train"]), "n_triples_train": len(plan["triples"]["train"]),
        # the held-out recipe pools, split between dev and eval_known (M4R, change 7); a level 2 id is
        # (pair, orientation, ask) with eight asks per orientation; a chain id is (triple, order, directions)
        "level_2_recipes_eval": sorted([list(p), o, a] for p, o, a in plan["recipes"]["level_2_eval"]),
        "level_2_recipes_dev": sorted([list(p), o, a] for p, o, a in plan["recipes"]["level_2_dev"]),
        "chain_recipes_eval": sorted([list(t), o, ax] for t, o, ax in plan["recipes"]["chain_eval"]),
        "chain_recipes_dev": sorted([list(t), o, ax] for t, o, ax in plan["recipes"]["chain_dev"]),
        # contradiction recipes (pair, axis) that only eval_missing tells (M4R, change 6)
        "contradictions_eval_missing": sorted([list(p), ax] for p, ax in plan["contradictions"]["eval_missing"]),
        "contradictions_train": sorted([list(p), ax] for p, ax in plan["contradictions"]["train"]),
        "contradictions_dev": sorted([list(p), ax] for p, ax in plan["contradictions"]["dev"]),
        "one_fact_recipes_dev": [[list(p), o, ax] for p, o, ax in plan["one_fact"]["dev"]],
        "one_fact_recipes_train": [[list(p), o, ax] for p, o, ax in plan["one_fact"]["train"]],
        "eval_missing_contradictions": min(round((1 - W.MISSING_OF_EVAL_MISSING) * world.counts["eval_missing"]),
                                           len(plan["contradictions"]["eval_missing"])),
        "longer_held_out_form_share": W.LONGER_HELD_OUT_FORM_SHARE,
        "picture_share": W.PICTURE_SHARE, "picture_jitter": W.PICTURE_JITTER,
        "missing_share": W.MISSING_SHARE, "contradiction_share": W.CONTRADICTION_SHARE,
        "dev_held_out_form_share": W.DEV_HELD_OUT_FORM_SHARE,
    }


def group_ids(rows, split):
    """One id per (split, set of objects, label kind): items about the same things, for paired scoring."""
    seen = {}
    out = np.zeros(len(rows), np.int64)
    for i, item in enumerate(rows):
        key = (split, tuple(item["objects"]), item["label_kind"])
        out[i] = seen.setdefault(key, len(seen) + 1)
    return out


def ask_kind(item):
    """The kind of ask, for the per-cell report (M4R, change 9): on, of, where, or picture."""
    if item["input_kind"] == 1:
        return "picture"
    return item["recipe"][1][0]


def build(out, size, seed, picture_size=768):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    world = W.World(seed, size)
    items = {split: world.items(split) for split in W.SPLITS}
    vocab_list, vocab = make_vocab([item["question"] for item in items["train"]], extra=W.OBJECTS)
    answers = sorted({item["answer"] for split in items for item in items[split]})
    answer_id = {answer: i for i, answer in enumerate(answers)}
    (out / "vocab.json").write_text(json.dumps(vocab_list) + "\n")
    (out / "answers.json").write_text(json.dumps(answers) + "\n")
    questions = {split: [item["question"] for item in items[split]] for split in W.SPLITS}
    (out / "questions.json").write_text(json.dumps(questions, indent=0) + "\n")

    picture_dir = out / "pictures"
    picture_dir.mkdir(exist_ok=True)
    summary = {"split_counts": {}, "label_counts": {}, "length_counts": {}, "form_counts": {}, "unique_questions": {},
               "unknown_words": {}, "token_max": {}, "picture_counts": {}, "orientation_counts": {},
               "ask_counts": {}, "answer_counts": {}, "facts_counts": {}}
    train_words = set(vocab)
    for split in W.SPLITS:
        rows = items[split]
        texts = [row["question"] for row in rows]
        tokens = encode(texts, vocab)
        n = len(rows)
        label = np.array([row["label_kind"] for row in rows], np.int8)
        input_kind = np.array([row["input_kind"] for row in rows], np.int8)
        # The orientation of a picture item (which object is on the left or top), which its bare-ask text cannot
        # carry and the leakage checker needs to see that no picture recipe is in two splits. -1 for a text item.
        picture_orientation = np.array([W.World.orientation_of(row["recipe"]) if row["input_kind"] == 1 else -1 for row in rows], np.int8)
        np.savez(
            out / f"{split}.npz",
            tokens=tokens, answer_id=np.array([answer_id[row["answer"]] for row in rows], np.int32),
            input_kind=input_kind, picture_orientation=picture_orientation,
            level=np.array([row["level"] for row in rows], np.int8),
            form_id=np.array([row["form"] for row in rows], np.int16),
            objects=np.array([object_ids(row["objects"]) for row in rows], np.int32),
            label_kind=label, group=group_ids(rows, split),
        )
        pictures = [row for row in rows if row["input_kind"] == 1]
        if pictures:
            np.savez_compressed(picture_dir / f"{split}.npz",
                     pictures=np.stack([W.draw_picture(row["picture"], picture_size) for row in pictures]),
                     rows=np.array([i for i, row in enumerate(rows) if row["input_kind"] == 1], np.int64))
        summary["split_counts"][split] = n
        summary["label_counts"][split] = {str(k): int(v) for k, v in zip(*np.unique(label, return_counts=True))}
        summary["length_counts"][split] = {str(k): int(v) for k, v in zip(*np.unique([row["length"] for row in rows], return_counts=True))}
        summary["form_counts"][split] = len({row["form"] for row in rows})
        summary["unique_questions"][split] = len(set(texts))
        summary["unknown_words"][split] = sorted({word for text in texts for word in split_words(text)} - train_words)
        summary["token_max"][split] = int((tokens != PAD).sum(1).max())
        summary["picture_counts"][split] = len(pictures)
        level_2 = [row for row in rows if row["length"] == 1 and row["label_kind"] == W.ANSWERABLE]
        summary["orientation_counts"][split] = {str(o): sum(1 for row in level_2 if W.World.orientation_of(row["recipe"]) == o) for o in (0, 1)}
        # cells reported apart (M4R, change 9): by ask kind, by chain length, and side against "cannot tell"
        summary["ask_counts"][split] = {k: sum(1 for row in rows if row["label_kind"] == W.ANSWERABLE and ask_kind(row) == k)
                                        for k in ("on", "of", "where", "picture")}
        summary["facts_counts"][split] = {str(n_): sum(1 for row in rows if row["length"] == n_) for n_ in (1, 2, 3, 4)}
        summary["answer_counts"][split] = {a: sum(1 for row in rows if row["answer"] == a) for a in answers}
    meta = {
        "version": VERSION, "seed": seed, "size": size, "dim": 768, "teacher": "embeddinggemma-2",
        "teacher_revision": "f9972ac22e696a105c482202646979e33e4b5a1e", "tokens": SPECIALS, "objects": W.OBJECTS,
        "sides": W.SIDES, "n_forms": W.N_FORMS, "token_length": LENGTH, "picture_size": picture_size,
        "plan": plan_summary(world), "splits": {s: len(items[s]) for s in W.SPLITS}, "summary": summary,
        "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"out": str(out), "vocab": len(vocab_list), "answers": len(answers), "splits": meta["splits"],
                      "pictures": summary["picture_counts"],
                      "unknown_words_eval": {s: len(summary["unknown_words"][s]) for s in W.SPLITS if s.startswith("eval")}}))
    return meta


def fingerprint(corpus):
    """sha256 over meta.json, vocab.json, answers.json and every <split>.npz: what a training run records."""
    corpus = Path(corpus)
    digest = hashlib.sha256()
    for name in ["meta.json", "vocab.json", "answers.json", *sorted(p.name for p in corpus.glob("*.npz"))]:
        digest.update(hashlib.sha256((corpus / name).read_bytes()).digest())
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / ".data" / "world" / "small"))
    parser.add_argument("--size", choices=sorted(W.SIZES), default="small")
    parser.add_argument("--small", action="store_true", help="the small local check build (same as --size small)")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--picture-size", type=int, default=768)
    parser.add_argument("--fingerprint", help="print the sha256 of this corpus directory and stop")
    a = parser.parse_args()
    if a.fingerprint:
        print(fingerprint(a.fingerprint))
    else:
        build(a.out, "small" if a.small else a.size, a.seed, a.picture_size)
