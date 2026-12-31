"""The corpus loader and the leakage checker for the format of orch/tasks/SPEC-corpus.md (M4 owns both).

    corpus = load(".data/world/small")             # a Corpus: meta, vocab, answers, one Split per split
    corpus.split("train").tokens                   # int32 [N, L]; .answer_id, .answer_vec, .input_kind, .input_vec,
                                                  # .level, .form_id, .objects, .label_kind, .group as arrays
    check_leakage(corpus)                          # raises LeakageError on the first leak; returns a report otherwise
    check_leakage(corpus, strict=False)            # the report only, with `problems` as a list of strings

What the checker refuses (the SPEC's rule: no eval form id, held-out object or full recipe in train, and the
M4R rework of 31 December 2026):

  forms      a form id that any eval_new_wording item uses must not appear in train
  objects    an object id in the plan's held-out list must not appear in any train item
  pairs      a pair of train objects in the plan's held-out pairs must not be told together in train
  triples    a held-out triple must not be told together in train
  recipes    a full recipe (the set of facts and the ask) of an eval_* text item must not be a train recipe;
             eval_new_wording repeats training recipes on purpose, and a picture item's input is the picture
             (its text is the bare ask), so picture items are under the picture rule below instead
  lengths    no chain longer than the longest training chain may appear in train
  pictures   input_kind 1 only in eval_pictures and in a share of train and dev; its question text must not
             contain the answer word; a picture recipe is in one split only (the plan deals them three ways)
  vocab      every training word in the vocabulary, and every object name (so a held-out name is never unk)
  pools      the plan's held-out level 2 and chain recipes are never told in train; dev draws from the dev half
             and eval_known from the eval half only, so tuning on dev never sees an eval_known recipe
  orientations  at level 2 both objects take both places, in every split: the name-sorted first object is on
             the left or top in about half the items (M4R found one orientation gave the answer away)
  labels     no label phrase: "that is all i know" and "but also" appear nowhere (M4R: they gave the label away)
  contradictions  the recipes reserved for eval_missing are told in no other split, and dev's are not train's

The recipe of an item is read back from the text, as in tests/test_cards_ladder.py, never from a field: a
checker that trusts the field it checks checks nothing. `read_question(text)` shares no code with the generator.
"""
import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jepa_play.core import split_words

SPLITS = ("train", "dev", "eval_known", "eval_new_wording", "eval_new_pair", "eval_new_object", "eval_new_triple",
          "eval_longer_chains", "eval_transfer", "eval_missing", "eval_pictures")
EVAL_SPLITS = tuple(s for s in SPLITS if s.startswith("eval"))
STEP = {"left": (0, -1), "right": (0, 1), "top": (1, -1), "above": (1, -1), "bottom": (1, 1), "below": (1, 1),
        "over": (1, -1), "under": (1, 1)}
CANNOT_TELL = "cannot tell"
LABEL_PHRASES = ("that is all i know", "but also")


class LeakageError(RuntimeError):
    """The corpus has a leak: train holds something an eval split tests."""


@dataclass(frozen=True)
class Split:
    name: str
    tokens: np.ndarray  # int32 [N, L]
    answer_id: np.ndarray  # int32 [N]
    answer_vec: np.ndarray | None  # float32 [N, dim] or None before embedding
    input_kind: np.ndarray  # int8 [N]
    input_vec: np.ndarray | None  # float32 [N, dim] or None before embedding
    level: np.ndarray  # int8 [N]
    form_id: np.ndarray  # int16 [N]
    objects: np.ndarray  # int32 [N, k], -1 padded
    label_kind: np.ndarray  # int8 [N]
    group: np.ndarray  # int64 [N]
    texts: list  # the question text of each item, from questions.json when present
    picture_orientation: np.ndarray | None = None  # int8 [N]: 0/1 for a picture item, -1 for a text item (M4C)

    def __len__(self):
        return len(self.answer_id)

    def picture_recipe_key(self, row, objects_list, ask, answer):
        """The recipe key of a picture item from what the format stores: its two objects, which of them is on
        the left or top, and the ask read from the bare caption. A text item's recipe comes from its text."""
        ids = sorted(int(o) for o in self.objects[row] if o >= 0)
        a, b = (objects_list[i] for i in ids)
        smaller, larger = (a, b) if int(self.picture_orientation[row]) == 0 else (b, a)
        side = answer if ask[0] == "where" else ask[1]  # a side ask names no side; its answer gives the axis
        axis = 0 if side in ("left", "right") else 1
        if ask[0] == "where":
            ask = ("where", *sorted(ask[1:]))
        return frozenset({(axis, smaller, larger)}), ask

    def rows(self, label_kind=None, level=None):
        """Row numbers of the items with this label kind (0 answerable, 1 missing, 2 contradictory) and level."""
        keep = np.ones(len(self), bool)
        if label_kind is not None:
            keep &= self.label_kind == label_kind
        if level is not None:
            keep &= self.level == level
        return np.flatnonzero(keep)

    def picture_rows(self):
        return np.flatnonzero(self.input_kind == 1)

    def text_rows(self, label_kind=0):
        """The answerable text items: label 0 and not a picture."""
        return np.flatnonzero((self.label_kind == label_kind) & (self.input_kind == 0))


@dataclass(frozen=True)
class Corpus:
    root: Path
    meta: dict
    vocab: list
    answers: list
    splits: dict

    def split(self, name):
        if name not in self.splits:
            raise KeyError(f"no split {name!r}; the corpus has {sorted(self.splits)}")
        return self.splits[name]

    @property
    def dim(self):
        return int(self.meta["dim"])

    def words(self, numbers):
        """Token ids of one item -> the words (specials dropped)."""
        return [self.vocab[i] for i in numbers if i >= 4]

    def fingerprint(self):
        import hashlib
        digest = hashlib.sha256()
        for name in ["meta.json", "vocab.json", "answers.json", *sorted(p.name for p in self.root.glob("*.npz"))]:
            digest.update(hashlib.sha256((self.root / name).read_bytes()).digest())
        return digest.hexdigest()


def load(root, with_vectors=None):
    """The corpus at `root`. `with_vectors` None: require answer_vec where the split has been embedded, allow
    missing elsewhere; True: require them; False: never load them (fast, for the leakage checker)."""
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text())
    vocab = json.loads((root / "vocab.json").read_text())
    answers = json.loads((root / "answers.json").read_text())
    questions_path = root / "questions.json"
    questions = json.loads(questions_path.read_text()) if questions_path.exists() else {}
    if len(vocab) < 4 or vocab[:4] != meta["tokens"]:
        raise ValueError(f"{root}: vocab.json must start with {meta['tokens']}")
    splits = {}
    for name, n in meta["splits"].items():
        with np.load(root / f"{name}.npz", allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        required = ("tokens", "answer_id", "input_kind", "level", "form_id", "objects", "label_kind", "group")
        missing = [key for key in required if key not in arrays]
        if missing:
            raise ValueError(f"{root}/{name}.npz lacks {missing}")
        for key in required:
            if len(arrays[key]) != n:
                raise ValueError(f"{root}/{name}.npz: {key} has {len(arrays[key])} rows, meta says {n}")
        has_vectors = "answer_vec" in arrays and "input_vec" in arrays
        if with_vectors is True and not has_vectors:
            raise ValueError(f"{root}/{name}.npz has no vectors; run experiments/embed_world.py")
        if has_vectors and with_vectors is not False:
            if arrays["answer_vec"].shape != (n, meta["dim"]) or arrays["input_vec"].shape != (n, meta["dim"]):
                raise ValueError(f"{root}/{name}.npz: vectors have the wrong shape")
            if not (np.isfinite(arrays["answer_vec"]).all() and np.isfinite(arrays["input_vec"]).all()):
                raise ValueError(f"{root}/{name}.npz: NaN or infinity in the vectors")
        else:
            arrays["answer_vec"] = arrays["input_vec"] = None
        splits[name] = Split(
            name, arrays["tokens"], arrays["answer_id"], arrays["answer_vec"], arrays["input_kind"], arrays["input_vec"],
            arrays["level"], arrays["form_id"], arrays["objects"], arrays["label_kind"], arrays["group"],
            questions.get(name, []), arrays.get("picture_orientation"),
        )
    return Corpus(root, meta, vocab, answers, splits)


def scored_rows(corpus, name):
    """The rows of a split that a model and the controls are scored on: the answerable items, except that in
    eval_new_object those whose answer is a held-out object are left out (M4R, change 2: a name never trained cannot
    be mapped to its answer vector), so what is left answers a training object or a side. eval_missing has no answerable items; its rows are all scored (abstention)."""
    split = corpus.split(name)
    if name == "eval_missing":
        return np.arange(len(split))
    rows = np.flatnonzero(split.label_kind == 0)
    if name == "eval_new_object":
        held = {corpus.meta["objects"][int(i)] for i in corpus.meta["plan"]["objects_held_out"]}
        rows = np.array([r for r in rows if corpus.answers[int(split.answer_id[r])] not in held], np.int64)
    return rows


def cells(corpus, name):
    """The scored rows of a split apart by cell (M4R, changes 8 and 9): by ask ("on", "of", "where"; a picture
    item is also under "ask_picture" and "picture_<ask>"), by the number of facts, by answer (a side, an object,
    or "cannot tell"), and by training or held-out form, alone and per chain length. A dict of {cell: rows}."""
    split = corpus.split(name)
    objects = _object_words(corpus.meta)
    held = {int(f) for one in corpus.meta["plan"]["forms_held_out"].values() for f in one}
    out = {}
    for row in scored_rows(corpus, name):
        order, ask = read_question(split.texts[row], objects)
        answer = corpus.answers[int(split.answer_id[row])]
        kind = "cannot_tell" if answer == CANNOT_TELL else "object" if answer in objects else "side"
        names = [f"ask_{ask[0]}", f"answer_{kind}"]
        if split.input_kind[row] == 1:
            names += ["ask_picture", f"picture_{ask[0]}", "length_1"]
        else:
            form = "form_held_out" if int(split.form_id[row]) in held else "form_train"
            names += [f"length_{len(order)}", form, f"length_{len(order)}_{form}"]
        for cell in names:
            out.setdefault(cell, []).append(row)
    return {k: np.array(v, np.int64) for k, v in out.items()}


# --- reading a question back from its text: no code shared with the generator ----

def _object_words(meta):
    """The object names from meta.json, so the reader does not import the generator."""
    return set(meta["objects"])


def read_question(text, objects):
    """Question text -> (facts as a set of (axis, smaller, larger), ask as ("where", x, y) | ("on", side) | ("of", side, ref)).

    Facts are returned with the smaller object first: ("left": a, b) means a is left of b; a mirrored statement
    ("b right of a") is turned round, so a recipe and its mirror are one key. Raises ValueError when the text
    does not fit the known templates; that is a leak of a kind too: an item the checker cannot read.
    """
    # The question is the last sentence; everything before it is told. The ladder's split: a ". " that has no
    # further ". " after it. (The missing-fact mark of the first plan is cut out too, so an old text still reads.)
    said, _, asked = text.partition(". that is all i know. ")
    if asked:
        said, asked = said.strip(), asked.strip()
    else:
        parts = re.split(r"[.!?] (?!.*[.!?] )", text.strip(), maxsplit=1)
        if len(parts) < 2:
            said, asked = "", parts[0].strip()  # a picture input: no facts, the question only
        else:
            said, asked = parts[0].strip(), parts[1].strip()
    tokens = re.findall(r"[a-z]+", said)
    order = set()
    words = [w for w in tokens if w in objects or w in STEP]

    def add(a, word, b):
        axis, sign = STEP[word]
        order.add((axis, a, b) if sign < 0 else (axis, b, a))

    # Shapes of a told scene: chains of "a left of b" facts (three words each), and level 2 scenes where each
    # object comes with its own side ("left: a. right: b.", "a is on the left, b is on the right", "a stands left
    # of b while b stands on the right", "nothing is on the left but the a ...").
    if not words:
        pass
    elif len(words) == 5 and words[1] in STEP and words[4] in STEP:
        # "a <of> b while b <on>": the same fact twice
        add(words[0], words[1], words[2])
        add(words[2], words[4], words[0])
    elif len(words) == 4 and words[0] in STEP and words[2] in STEP and words[1] in objects and words[3] in objects:
        # "left: a. right: b." and "nothing is on the left but the a. nothing is on the right but the b."
        add(words[1], words[0], words[3])
        add(words[3], words[2], words[1])
    elif len(words) == 4 and words[1] in STEP and words[3] in STEP and words[0] in objects and words[2] in objects:
        # "a left, b right." and "a is on the left; b is on the right."
        add(words[0], words[1], words[2])
        add(words[2], words[3], words[0])
    else:
        if len(words) % 3:
            raise ValueError(f"cannot read the facts of {text!r}: {words}")
        for i in range(0, len(words), 3):
            x, y, z = words[i:i + 3]
            if x in STEP:  # "left of the ball is the star"
                add(z, x, y)
            else:
                add(x, y, z)
    asked_words = re.findall(r"[a-z]+", asked)
    named = [w for w in asked_words if w in objects]
    sides = [w for w in asked_words if w in STEP]
    if len(named) == 2:
        x = re.search(r"\bis the (\w+)", asked)
        if x:
            y, = set(named) - {x.group(1)}
            return frozenset(order), ("where", x.group(1), y)
        x = re.search(r"\bthe (\w+) from the (\w+)", asked) or re.search(r"\bthe (\w+) compared to the (\w+)", asked)
        if x:
            return frozenset(order), ("where", x.group(1), x.group(2))
        # remaining forms: "seen from the y, where is the x?" and "on which side of the y is the x?"
        x = re.search(r"\bthe (\w+)\?*$", asked.strip())
        y = re.search(r"from the (\w+)|of the (\w+)|at the (\w+)|with the (\w+) as the centre", asked)
        if x and y:
            other, = {g for g in y.groups() if g}
            return frozenset(order), ("where", x.group(1), other)
        raise ValueError(f"cannot read the ask of {text!r}")
    if len(named) == 1 and sides:
        return frozenset(order), ("of", sides[0], named[0])
    if not named and len(sides) == 1:
        return frozenset(order), ("on", sides[0])
    raise ValueError(f"cannot read the ask of {text!r}")


def recipe_key(text, objects):
    """A hashable key for the recipe of one item: facts and ask, mirrored forms folded together."""
    order, ask = read_question(text, objects)
    return _recipe_key_from_parts(order, ask)


def _recipe_key_from_parts(order, ask):
    if ask[0] == "where":
        ask = ("where", *sorted(ask[1:]))  # "where is A from C" and "where is C from A" ask one thing
    return frozenset(order), ask


def orientation_of(order):
    """0 if the name-sorted first object of a one-fact scene is the smaller one (left or top), 1 otherwise."""
    (_, a, b), = order
    return 0 if a < b else 1


# Rebuilding pool recipes from the plan's ids, for the pool check. Independent of the generator. A pool key is
# (facts, ask kind, ask side): the reference of an "of" ask follows from the side and the pair, so it is left out.

_ASK_ORDER = (("on", "left"), ("of", "left"), ("on", "right"), ("of", "right"),
              ("on", "top"), ("of", "top"), ("on", "bottom"), ("of", "bottom"))


def _pool_key(order, ask):
    """(facts, ask kind, ask side) with the side in normal form; a "where" ask has no side."""
    order = frozenset((axis, a, b) for axis, a, b in order)  # a is left/top of b, as the reader gives it
    if ask[0] == "where":
        return order, "where", ""
    side = {"above": "top", "below": "bottom"}.get(ask[1], ask[1])
    return order, ask[0], side


# The six direction patterns of a two-step chain, in the generator's order: two straight, four turning.
_DIRECTIONS_2 = (("left", "left"), ("top", "top"), ("left", "right"), ("right", "left"), ("top", "bottom"), ("bottom", "top"))
_STEP = {"left": (0, -1), "right": (0, 1), "top": (1, -1), "bottom": (1, 1)}


def _level_2_pool_keys(a, b, ask_index, orientation=0):
    """The pool keys of one held-out level 2 recipe id (pair, orientation, ask). `ask` is 0 to 7 within the
    orientation: ("on", "left"), ("of", "left"), ("on", "right"), ("of", "right"), then the same for top and
    bottom. Orientation 0 puts the name-sorted first object on the left or top, 1 on the right or bottom."""
    kind, side = _ASK_ORDER[int(ask_index) % 8]
    axis = 0 if side in ("left", "right") else 1
    first, second = sorted((a, b))
    # the fact is (axis, smaller, larger): in orientation 0 the first object is the smaller, else the second
    smaller, larger = (first, second) if int(orientation) == 0 else (second, first)
    return {_pool_key({(axis, smaller, larger)}, (kind, side))}


def _chain_pool_keys(names, order, directions):
    """The pool key of one held-out chain recipe id (triple, order, directions): the facts as the reader gives them."""
    from itertools import permutations
    first, middle, last = (names[p] for p in list(permutations(range(3)))[order])
    d1, d2 = _DIRECTIONS_2[int(directions)]
    facts = set()
    for a, side, b in ((first, d1, middle), (middle, d2, last)):
        axis, sign = _STEP[side]
        facts.add((axis, a, b) if sign < 0 else (axis, b, a))
    return {_pool_key(facts, ("where", ""))}


def _contradiction_keys(pair, axis, objects_list):
    """The recipe keys of a contradiction recipe (pair, axis): both ask orders fold to one, so one key."""
    a, b = (objects_list[int(i)] for i in pair)
    side = ("left", "top")[int(axis)]
    order = {(int(axis), a, b), (int(axis), b, a)}
    return {_pool_key(order, ("where", ""))}


# --- the checker ---


def check_leakage(corpus, strict=True):
    """The leakage report. With `strict`, the first problem raises LeakageError.

    Reads only ids and texts; never trusts a recipe field, because there is none in the format.
    """
    meta, train = corpus.meta, corpus.split("train")
    objects = _object_words(meta)
    objects_list = meta["objects"]
    problems = []
    report = {"split": {}, "problems": problems}

    plan = meta.get("plan", {})
    held_forms = {int(f) for one in plan.get("forms_held_out", {}).values() for f in one}
    held_objects = {int(o) for o in plan.get("objects_held_out", [])}
    held_pairs = {frozenset(int(i) for i in p) for p in plan.get("pairs_held_out", [])}
    held_triples = {frozenset(int(i) for i in t) for t in plan.get("triples_held_out", [])}
    train_forms = set(train.form_id.tolist())
    train_objects = set(int(o) for o in np.unique(train.objects) if o >= 0)
    train_pairs, train_triples, train_recipes = set(), set(), set()
    train_length = 0
    for row, text in enumerate(train.texts):
        ids = [int(o) for o in train.objects[row] if o >= 0]
        train_pairs |= {frozenset(p) for p in itertools.combinations(ids, 2)}
        train_triples |= {frozenset(t) for t in itertools.combinations(ids, 3)}
        order, ask = recipe_key(text, objects)
        train_recipes.add((order, ask))
        train_length = max(train_length, len(order))
    dev = corpus.split("dev")
    dev_recipes = {_pool_key(*read_question(t, objects)) for t in dev.texts}

    # 1. forms: no held-out form in train; every eval_new_wording form is held out
    bad_forms = sorted(held_forms & train_forms)
    if bad_forms:
        problems.append(f"forms: held-out forms {bad_forms} appear in train")
    wording = corpus.split("eval_new_wording")
    bad = sorted(set(wording.form_id.tolist()) & train_forms)
    if bad:
        problems.append(f"forms: eval_new_wording uses forms {bad} that train also uses")
    report["split"]["forms_held_out"] = sorted(held_forms)
    report["split"]["eval_new_wording_forms"] = sorted(set(wording.form_id.tolist()))

    # 2. objects: no held-out object in train; held-out objects only in the two transfer splits
    bad_objects = sorted(held_objects & train_objects)
    if bad_objects:
        problems.append(f"objects: held-out objects {bad_objects} appear in train")
    for name in EVAL_SPLITS:
        split = corpus.split(name)
        used = {int(o) for o in np.unique(split.objects) if o >= 0}
        if used & held_objects and name not in ("eval_new_object", "eval_transfer"):
            problems.append(f"objects: {name} uses held-out objects {sorted(used & held_objects)}")
        if name in ("eval_new_object", "eval_transfer") and not used & held_objects:
            problems.append(f"objects: {name} uses no held-out object, so it tests no transfer")
        report["split"][f"{name}_objects"] = len(used)

    # 3. pairs and triples: none held out is told together in train; the splits that test them use them
    bad_pairs = sorted(sorted(p) for p in held_pairs & train_pairs)
    if bad_pairs:
        problems.append(f"pairs: {len(bad_pairs)} held-out pairs are told together in train, e.g. {bad_pairs[:3]}")
    bad_triples = sorted(sorted(t) for t in held_triples & train_triples)
    if bad_triples:
        problems.append(f"triples: {len(bad_triples)} held-out triples are told together in train, e.g. {bad_triples[:3]}")
    for name, held, sets in (("eval_new_pair", held_pairs, train_pairs), ("eval_new_triple", held_triples, train_triples)):
        split = corpus.split(name)
        told = set()
        for row in range(len(split)):
            ids = [int(o) for o in split.objects[row] if o >= 0]
            told |= {frozenset(p) for p in itertools.combinations(ids, 2 if name == "eval_new_pair" else 3)}
        if not told & held:
            problems.append(f"{name}: none of its items uses a held-out {'pair' if name.endswith('pair') else 'triple'}")
        report["split"][f"{name}_held_used"] = len(told & held)

    # 4. recipes: no full recipe of an eval split's text items is a train recipe. eval_new_wording repeats
    #    training recipes on purpose. Picture items are under rule 7: their input is the picture, their text is
    #    the bare ask, so a recipe train told as text does not give their answer away.
    for name in EVAL_SPLITS:
        if name == "eval_new_wording":
            continue
        split = corpus.split(name)
        overlap, keys, n = 0, set(), 0
        for row in range(len(split)):
            if split.input_kind[row] == 1:
                continue
            text = split.texts[row]
            try:
                key = recipe_key(text, objects)
            except ValueError as problem:
                problems.append(f"{name}: unreadable item: {problem}")
                continue
            overlap += key in train_recipes
            keys.add(key)
            n += 1
        report["split"][f"{name}_recipes_in_train"] = overlap
        report["split"][f"{name}_unique_recipes"] = len(keys)
        if overlap:
            problems.append(f"recipes: {overlap} items of {name} have a recipe that train also has")
        if n and len(keys) != n:
            problems.append(f"recipes: {name} has {n} text items but {len(keys)} recipes")
    dev_text = [dev.texts[r] for r in dev.text_rows()] + [dev.texts[r] for r in dev.rows(label_kind=1)] + [dev.texts[r] for r in dev.rows(label_kind=2)]
    dev_keys = [recipe_key(t, objects) for t in dev_text]
    dev_overlap = sum(k in train_recipes for k in dev_keys)
    report["split"]["dev_recipes_in_train"] = dev_overlap
    if dev_overlap:
        problems.append(f"recipes: {dev_overlap} text items of dev have a recipe that train also has")

    # 5. lengths: train has chains of at most two facts; eval_longer_chains has longer ones
    if train_length > 2:
        problems.append(f"lengths: train has a chain of {train_length} facts; the plan says at most 2")
    longer = corpus.split("eval_longer_chains")
    lengths = set()
    for text in longer.texts:
        lengths.add(len(recipe_key(text, objects)[0]))
    if min(lengths) <= train_length:
        problems.append(f"lengths: eval_longer_chains has chains of {min(lengths)} facts, train has {train_length}")
    report["split"]["train_longest"] = train_length
    report["split"]["longer_chain_lengths"] = sorted(lengths)

    # 6. pictures: input_kind 1 only in eval_pictures and in a share of train and dev; every picture item of
    #    eval_pictures is one; the caption never holds the answer word; a picture recipe is in one split only.
    picture_keys = {}
    for name in SPLITS:
        split = corpus.split(name)
        n_pic = int(split.input_kind.sum())
        if n_pic and name not in ("eval_pictures", "train", "dev"):
            problems.append(f"pictures: {name} has {n_pic} picture inputs")
        if name in ("train", "dev") and n_pic:
            share = n_pic / max(1, int((split.label_kind == 0).sum()))
            report["split"][f"{name}_picture_share_of_answerable"] = round(share, 3)
        picture_keys[name] = set()
        for row in split.picture_rows():
            answer = corpus.answers[int(split.answer_id[row])]
            if answer != CANNOT_TELL and re.search(rf"\b{re.escape(answer)}\b", split.texts[row]):
                problems.append(f"pictures: {name} caption {split.texts[row]!r} contains the answer word")
            if split.picture_orientation is None:
                problems.append(f"pictures: {name}.npz has no picture_orientation, so a picture recipe cannot be checked")
                continue
            try:
                _, ask = read_question(split.texts[row], objects)  # the bare caption: the ask only
            except ValueError as problem:
                problems.append(f"pictures: unreadable caption in {name}: {problem}")
                continue
            picture_keys[name].add(split.picture_recipe_key(row, objects_list, ask, answer))
    pictures = corpus.split("eval_pictures")
    if int(pictures.input_kind.sum()) != len(pictures):
        problems.append(f"pictures: eval_pictures has {int(pictures.input_kind.sum())} picture inputs of {len(pictures)}")
    if len(picture_keys["eval_pictures"]) != len(pictures):
        problems.append("pictures: eval_pictures repeats a picture recipe")
    for a, b in (("train", "eval_pictures"), ("dev", "eval_pictures"), ("train", "dev")):
        both = picture_keys[a] & picture_keys[b]
        if both:
            problems.append(f"pictures: {len(both)} picture recipes are in both {a} and {b}")
    side_asks = sum(corpus.answers[int(pictures.answer_id[r])] in ("left", "right", "top", "bottom")
                    for r in pictures.picture_rows())
    report["split"]["eval_pictures_side_asks"] = int(side_asks)
    if not 0 < side_asks < len(pictures):
        problems.append(f"pictures: eval_pictures has {side_asks} side asks of {len(pictures)}; it needs side and object asks")
    report["split"]["eval_pictures_caption_leaks"] = sum(
        1 for row in pictures.picture_rows()
        if corpus.answers[int(pictures.answer_id[row])] != CANNOT_TELL
        and re.search(rf"\b{re.escape(corpus.answers[int(pictures.answer_id[row])])}\b", pictures.texts[row]))

    # 7. vocab: every word of train is in the vocabulary, and every object name is (M4R, change 2): a held-out
    #    object is never the unk token. The words of a held-out form may be unk, as a core will see them.
    unk = corpus.meta["tokens"].index("<unk>")
    train_words = {w for text in train.texts for w in split_words(text)}
    missing = sorted(train_words - set(corpus.vocab))
    if missing:
        problems.append(f"vocab: {len(missing)} training words are not in vocab.json, e.g. {missing[:5]}")
    missing_names = sorted(objects - set(corpus.vocab))
    if missing_names:
        problems.append(f"vocab: {len(missing_names)} object names are not in vocab.json: {missing_names}")
    report["split"]["train_words"] = len(train_words)
    report["split"]["eval_unk_tokens"] = {name: int((corpus.split(name).tokens == unk).sum()) for name in EVAL_SPLITS}
    report["split"]["unk_tokens_of_object_names"] = {
        name: int(sum(1 for row in range(len(corpus.split(name))) for o in corpus.split(name).objects[row] if o >= 0
                      and objects_list[int(o)] not in corpus.vocab)) for name in EVAL_SPLITS}

    # 8. recipe pools: the plan's held-out level 2 and chain recipes are never told in train; eval_known's
    #    answerable items come from the eval half and dev's pool items from the dev half only (M4R, change 7),
    #    so tuning on dev never sees an eval_known recipe. The recipes are rebuilt from the plan's ids here, so
    #    the check does not trust a field and shares no code with the generator.
    pool_eval, pool_dev = set(), set()
    for p, o, a in plan.get("level_2_recipes_eval", []):
        pool_eval |= _level_2_pool_keys(objects_list[int(p[0])], objects_list[int(p[1])], a, o)
    for t, o, d in plan.get("chain_recipes_eval", []):
        pool_eval |= _chain_pool_keys([objects_list[int(i)] for i in t], int(o), int(d))
    for p, o, a in plan.get("level_2_recipes_dev", []):
        pool_dev |= _level_2_pool_keys(objects_list[int(p[0])], objects_list[int(p[1])], a, o)
    for t, o, d in plan.get("chain_recipes_dev", []):
        pool_dev |= _chain_pool_keys([objects_list[int(i)] for i in t], int(o), int(d))
    pool = pool_eval | pool_dev
    report["split"]["pool_recipes"] = {"eval": len(pool_eval), "dev": len(pool_dev)}
    if pool:
        train_pool = {_pool_key(*read_question(text, objects)) for text in train.texts} & pool
        if train_pool:
            problems.append(f"pools: {len(train_pool)} held-out pool recipes are told in train")
        known = corpus.split("eval_known")
        from_eval, n_known = 0, 0
        for row in range(len(known)):
            if known.input_kind[row] == 1:
                continue
            key = _pool_key(*read_question(known.texts[row], objects))
            n_known += 1
            from_eval += key in pool_eval
        report["split"]["eval_known_from_eval_pool"] = f"{from_eval}/{n_known}"
        if from_eval != n_known:
            problems.append(f"pools: eval_known has {n_known - from_eval} items outside the eval half of the pools")
        dev_in_eval = sum(k in pool_eval for k in dev_recipes)
        report["split"]["dev_items_in_eval_pool"] = dev_in_eval
        if dev_in_eval:
            problems.append(f"pools: {dev_in_eval} dev items use an eval_known recipe")
        dev_pool_items = sum(k in pool_dev for k in dev_recipes)
        report["split"]["dev_items_from_dev_pool"] = dev_pool_items
        if dev_pool_items == 0:
            problems.append("pools: dev uses none of the dev half of the pools")

    # 9. orientations (M4R, change 1): at level 2, both objects take both places, in every split with level 2
    #    text items, and in the pictures. A reader of the names' order alone is at chance when the share is
    #    near a half. Checked on items read back from the text, and on the pictures by their ask.
    for name in SPLITS:
        split = corpus.split(name)
        counts = {0: 0, 1: 0}
        for row in range(len(split)):
            if split.input_kind[row] == 1:
                if split.picture_orientation is not None:  # the picture's orientation is stored, not readable
                    counts[int(split.picture_orientation[row])] += 1
                continue
            order, ask = read_question(split.texts[row], objects)
            if len(order) == 1:
                counts[orientation_of(order)] += 1
        n = counts[0] + counts[1]
        if n:
            share = counts[0] / n
            report["split"][f"{name}_orientation_0_share"] = round(share, 3)
            if not 0.3 <= share <= 0.7:
                problems.append(f"orientations: {name} has the name-sorted first object on the left or top in "
                                f"{share:.0%} of {n} level 2 items; one orientation gives the answer away")

    # 9b. the G6 sub-cell (M4R, change 8): eval_longer_chains has chains in training and in held-out forms
    n_held = sum(int(f) in held_forms for f in longer.form_id)
    report["split"]["longer_chains_in_held_out_forms"] = int(n_held)
    if not 0 < n_held < len(longer):
        problems.append(f"longer chains: {n_held} of {len(longer)} in held-out forms; the plan has both")

    # 10. labels (M4R, change 4): no label phrase anywhere; the label is the solver's word. And a one-fact
    #     "where" item exists in train, so the number of facts alone does not mean "cannot tell".
    for name in SPLITS:
        split = corpus.split(name)
        hits = sum(1 for text in split.texts for phrase in LABEL_PHRASES if phrase in text)
        if hits:
            problems.append(f"labels: {name} has {hits} items with a label phrase")
    one_fact_where = sum(1 for text in train.texts if len(read_question(text, objects)[0]) == 1
                         and read_question(text, objects)[1][0] == "where")
    report["split"]["train_one_fact_where"] = one_fact_where
    if one_fact_where == 0:
        problems.append("labels: train has no answerable one-fact 'where' item, so the fact count alone says 'cannot tell'")

    # 11. contradictions (M4R, change 6): the recipes reserved for eval_missing are told in no other split, and
    #     dev's contradictions are not train's; eval_missing holds both label kinds.
    reserved = set()
    for p, ax in plan.get("contradictions_eval_missing", []):
        reserved |= _contradiction_keys(p, ax, objects_list)
    dev_contr = set()
    for p, ax in plan.get("contradictions_dev", []):
        dev_contr |= _contradiction_keys(p, ax, objects_list)
    if reserved:
        told = {_pool_key(*read_question(t, objects)) for t in train.texts} & reserved
        told_dev = dev_recipes & reserved
        if told or told_dev:
            problems.append(f"contradictions: {len(told)} train and {len(told_dev)} dev items tell a reserved recipe")
        if dev_contr & {_pool_key(*read_question(t, objects)) for t in train.texts}:
            problems.append("contradictions: a dev contradiction recipe is told in train")
    missing = corpus.split("eval_missing")
    labels = set(missing.label_kind.tolist())
    report["split"]["eval_missing_labels"] = sorted(labels)
    counts = {k: int((missing.label_kind == k).sum()) for k in (1, 2)}
    report["split"]["eval_missing_label_counts"] = counts
    if "eval_missing_contradictions" in plan and counts[2] != plan["eval_missing_contradictions"]:
        problems.append(f"contradictions: eval_missing has {counts[2]} contradiction items, the plan says {plan['eval_missing_contradictions']}")
    if labels != {1, 2}:
        problems.append(f"contradictions: eval_missing has label kinds {sorted(labels)}, the plan says 1 and 2")

    # 12. the G6 cell in dev (M4R, change 8): dev asks two-fact chains in the held-out forms, so a longer chain
    #     in a new sentence form can be watched while tuning. Counted, not forced: the share is the plan's.
    g6 = sum(1 for row in range(len(dev)) if dev.label_kind[row] == 0 and dev.input_kind[row] == 0
             and int(dev.form_id[row]) in held_forms and int(dev.level[row]) == 3)
    report["split"]["dev_held_out_form_chains"] = g6
    if g6 == 0:
        problems.append("dev: no two-fact chain in a held-out form (the G6 cell)")

    report["ok"] = not problems
    if strict and problems:
        raise LeakageError("; ".join(problems))
    return report
