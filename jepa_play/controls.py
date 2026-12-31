"""Controls for the world corpus: the lazy readers of J08, the readers M4R added, and a script solver.

    controls = lazy_scores(corpus)             # {split: {reader: fraction right}} over the answerable items
    bars = bars(corpus)                        # {split: (the bar, the reader that sets it)}; never the script
    script = script_scores(corpus)             # {split: fraction right} for the solver that reads the text
    table = control_table(corpus)              # one printable table: split x reader, the bar in bold
    cells_table = cell_scores(corpus, "dev")   # the answerable items of a split apart by cell (M4R, change 9)

Every reader sees the question text only (and the corpus's training items, for the fitted ones), never the
answer, never a recipe field. The one exception is `other_object` on a picture, which is told which two objects
are in it (a reader that sees the objects and not their places). The readers:

  chance      one over the number of training answers
  commonest   always the commonest training answer
  word_bag    ridge regression from the question's words, without order, to the answer (fitted on train)
  name_order  "on" and "of": the asked side and the alphabetical order of the two names, facts ignored
              (M4R, change 1). With both orientations drawn it is at chance; with one it scored 100 %.
  other_object  "of": the other named object. "on": one of the two, by a coin (scored 1/2). About 75 % where
              "on" and "of" mix (M4R, change 5).
  known_object  where one named object was never trained: answer the one that was. It takes every object answer
              that eval_new_object can score.
  one_fact    "where": repeat the side of x's own fact
  end_facts   "where": use the facts about x and about y, ignore those between
  fact_count  say "cannot tell" when the text holds two facts, answer "left" when it holds one (M4R, change 4)
  phrases     say "cannot tell" when a label phrase is in the text, else the commonest side (the phrases are gone)
  picture_commonest  pictures: always the commonest training object
  always_abstain     say "cannot tell" to everything
  script      the solver that reads the text (`corpus.read_question` + enumeration): 100 %, never the bar

In the table a reader's score is over the scored items it has an answer for (`corpus.scored_rows`).

**The bar of a split** (M4R, change 5) is `by_ask`: the scored items are grouped by what a reader can see in the
question (picture or text, the ask, the number of facts), each group takes its strongest reader, and the bar is
the fraction right of that combined reader. So it is never below any single reader applied to the whole split.
Left out: `script` always; `end_facts` on two facts and `end_facts` and `one_fact` on one fact, where they are
the task itself. On eval_missing the bar is `always_abstain`. A model is counted in a split only above the bar.
"""
import itertools
import re
from collections import Counter

import numpy as np

from jepa_play import corpus as corpus_module
from jepa_play.core import split_words

CANNOT_TELL = corpus_module.CANNOT_TELL
SIDES = {0: ("left", "right"), 1: ("top", "bottom")}
LABEL_PHRASES = corpus_module.LABEL_PHRASES
READERS = ("chance", "commonest", "picture_commonest", "name_order", "word_bag", "other_object", "known_object", "one_fact", "end_facts",
           "fact_count", "phrases", "always_abstain")


# --- the text solver, as a control ---

def _orders(names, fit):
    for line in itertools.permutations(names):
        place = {n: i for i, n in enumerate(line)}
        if all(place[a] < place[b] for a, b in fit):
            yield line, place


def solve_text(order, ask):
    """The answer from the facts and the ask read out of a question, by enumeration. "cannot tell" if undecidable."""
    names = sorted({n for _, a, b in order for n in (a, b)})
    if ask[0] == "where":
        axes = {ax for ax, _, _ in order}
        if not names or len(axes) != 1:
            return CANNOT_TELL
        axis, = axes
        names = sorted(set(names) | {ask[1], ask[2]})
        fit = [(a, b) for ax, a, b in order if ax == axis]
        seen = set()
        for line, place in _orders(names, fit):
            seen.add(SIDES[axis][0] if place[ask[1]] < place[ask[2]] else SIDES[axis][1])
        return seen.pop() if len(seen) == 1 else CANNOT_TELL
    axis, sign = corpus_module.STEP[ask[1]]
    fit = [(a, b) for ax, a, b in order if ax == axis]
    seen = set()
    if ask[0] == "on":
        for line, place in _orders(names, fit):
            seen.add(min(line, key=place.get) if sign < 0 else max(line, key=place.get))
    else:
        names = sorted(set(names) | {ask[2]})
        for line, place in _orders(names, fit):
            others = [n for n in line if n != ask[2]]
            near = min(others, key=place.get) if sign < 0 else max(others, key=place.get)
            seen.add(near if (place[near] < place[ask[2]]) == (sign < 0) else CANNOT_TELL)
    return seen.pop() if len(seen) == 1 else CANNOT_TELL


def script_scores(corpus):
    """{split: fraction right} of the text solver over the answerable text items. Picture inputs are skipped."""
    objects = set(corpus.meta["objects"])
    out = {}
    for name, split in corpus.splits.items():
        right, n = 0, 0
        for row in split.text_rows():
            order, ask = corpus_module.read_question(split.texts[row], objects)
            right += solve_text(order, ask) == corpus.answers[int(split.answer_id[row])]
            n += 1
        out[name] = right / n if n else None
    return out


# --- lazy readers ---


def _bag(text):
    return Counter(re.findall(r"[a-z]+", text))


def _bag_features(texts, vocabulary):
    column = {word: i for i, word in enumerate(vocabulary)}
    features = np.zeros((len(texts), 2 * len(column) + 1))
    features[:, -1] = 1
    for row, text in enumerate(texts):
        for word, count in _bag(text).items():
            if word in column:
                features[row, column[word]] = 1
                features[row, len(column) + column[word]] = count > 1
    return features


def _partial_readers(order, ask):
    """Chains: the side of x's own fact, and the side from the facts about x and y only."""
    x, y = ask[1], ask[2]
    x_side = ["left" if a == x else "right" for ax, a, b in order if x in (a, b) and ax == 0]
    x_side_top = ["top" if a == x else "bottom" for ax, a, b in order if x in (a, b) and ax == 1]
    own = (x_side or x_side_top)
    own = own[0] if len(own) == 1 else CANNOT_TELL
    ends = {"left" if (a == x or b == y) else "right" for ax, a, b in order if ax == 0 and {x, y} & {a, b}}
    ends |= {"top" if (a == x or b == y) else "bottom" for ax, a, b in order if ax == 1 and {x, y} & {a, b}}
    return own, (ends.pop() if len(ends) == 1 else CANNOT_TELL)


def name_order_answer(order, ask):
    """"on" and "of", facts ignored: on a left or top ask the name-sorted first object, else the second (M4R,
    change 1: with one orientation this scored 100 %). No answer (None) on other asks."""
    names = sorted({n for _, a, b in order for n in (a, b)} | ({ask[2]} if ask[0] == "of" else set()))
    if ask[0] not in ("on", "of") or len(names) != 2:
        return None
    return names[0] if corpus_module.STEP[ask[1]][1] < 0 else names[1]  # "above" reads as "top"


def other_object_answer(ask, names):
    """The candidates of the reader that names the other object (M4R, change 5): on "of", the named object that is
    not the reference; on "on", either of the two (a coin, scored 1/len). None where it has no answer."""
    if ask[0] == "of":
        others = sorted(set(names) - {ask[2]})
    elif ask[0] == "on":
        others = sorted(set(names))
    else:
        return None
    return others or None


def _item_hits(corpus, name):
    """Per scored row of a split: (keys, {reader: hits}); a hit is 0 to 1, NaN where the reader has no answer.
    A key is what a reader can see in the question: (picture, ask, number of facts)."""
    train = corpus.split("train")
    answers = corpus.answers
    train_rows = np.flatnonzero(train.label_kind == 0)
    train_texts = [train.texts[i] for i in train_rows]
    train_answers = [answers[int(train.answer_id[i])] for i in train_rows]
    objects = set(corpus.meta["objects"])
    commonest = Counter(train_answers).most_common(1)[0][0]
    common_object = Counter(a for a in train_answers if a in objects).most_common(1)[0][0]
    common_side = Counter(a for a in train_answers if a not in objects and a != CANNOT_TELL).most_common(1)[0][0]
    vocabulary = sorted(set().union(*(_bag(t) for t in train_texts)))
    x = _bag_features(train_texts, vocabulary)
    labels = sorted(set(train_answers))
    y = np.array([[a == n for n in labels] for a in train_answers], float)
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)

    split = corpus.split(name)
    held = {corpus.meta["objects"][int(i)] for i in corpus.meta["plan"]["objects_held_out"]}
    rows = corpus_module.scored_rows(corpus, name)
    guesses = (_bag_features([split.texts[i] for i in rows], vocabulary) @ weights).argmax(1)
    keys, hits = [], {r: np.full(len(rows), np.nan) for r in READERS}
    for n, row in enumerate(rows):
        text, target = split.texts[row], answers[int(split.answer_id[row])]
        order, ask = corpus_module.read_question(text, objects)
        picture = int(split.input_kind[row]) == 1
        keys.append((picture, ask[0], len(order)))
        hits["chance"][n] = 1 / len(labels)
        hits["commonest"][n] = commonest == target
        hits["word_bag"][n] = labels[guesses[n]] == target
        hits["always_abstain"][n] = target == CANNOT_TELL
        hits["phrases"][n] = (CANNOT_TELL if any(p in text for p in LABEL_PHRASES) else common_side) == target
        if picture:
            hits["picture_commonest"][n] = common_object == target
            names = [corpus.meta["objects"][int(o)] for o in split.objects[row] if o >= 0]
        else:
            hits["fact_count"][n] = (CANNOT_TELL if len(order) == 2 else "left") == target
            names = [n_ for _, a, b in order for n_ in (a, b)]
            guess = name_order_answer(order, ask)
            if guess is not None:
                hits["name_order"][n] = guess == target
        if held & set(names) and ask[0] != "where":
            familiar = set(names) - held
            if familiar:
                hits["known_object"][n] = (target in familiar) / len(familiar)
        candidates = other_object_answer(ask, names)
        if candidates:
            hits["other_object"][n] = (target in candidates) / len(candidates)
        if ask[0] == "where" and not picture:
            own, ends = _partial_readers(order, ask)
            hits["one_fact"][n] = own == target
            hits["end_facts"][n] = ends == target
    return rows, keys, hits


def _mean(values):
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) else None


def _bar(keys, hits, mask):
    """The combined reader over the rows of `mask`: the strongest allowed reader of every question kind."""
    total, n = 0.0, 0
    for key in sorted(set(keys)):
        rows = np.flatnonzero(mask & np.array([k == key for k in keys]))
        if not len(rows):
            continue
        picture, ask, facts = key
        out = {"script"}
        if ask == "where" and not picture:
            out |= {1: {"one_fact", "end_facts"}, 2: {"end_facts"}}.get(facts, set())
        total += max(float(np.nan_to_num(v[rows]).sum()) for r, v in hits.items() if r not in out)
        n += len(rows)
    return total / n


def lazy_scores(corpus):
    """{split: {reader: fraction right, "by_ask": the combined reader}}. eval_missing: always_abstain only."""
    out = {}
    for name in corpus.splits:
        rows, keys, hits = _item_hits(corpus, name)
        if name == "eval_missing":
            out[name] = {"always_abstain": _mean(hits["always_abstain"])}
            continue
        scores = {r: _mean(v) for r, v in hits.items()}
        out[name] = {r: s for r, s in scores.items() if s is not None}
        out[name]["by_ask"] = _bar(keys, hits, np.ones(len(rows), bool))
    return out


# --- the bar (M4R, change 5) and the tables (M4R, change 9) ---

def bars(corpus, lazy=None):
    """{split: (bar, reader)}: the combined reader `by_ask`, and `always_abstain` on eval_missing."""
    lazy = lazy_scores(corpus) if lazy is None else lazy
    return {name: (s["always_abstain"], "always_abstain") if name == "eval_missing" else (s["by_ask"], "by_ask")
            for name, s in lazy.items()}


def control_table(corpus, lazy=None, splits=None):
    """Rows of (split, {reader: score}, bar, bar_reader), in SPLITS order; `splits` limits them."""
    lazy = lazy_scores(corpus) if lazy is None else lazy
    the_bars = bars(corpus, lazy)
    return [(name, lazy[name], *the_bars[name]) for name in corpus_module.SPLITS
            if name in lazy and (splits is None or name in splits)]


def format_table(rows):
    """The control table as the markdown the plan note prints."""
    readers = [r for r in READERS]
    lines = ["| Split | " + " | ".join(readers) + " | **bar** |", "|---|" + "---|" * (len(readers) + 1)]
    for name, scores, bar, _ in rows:
        cells = [f"{scores[r]:.3f}" if r in scores else "" for r in readers]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | **{bar:.3f}** |")
    return "\n".join(lines)


def cell_scores(corpus, name):
    """The scored items of a split apart by cell (`corpus.cells`): {cell: {reader: score, "bar": x, "n": n}}."""
    rows, keys, hits = _item_hits(corpus, name)
    out = {}
    for cell, members in corpus_module.cells(corpus, name).items():
        mask = np.isin(rows, members)
        scores = {r: _mean(v[mask]) for r, v in hits.items()}
        out[cell] = {r: s for r, s in scores.items() if s is not None}
        out[cell]["bar"] = _bar(keys, hits, mask)
        out[cell]["n"] = int(mask.sum())
    return out
