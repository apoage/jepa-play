"""A small archive of answer cards, searched exactly, and a price for wrong answers (idea 08, test 2).

An entry is a text, a vector, a source and a date. Search compares the query with every entry by cosine. No index.
Several entries may hold the same text (duplicates). They support each other, so the gap is measured to the nearest entry
with a *different* text.

Near is not the same as right. `fit_confidence` turns a raw score (similarity or gap) into a stated chance of being right,
using cards kept only for that. Answer only if this chance is above `cost / (1 + cost)`: with +1, 0 and -3 that is 75 %.
"""
from dataclasses import dataclass

import numpy as np

COST = 3.0  # a wrong answer costs this much, a right one brings 1, "dunno" 0
TIE = 1e-6  # float32 cosines closer than this are equal
NOTHING = -1  # row number when there is no entry to find


class Archive:
    def __init__(self, texts=(), vectors=None, sources=(), dates=()):
        self.texts, self.sources, self.dates = list(texts), list(sources), list(dates)
        if not len(self.texts) == len(self.sources) == len(self.dates) == (0 if vectors is None else len(vectors)):
            raise ValueError("every entry needs a text, a vector, a source and a date")
        self.units = None if vectors is None else _unit(vectors)
        self._number_texts()

    def _number_texts(self):
        self.text_id = np.unique(self.texts, return_inverse=True)[1] if self.texts else np.zeros(0, int)

    def __len__(self):
        return len(self.texts)

    def remove(self, text):
        """Drop every entry with this text. Returns how many there were."""
        keep = np.array([one != text for one in self.texts], bool)
        self.texts, self.sources, self.dates = (
            [one for one, k in zip(column, keep) if k] for column in (self.texts, self.sources, self.dates))
        if self.units is not None:
            self.units = self.units[keep]
        self._number_texts()
        return int((~keep).sum())

    def similarities(self, queries):
        """Cosine of every query with every entry, [queries, entries]."""
        queries = _unit(queries)
        return queries @ self.units.T if len(self) else np.zeros((len(queries), 0), np.float32)

    def search(self, queries, allowed=None):
        """Nearest entry of each query. See `nearest`."""
        return nearest(self.similarities(queries), self.text_id, allowed)


def _unit(vectors):
    vectors = np.asarray(vectors, np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("need finite vectors, one per row")
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


@dataclass
class Found:
    row: np.ndarray  # the entry, or NOTHING
    similarity: np.ndarray
    gap: np.ndarray  # similarity minus that of the nearest entry with another text. 0: two texts are equally near


def nearest(similarities, text_id, allowed=None):
    """Best entry per query. `allowed` [queries, entries] hides entries from single queries."""
    n = len(similarities)
    if similarities.shape[1] == 0:
        return Found(np.full(n, NOTHING), np.full(n, -1.0), np.zeros(n))
    scores = np.array(similarities) if allowed is None else np.where(allowed, similarities, -np.inf)
    row, every = scores.argmax(1), np.arange(n)
    best = scores[every, row]
    empty = np.isneginf(best)
    scores[text_id[None, :] == text_id[row][:, None]] = -np.inf
    second = np.maximum(scores.max(1), -1.0)  # no other text: as far away as a cosine can be
    gap = np.where(best - second > TIE, best - second, 0.0)
    return Found(np.where(empty, NOTHING, row), np.where(empty, -1.0, best), np.where(empty, 0.0, gap))


# --- confidence and the fee ---


@dataclass
class Confidence:
    """A rising staircase: raw score -> stated chance of being right."""
    starts: np.ndarray  # lowest raw score of each step
    chances: np.ndarray

    def __call__(self, scores):
        step = np.searchsorted(self.starts, scores, side="right") - 1
        return self.chances[np.maximum(step, 0)]

    def threshold(self, cost=COST):
        """Lowest raw score at which answering pays. Infinite if it never does."""
        pays = self.chances > cost / (1 + cost)
        return float(self.starts[pays][0]) if pays.any() else np.inf


def fit_confidence(scores, right):
    """Isotonic regression: neighbouring steps are merged until the share of right answers rises with the score.

    The threshold of this staircase is also the one with the highest total fee on the cards given here.
    """
    if len(scores) == 0 or len(scores) != len(right):
        raise ValueError("need one outcome per score, and at least one")
    starts, index = np.unique(np.asarray(scores, float), return_inverse=True)
    blocks = []  # [lowest score, number right, number]
    for start, good, count in zip(starts, np.bincount(index, np.asarray(right, float)), np.bincount(index)):
        blocks.append([start, good, count])
        while len(blocks) > 1 and blocks[-2][1] * blocks[-1][2] >= blocks[-1][1] * blocks[-2][2]:
            _, good, count = blocks.pop()
            blocks[-1][1] += good
            blocks[-1][2] += count
    blocks = np.array(blocks)
    return Confidence(blocks[:, 0], blocks[:, 1] / blocks[:, 2])


def fee(answered, right, cost=COST):
    """Points per card: +1 right, 0 dunno, -cost wrong."""
    return np.where(answered, np.where(right, 1.0, -cost), 0.0)
