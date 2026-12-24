"""Small action-conditioned predictor for navigating typed facts.

The encoder is fixed. Each action predicts the next *kind* of entity.
Planning uses no entity names. Execution uses an indexed, replaceable
memory. Unknown and contradictory edges stop execution.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import unicodedata

import jax.numpy as jnp
import numpy as np

COUNTRY, CAPITAL, ADJECTIVE, MISSING = range(4)
ROLES = ("country", "capital", "adjective", "unknown")
ACTIONS = ("capital_of", "country_of_capital", "adjective_of", "country_of_adjective")


def key(word):
    # Accent folding is explicit, never fuzzy matching or alias replacement.
    text = unicodedata.normalize("NFD", word.strip().casefold())
    return "".join(c for c in text if not unicodedata.combining(c))


class Memory:
    def __init__(self, facts=()):
        self.index = defaultdict(dict)
        for country, capital, adj in facts:
            for a, value in ((0, capital), (2, adj)):
                if not country or not value:
                    continue
                self.index[a, key(country)][key(value)] = value
                self.index[a+1, key(value)][key(country)] = country

    def lookup(self, action, entity):
        hits = self.index.get((action, key(entity)), {})
        return next(iter(hits.values())) if len(hits) == 1 else None

    def follow(self, start, plan):
        trace = [start]
        for action in plan:
            value = self.lookup(action, trace[-1])
            trace.append(value)
            if value is None:
                break
        return trace


def observations(facts):
    """Infer transition examples from successful and unsuccessful one-hop reads."""
    mem = Memory(facts)
    labels = {}
    for triple in facts:
        for i, word in enumerate(triple):
            if key(word) in labels and labels[key(word)] != i:
                raise ValueError("ambiguous training entity")
            labels[key(word)] = i
    samples = set()
    for word, role in labels.items():
        for action in range(len(ACTIONS)):
            y = mem.lookup(action, word)
            samples.add((role, action, MISSING if y is None else labels[key(y)]))
    samples.update((MISSING, a, MISSING) for a in range(len(ACTIONS)))
    return sorted(samples)


@dataclass
class Navigator:
    codes: np.ndarray
    maps: np.ndarray

    def predict(self, start_role, plan):
        z = self.codes[start_role]
        for action in plan:
            z = z @ self.maps[action]
        return z

    def plan(self, start_role, goal_role, depth=2):
        """Shortest plan whose final latent is within 0.1 of the goal code."""
        if start_role == MISSING or goal_role == MISSING:
            return None
        for n in range(depth+1):
            for seq in product(range(len(self.maps)), repeat=n):
                if np.linalg.norm(self.predict(start_role, seq)-self.codes[goal_role]) < 0.1:
                    return seq
        return None

    def query(self, memory, entity, source, goal, depth=2):
        plan = self.plan(source, goal, depth)
        return None if plan is None else memory.follow(entity, plan)[-1]


def fit(facts, seed=14, width=16, ridge=1e-4):
    """Fit one linear predictor per action from single-edge examples only."""
    samples = observations(facts)
    codes = np.random.default_rng(seed).standard_normal((len(ROLES), width)).astype(np.float32)
    codes /= np.linalg.norm(codes, axis=1, keepdims=True)
    maps = []
    for action in range(len(ACTIONS)):
        pairs = [(r, t) for r, a, t in samples if a == action]
        if len(pairs) != len(ROLES) or len({r for r, _ in pairs}) != len(ROLES):
            raise ValueError("training requires one outcome per role and action")
        src, dst = zip(*pairs)
        x, y = jnp.asarray(codes[list(src)]), jnp.asarray(codes[list(dst)])
        maps.append(x.T @ jnp.linalg.solve(x @ x.T + ridge*jnp.eye(len(x)), y))
    return Navigator(codes, np.stack(maps))


def name_code(word, width=256):
    """Fixed random sign features for exact names, independent of training labels."""
    import hashlib

    digest = hashlib.shake_256(key(word).encode()).digest((width+7)//8)
    bits = np.unpackbits(np.frombuffer(digest, dtype=np.uint8))[:width]
    return (2*bits.astype(np.float32)-1) / np.float32(np.sqrt(width))


@dataclass
class Familiar:
    """Associative weights for seen names. The decoder vocabulary contains no edges."""
    weights: np.ndarray
    words: list
    vectors: np.ndarray
    threshold: float = .75

    def lookup(self, action, entity):
        z = name_code(entity, self.weights.shape[1]) @ self.weights[action]
        scores = self.vectors @ z
        hits = np.flatnonzero(scores >= self.threshold)
        return self.words[hits[0]] if len(hits) == 1 else None


@dataclass
class Combined:
    familiar: Familiar
    external: Memory | None = None

    def follow(self, start, plan):
        trace = [start]
        for action in plan:
            value = self.familiar.lookup(action, trace[-1])
            if value is None and self.external is not None:
                value = self.external.lookup(action, trace[-1])
            trace.append(value)
            if value is None:
                break
        return trace


def fit_familiar(triples, width=256, ridge=1e-4):
    words = sorted({word for triple in triples for word in triple})
    vectors = np.stack([name_code(w, width) for w in words])
    mem = Memory(triples)
    targets = np.stack([[name_code(value, width) if (value := mem.lookup(a, w)) else np.zeros(width, np.float32)
                         for w in words] for a in range(len(ACTIONS))])
    x = jnp.asarray(vectors)
    inverse = jnp.linalg.solve(x @ x.T + ridge*jnp.eye(len(x)), x)
    return Familiar(np.asarray(inverse.T @ jnp.asarray(targets)), words, vectors)
