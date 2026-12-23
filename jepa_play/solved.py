"""The solved toddler (idea 08, test 1): copy the teacher's map with a few matrix solves. No gradient descent.

    question text -> cheap features -> k PCA numbers of the teacher's question vector -> answer vector
                     [ encoder: ridge ]                       [ predictor: ridge ]

Two ways through the same fitted model:
  step     the teacher's own question vector -> PCA -> predictor. Asks: is the step from question to answer linear?
  toddler  cheap features -> encoder -> predictor. The whole toddler, no teacher needed for a new question.

`fit` takes only training and tuning rows, so nothing can be learned from test rows.
Arrays go in and come out as numpy. The solving is jnp.linalg in float64.
"""
import re
from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np

# Ridge penalties to try, as multiples of the average squared length of a centred training row.
PENALTIES = 10.0 ** np.arange(-8, 1)
WINDOW = 5  # an ordered word pair may span this many words: enough for "star was put on the left"
LEAST_TEXTS = 10  # a word or pair must appear in this many training texts
TIE = 1e-9
CHUNK = 4096


# --- cheap features ---


def _tokens(text):
    """Words, and ordered pairs of nearby words. "a left of b" and "b left of a" have the same words, not the same pairs."""
    words = re.findall(r"[a-z]+", text)
    return {(word,) for word in words} | {
        (words[i], words[j]) for i in range(len(words)) for j in range(i + 1, min(len(words), i + WINDOW + 1))
    }


def make_vocabulary(train_texts, least_texts=LEAST_TEXTS):
    counts = Counter()
    for text in train_texts:
        counts.update(_tokens(text))
    return sorted(token for token, count in counts.items() if count >= least_texts)


def cheap_features(texts, vocabulary):
    """1 where a word or ordered pair of the vocabulary is in the text, else 0. Shape [texts, vocabulary]."""
    column = {token: i for i, token in enumerate(vocabulary)}
    features = np.zeros((len(texts), len(vocabulary)), np.uint8)
    for row, text in enumerate(texts):
        features[row, [column[token] for token in _tokens(text) if token in column]] = 1
    return features


# --- matrix solves ---


def moments(x, y, weights):
    """Weighted means and centred products: all that ridge needs to know about the training rows."""
    weights = np.asarray(weights, float) / np.sum(weights)
    with jax.enable_x64(True):
        xx, xy, mean_x, mean_y = 0.0, 0.0, 0.0, 0.0
        for start in range(0, len(x), CHUNK):
            rows = slice(start, start + CHUNK)
            part_x, part_y = jnp.asarray(x[rows], float), jnp.asarray(y[rows], float)
            weighted = part_x * weights[rows, None]
            xx, xy = xx + weighted.T @ part_x, xy + weighted.T @ part_y
            mean_x, mean_y = mean_x + weighted.sum(0), mean_y + weights[rows] @ part_y
        return {
            "xx": np.asarray(xx - jnp.outer(mean_x, mean_x)), "xy": np.asarray(xy - jnp.outer(mean_x, mean_y)),
            "mean_x": np.asarray(mean_x), "mean_y": np.asarray(mean_y),
        }


def ridge(m, penalty):
    """Closed-form ridge with a free intercept."""
    with jax.enable_x64(True):
        scale = max(np.trace(m["xx"]), np.finfo(float).tiny)
        factor = jax.scipy.linalg.cho_factor(jnp.asarray(m["xx"]) + penalty * scale * jnp.eye(len(m["xx"])))
        slope = np.asarray(jax.scipy.linalg.cho_solve(factor, jnp.asarray(m["xy"])))
    if not np.isfinite(slope).all():
        raise RuntimeError(f"ridge with penalty {penalty} has no finite answer")
    return {"mean_x": m["mean_x"], "slope": slope, "mean_y": m["mean_y"]}


def apply(linear, x):
    parts = [(x[i : i + CHUNK] - linear["mean_x"]) @ linear["slope"] for i in range(0, len(x), CHUNK)]
    return np.concatenate(parts) + linear["mean_y"]


def pca(x, weights):
    """Weighted mean and all principal directions, largest first, as columns."""
    m = moments(x, np.zeros((len(x), 1)), weights)
    with jax.enable_x64(True):
        values, vectors = jnp.linalg.eigh(jnp.asarray(m["xx"]))
    return m["mean_x"], np.asarray(vectors)[:, ::-1], np.asarray(values)[::-1]


def equal_levels(levels):
    """Row weights that give every level the same total. Else the 21 cards of level 1 would hardly count."""
    names, index, counts = np.unique(levels, return_inverse=True, return_counts=True)
    return 1 / counts[index] / len(names)


def _errors(guess, right, weights):
    """Weighted squared error of each output column."""
    return np.asarray(weights) @ (guess - right) ** 2


# --- the toddler ---


def average_cards(vectors, card_ids):
    """Mean vector per card. Returns (sorted card ids, means)."""
    cards, index = np.unique(card_ids, return_inverse=True)
    sums = np.zeros((len(cards), vectors.shape[1]))
    np.add.at(sums, index, vectors)
    return cards, sums / np.bincount(index)[:, None]


def fit(train, tune, sizes=(16, 64, 256)):
    """`train` and `tune` are dicts with one row per question text:
      features [n, f], teacher [n, d]   the question, seen by the toddler and by the teacher
      card [n], level [n]
      answer [n, a]                     the teacher's vector of the right answer
    Teacher vectors are averaged over the wordings of a card first. A tune card that is also a train card (level 1, other
    wordings) keeps the average of its train wordings as target. Every penalty is chosen on `tune` alone.
    Returns {k: model}. All models share one PCA.
    """
    cards, question = average_cards(train["teacher"], train["card"])
    first = np.unique(train["card"], return_index=True)[1]
    card_weights = equal_levels(train["level"][first])
    mean, directions, spectrum = pca(question, card_weights)
    coordinates = (question - mean) @ directions

    # Encoder targets: the coordinates of the card's average, for train and tune texts.
    tune_cards, tune_question = average_cards(tune["teacher"], tune["card"])
    target = {card: row for card, row in zip(tune_cards, (tune_question - mean) @ directions)}
    target.update(zip(cards, coordinates))
    train_target = np.stack([target[card] for card in train["card"]])
    tune_target = np.stack([target[card] for card in tune["card"]])
    tune_weights = equal_levels(tune["level"])

    products = moments(train["features"], train_target, equal_levels(train["level"]))
    encoders = [ridge(products, penalty) for penalty in PENALTIES]
    encoder_errors = np.stack([_errors(apply(e, tune["features"]), tune_target, tune_weights) for e in encoders])

    tune_coordinates = (tune["teacher"] - mean) @ directions
    models = {}
    for k in sizes:
        best = int(encoder_errors[:, :k].sum(1).argmin())
        chosen = encoders[best]
        encoder = {"mean_x": chosen["mean_x"], "slope": chosen["slope"][:, :k], "mean_y": chosen["mean_y"][:k]}
        predictor, penalty = fit_predictor(
            coordinates[:, :k], train["answer"][first], card_weights, tune_coordinates[:, :k], tune["answer"], tune_weights
        )
        models[k] = {
            "mean": mean, "directions": directions[:, :k], "encoder": encoder, "predictor": predictor,
            "encoder_penalty": float(PENALTIES[best]), "predictor_penalty": penalty,
            "kept_variance": float(spectrum[:k].sum() / spectrum.sum()),
        }
    return models


def fit_predictor(coordinates, answers, weights, tune_coordinates, tune_answers, tune_weights):
    """Ridge from question coordinates to answer vectors. Returns (map, chosen penalty)."""
    products = moments(coordinates, answers, weights)
    tried = [ridge(products, penalty) for penalty in PENALTIES]
    errors = [_errors(apply(one, tune_coordinates), tune_answers, tune_weights).sum() for one in tried]
    best = int(np.argmin(errors))
    return tried[best], float(PENALTIES[best])


def encode_teacher(model, teacher_vectors):
    return (teacher_vectors - model["mean"]) @ model["directions"]


def encode_cheap(model, features):
    return apply(model["encoder"], features)


def predict(model, coordinates):
    """Question coordinates, from either encoder -> answer vector."""
    return apply(model["predictor"], coordinates)


def choose(guess, candidates, mean):
    """Index of the closest candidate by cosine, after subtracting `mean` (the average training answer). -1 for a tie.

    Without the subtraction all answers look alike, and a cautious guess always lands on the most average one.
    """
    def unit(x):
        x = x - mean
        lengths = np.linalg.norm(x, axis=1, keepdims=True)
        return np.divide(x, lengths, out=np.zeros_like(x), where=lengths > TIE)

    scores = unit(np.asarray(guess, float)) @ unit(np.asarray(candidates, float)).T
    best = scores.argmax(1)
    tied = (scores >= scores.max(1, keepdims=True) - TIE).sum(1) > 1
    return np.where(tied, -1, best)


# --- saving, for J08 and J09 ---


def save_model(path, model, vocabulary):
    flat = {f"{part}.{key}": value for part in ("encoder", "predictor") for key, value in model[part].items()}
    rest = {key: value for key, value in model.items() if key not in ("encoder", "predictor")}
    np.savez(path, vocabulary=[" ".join(token) for token in vocabulary], **flat, **rest)


def load_model(path):
    """Returns (model, vocabulary)."""
    with np.load(path, allow_pickle=False) as saved:
        model = {"encoder": {}, "predictor": {}}
        for key in saved.files:
            part, _, name = key.partition(".")
            if name:
                model[part][name] = saved[key]
            elif key != "vocabulary":
                model[key] = saved[key]
        return model, [tuple(token.split(" ")) for token in saved["vocabulary"].tolist()]
