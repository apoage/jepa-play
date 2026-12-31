"""J08: the first trained toddler. Does training buy more than a few matrix solves, and more than a lazy player?

    overfit             32 real cards by heart, all arms (GPU)
    gate                may several seeds train at once in one vmap? (GPU)
    settings --arm A [--set rate=3e-3 ...]   one try on seed 0, scored on the tune cards only (GPU)
    train   --arm A     the real run, seeds 0 to 4 -> .data/core/, .checkpoints/tiny_core/ (GPU)
    measure --seed S    scores of all arms of one seed, next to J07 and the lazy players (CPU)
    combine             five seeds -> notes/results/tiny-core.json, and the tables on the screen (CPU)

THE RULES, written before any test card was scored.

Settings. Chosen on seed 0 with the tune cards alone, by the mean top-1 of three groups: level 2 "on", level 2 "of", level 3.
Size, steps and K are the same for all arms. Each arm picks its own learning rate, sigreg its weight, infonce its temperature.

Kill rule. Only the K used in training decides. An arm (mse, sigreg, infonce) passes a cell if two 95 % t intervals over the
five seeds, paired by seed, both lie above zero: its top-1 minus the better of J07's two ways (step, toddler), and its top-1
minus the strongest lazy player of `BARS`. The kill rule is passed if an arm passes at least one of the three test_combination
cells. These are 9 comparisons, so say how many passed. test_longer is reported in the same way but cannot save the rule.

Claims. "Uses the relation" (level 2, new pair, "on") needs the cell passed and also an interval above 50 % on the cards without a
leaning object. "Chains facts" needs test_longer above all lazy players, end_facts too. New triples above one_fact show only that
the two facts are combined.

The control (classes) decides nothing. If it does not beat the lazy players in a cell either, a failure of the arms there says
nothing about JEPA: then cards, size or training are the limit.
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import solved_toddler as j07
from jepa_play import solved
from jepa_play.cards.ladder import CANNOT_TELL, make_ladder

OUT = ROOT / ".data" / "core"
CHECKPOINTS = ROOT / ".checkpoints" / "tiny_core"
RESULT = ROOT / "notes" / "results" / "tiny-core.json"

SEEDS = [0, 1, 2, 3, 4]
TEACHER_ARMS = ["mse", "sigreg", "infonce"]
CONTROL = "classes"
KS = (1, 2, 4, 8)
LOG_PARTS = 10  # states are looked at before training and after every tenth of it
TRAIN_LENGTH, FULL_LENGTH = 48, 72  # words and marks; encode_words stops if a text is longer
DECIDING = [cell for cell in j07.BARS if "test_combination" in cell]
NO_LEANER = f"{j07.NEW_PAIR} | no leaning object"
WITH_LEANER = f"{j07.NEW_PAIR} | with a leaning object"

# Fixed on seed 0 with tune, see the list of tries in the result file.
COMMON = {"steps": 40_000, "batch": (16, 80, 160), "thinking": 4, "dropout": 0.1, "weight_decay": 0.05}
CHOSEN = {
    "mse": {"rate": 1e-3}, "sigreg": {"rate": 1e-3, "sigreg_weight": 0.02}, "infonce": {"rate": 1e-3, "temperature": 0.1},
    "classes": {"rate": 2e-3},
}


# --- cards ---


def split_masks(cards, card, wording):
    """J08's (train, tune) masks over rows; `wording` is the place of the question within its card.

    The last wordings of the level-1 training cards are set aside for tune, so their words are not all in the core's
    vocabulary. Whoever reads a J08 core needs exactly these rows to rebuild that vocabulary.
    """
    level, split = np.array([c["level"] for c in cards])[card], np.array([c["split"] for c in cards])[card]
    known = len(next(c for c in cards if c["split"] == "train")["wordings"])
    set_aside = (level == 1) & (split == "train") & (wording >= known - j07.TUNE_WORDINGS_1)
    return (split == "train") & ~set_aside, (split == "tune") | set_aside


def make_rows(seed):
    """One row per question text, in the order of J07. Same train and tune rows as J07."""
    cards = make_ladder(seed)
    rows = [(i, w, text) for i, card in enumerate(cards) for w, text in enumerate(card["questions"])]
    card, wording, texts = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), [r[2] for r in rows]
    level, split = np.array([c["level"] for c in cards])[card], np.array([c["split"] for c in cards])[card]
    answers = sorted({c["answer"] for c in cards})
    train, tune = split_masks(cards, card, wording)
    with np.load(j07.OUT / f"predictions_seed{seed}.npz") as saved:  # J07 kept the teacher's answer vectors
        if saved["answers"].tolist() != answers:
            raise ValueError("J07's answers are not those of these cards")
        vectors, mean = saved["answer_vectors"], saved["mean_answer"]
    return {
        "cards": cards, "texts": texts, "card": card, "level": level, "split": split, "answers": answers,
        "answer_id": np.array([answers.index(c["answer"]) for c in cards])[card], "answer_vectors": vectors, "mean": mean,
        "train": train, "tune": tune,
    }


def training_data(table):
    """What `core.train_part` needs, padded so that all seeds have the same shapes. Holds training texts only."""
    from jepa_play import core

    train = np.flatnonzero(table["train"])
    texts = [table["texts"][i] for i in train]
    vocabulary = core.make_vocabulary(texts)
    targets, scale = core.scaled_targets(table["answer_vectors"], table["mean"])
    of_level = [np.flatnonzero(table["level"][train] == level) for level in (1, 2, 3)]
    most = 40_000
    if len(train) > most:
        raise ValueError(f"{len(train)} training texts, room for {most}")
    numbers = np.zeros((most, TRAIN_LENGTH), np.int32)
    numbers[: len(train)] = core.encode_words(texts, vocabulary, TRAIN_LENGTH)
    answer_id = np.zeros(most, np.int32)
    answer_id[: len(train)] = table["answer_id"][train]
    data = {"numbers": numbers, "answer_id": answer_id, "targets": targets,
            "rows": np.stack([np.resize(rows, most) for rows in of_level]).astype(np.int32),
            "count": np.array([len(rows) for rows in of_level], np.int32)}
    return data, vocabulary, scale


def config_of(arm, answers=24, **changes):
    from jepa_play.core import Config

    settings = {**COMMON, **CHOSEN[arm], **changes}
    return Config(arm=arm, outputs=answers if arm == CONTROL else 768, **settings)


# --- training ---


def train_seeds(config, seeds, watch):
    """Train one model per seed, one after another (vmap did not pay, see `gate`).

    `watch(seed, step, params, losses)` is called before training and after every tenth of it. The start and the batches of a
    seed are the same for every arm. Returns ({seed: params}, seconds of training).
    """
    import jax
    import jax.numpy as jnp

    from jepa_play import core

    if config.steps % LOG_PARTS:
        raise ValueError("steps must be a multiple of the number of parts")
    size, seconds, trained = config.steps // LOG_PARTS, 0.0, {}
    go = jax.jit(lambda params, state, data, key, first: core.train_part(params, state, data, key, first, config, size))
    for seed in seeds:
        data = jax.tree.map(jnp.asarray, training_data(make_rows(seed))[0])
        key = jax.random.key(1000 + seed)
        params, state = core.start(config, key)
        watch(seed, 0, params, None)
        for done in range(LOG_PARTS):
            clock = time.perf_counter()
            params, state, losses = go(params, state, data, key, done * size)
            losses = np.asarray(losses)
            seconds += time.perf_counter() - clock
            if not np.isfinite(losses).all():
                raise RuntimeError(f"NaN or infinity in the loss, arm {config.arm}, seed {seed}, part {done}")
            watch(seed, (done + 1) * size, params, losses)
        trained[seed] = params
    return trained, seconds


def pick(guess, targets, arm):
    """Number of the chosen answer. Teacher arms: closest answer vector by cosine, all centred. -1 for a tie."""
    return guess.argmax(1) if arm == CONTROL else solved.choose(guess, targets, 0.0)


def probe(train_states, train_answers, states, answers):
    """Can a straight line read the answer from the state? Ridge to one-hot, fixed small penalty. Returns right or wrong per row."""
    one_hot = np.eye(24)[train_answers]
    line = solved.ridge(solved.moments(train_states, one_hot, np.ones(len(one_hot))), 1e-6)
    return solved.apply(line, states).argmax(1) == answers


def group_names(table):
    """Per row: "1", "2 on", "2 of" or "3"."""
    kind = [f"2 {c['recipe'][1][0]}" if c["level"] == 2 else str(c["level"]) for c in table["cards"]]
    return np.array(kind)[table["card"]]


class Watcher:
    """Looks at the states and scores of the tune cards during training. Never touches a test card."""

    def __init__(self, config, seeds):
        from jepa_play import core

        self.config, self.logs, self.tables = config, {seed: [] for seed in seeds}, {}
        for seed in seeds:
            table = make_rows(seed)
            data, vocabulary, _ = training_data(table)
            rng = np.random.default_rng(seed)
            # As many training texts of each kind as there are, up to 2000.
            groups, train = group_names(table), np.flatnonzero(table["train"])
            some = np.concatenate([rng.permutation(train[groups[train] == g])[:2000] for g in np.unique(groups)])
            tune = np.flatnonzero(table["tune"])
            level_mean = np.stack([np.mean([data["targets"][table["answers"].index(c["answer"])] for c in table["cards"]
                                            if c["level"] == level and c["split"] == "train"], 0) for level in (1, 2, 3)])
            self.tables[seed] = {
                "targets": data["targets"], "groups": groups[tune], "train_groups": groups[some], "level": table["level"][tune],
                "right": table["answer_id"][tune], "train_right": table["answer_id"][some], "level_mean": level_mean,
                "numbers": core.encode_words([table["texts"][i] for i in tune], vocabulary, TRAIN_LENGTH),
                "train_numbers": core.encode_words([table["texts"][i] for i in some], vocabulary, TRAIN_LENGTH),
            }

    def __call__(self, seed, step, params, losses):
        from jepa_play import core

        t, config, k = self.tables[seed], self.config, self.config.thinking
        model = core.with_parameters(config, params)
        states, guess = core.run_core(model, t["numbers"], (k,))
        train_states, train_guess = core.run_core(model, t["train_numbers"], (k,))
        guess, spread = guess[k], states.std(0)
        hit = pick(guess, t["targets"], config.arm) == t["right"]
        train_hit = pick(train_guess[k], t["targets"], config.arm) == t["train_right"]
        read = probe(train_states, t["train_right"], states, t["right"])
        names = np.unique(t["groups"])
        entry = {
            "step": step, "loss": None if losses is None else float(np.mean(losses[-100:])),
            "std mean": float(spread.mean()), "std min": float(spread.min()), "std max": float(spread.max()),
            "effective rank": core.effective_rank(states),
            "tune top1": {g: float(hit[t["groups"] == g].mean()) for g in names},
            "train top1": {g: float(train_hit[t["train_groups"] == g].mean()) for g in names},
            "probe": {g: float(read[t["groups"] == g].mean()) for g in names},
        }
        entry["score"] = float(np.mean([entry["tune top1"][g] for g in ("2 on", "2 of", "3")]))
        if config.arm != CONTROL:
            target, average = t["targets"][t["right"]], t["level_mean"][t["level"] - 1]
            cosine, lazy = j07.cosine_to(guess, target), j07.cosine_to(average, target)
            entry["cosine minus average vector"] = {g: float((cosine - lazy)[t["groups"] == g].mean()) for g in names}
            entry["error / error of average vector"] = {
                g: float(((guess - target)[t["groups"] == g] ** 2).mean() / ((average - target)[t["groups"] == g] ** 2).mean()) for g in names}
        self.logs[seed].append(entry)
        print(config.arm, "seed", seed, json.dumps({key: entry[key] for key in ("step", "loss", "std mean", "effective rank", "tune top1", "score")}),
              flush=True)


def peak_gb():
    import jax

    stats = jax.devices()[0].memory_stats()
    return stats["peak_bytes_in_use"] / 1e9 if stats else None


def settings(arm, changes, note):
    """One try. Only tune cards are scored. Every try is written down."""
    import jax

    config = config_of(arm, **changes)
    watcher = Watcher(config, [0])
    try:
        _, seconds = train_seeds(config, [0], watcher)
        failed = None
    except RuntimeError as problem:
        seconds, failed = None, str(problem)
    OUT.mkdir(parents=True, exist_ok=True)
    line = {"arm": arm, "changes": changes, "config": asdict(config), "seconds": seconds, "failed": failed, "note": note,
            "device": jax.devices()[0].platform, "peak_gb": peak_gb(), "log": watcher.logs[0]}
    with open(OUT / "settings.jsonl", "a") as file:
        file.write(json.dumps(line) + "\n")
    print("TRY", arm, changes, "score", None if failed else round(watcher.logs[0][-1]["score"], 4), "seconds", seconds, "peak", peak_gb(), failed)


def overfit():
    """32 real cards of seed 0, one wording each, by heart."""
    import jax
    import jax.numpy as jnp

    from jepa_play import core

    table = make_rows(0)
    data, vocabulary, _ = training_data(table)
    first = np.unique(table["card"][table["train"]], return_index=True)[1]
    train = np.flatnonzero(table["train"])[first]
    level = table["level"][train]
    chosen = np.concatenate([train[level == 1][:8], np.random.default_rng(0).permutation(train[level == 2])[:12],
                             np.random.default_rng(0).permutation(train[level == 3])[:12]])
    numbers = core.encode_words([table["texts"][i] for i in chosen], vocabulary, TRAIN_LENGTH)
    right = table["answer_id"][chosen]
    small = {"numbers": jnp.array(numbers), "answer_id": jnp.array(right), "targets": jnp.array(data["targets"]),
             "rows": jnp.stack([jnp.resize(jnp.arange(a, b), 32) for a, b in ((0, 8), (8, 20), (20, 32))]), "count": jnp.array([8, 12, 12])}
    for arm in [*TEACHER_ARMS, CONTROL]:
        config = replace(config_of(arm), steps=1000, rate=1e-3, dropout=0.0, weight_decay=0.0)
        params, state = core.start(config, jax.random.key(0))
        params, _, losses = jax.jit(lambda p, s: core.train_part(p, s, small, jax.random.key(0), 0, config, config.steps))(params, state)
        model = core.with_parameters(config, params)
        guess = core.run_core(model, numbers, (config.thinking,))[1][config.thinking]
        swapped = core.run_core(model, np.roll(numbers, 1, 0), (config.thinking,))[1][config.thinking]
        top = [float((pick(g, data["targets"], arm) == right).mean()) for g in (guess, swapped)]
        error = None if arm == CONTROL else float(((guess - data["targets"][right]) ** 2).mean())
        print(arm, "parameters", core.count_parameters(model), "loss first", float(losses[0]), "last", float(losses[-1]),
              "right", top[0], "right with swapped questions", top[1], "squared error", error, flush=True)


def gate():
    """Speed and memory of N copies, and whether a copy is the same as a model trained alone. Arm sigreg: the heaviest."""
    import jax
    import jax.numpy as jnp

    from jepa_play import core

    config, steps = config_of("sigreg"), 200
    data = [training_data(make_rows(seed))[0] for seed in SEEDS]

    def part(params, state, one_data, key):
        return core.train_part(params, state, one_data, key, 0, config, steps)

    def biggest_gap(a, b):
        return max(float(jnp.abs(x - y).max()) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))

    def timed(go, *inputs):
        jax.block_until_ready(go(*inputs))  # compile
        clock = time.perf_counter()
        result = jax.block_until_ready(go(*inputs))
        return result, time.perf_counter() - clock

    alone_data = jax.tree.map(jnp.asarray, data[0])
    params, state = core.start(config, jax.random.key(1000))
    go = jax.jit(part)
    (first, _, loss_1), seconds = timed(go, params, state, alone_data, jax.random.key(1000))
    second, _, loss_2 = go(params, state, alone_data, jax.random.key(1000))
    report = {"alone": {"steps/s": steps / seconds, "peak_gb": peak_gb(), "gap of two identical runs, weights": biggest_gap(first, second),
                        "gap, loss": float(jnp.abs(loss_1 - loss_2).max())}, "copies": []}
    print(json.dumps(report["alone"]), flush=True)
    del second, state
    best, several = 0.0, jax.jit(jax.vmap(part))
    for n in (1, 2, 4, 8, 16, 32):
        keys = jax.vmap(jax.random.key)(1000 + jnp.arange(n))
        stacked = jax.tree.map(lambda *x: jnp.stack(x), *[data[i % len(data)] for i in range(n)])
        many, many_state = jax.vmap(lambda k: core.start(config, k))(keys)
        (trained, _, losses), seconds = timed(several, many, many_state, stacked, keys)
        zero = jax.tree.map(lambda x: x[0], trained)
        row = {"N": n, "steps/s": steps / seconds, "N x steps/s": n * steps / seconds, "peak_gb": peak_gb(),
               "copy 0 against alone, weights": biggest_gap(zero, first), "copy 0 against alone, loss": float(jnp.abs(losses[0] - loss_1).max())}
        if n == 2:
            ill, _, ill_losses = several(jax.tree.map(lambda x: x.at[1].set(jnp.nan), many), many_state, stacked, keys)
            row["NaN in copy 1: its loss is NaN"] = bool(jnp.isnan(ill_losses[1]).all())
            row["NaN in copy 1: gap in copy 0"] = biggest_gap(jax.tree.map(lambda x: x[0], ill), zero)
        report["copies"].append(row)
        print(json.dumps(row), flush=True)
        if row["peak_gb"] > 12 or row["N x steps/s"] < 1.1 * best:
            break
        best = row["N x steps/s"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate.json").write_text(json.dumps(report, indent=1))


def train(arm, seeds):
    import equinox as eqx
    import jax

    from jepa_play import core

    config = config_of(arm)
    watcher = Watcher(config, seeds)
    trained, seconds = train_seeds(config, seeds, watcher)
    OUT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    for seed, params in trained.items():
        table = make_rows(seed)
        _, vocabulary, scale = training_data(table)
        targets = core.scaled_targets(table["answer_vectors"], table["mean"])[0]
        numbers = core.encode_words(table["texts"], vocabulary, FULL_LENGTH)
        start = core.start(config, jax.random.key(1000 + seed))[0]
        picked, vectors = {}, []
        for name, some in (("untrained", start), ("trained", params)):
            model = core.with_parameters(config, some)
            for i in range(0, len(numbers), 8192):
                outputs = core.run_core(model, numbers[i : i + 8192], KS)[1]
                for k, guess in outputs.items():
                    picked.setdefault(f"{name}, K={k}", []).append(pick(guess, targets, arm).astype(np.int8))
                if name == "trained":
                    vectors.append(outputs[config.thinking].astype(np.float16))
        test = table["split"] != "train"
        np.savez(
            OUT / f"{arm}_seed{seed}.npz", texts=np.array(table["texts"]), card=table["card"], level=table["level"],
            split=table["split"], answer_id=table["answer_id"], answers=table["answers"], train=table["train"], tune=table["tune"],
            vector_rows=np.flatnonzero(test), vectors=np.concatenate(vectors)[test], mean=table["mean"], scale=scale,
            vocabulary=np.array(list(vocabulary)), **{key: np.concatenate(value) for key, value in picked.items()},
        )
        eqx.tree_serialise_leaves(CHECKPOINTS / f"{arm}_seed{seed}.eqx", params)
        (OUT / f"{arm}_seed{seed}.json").write_text(json.dumps({
            "arm": arm, "seed": seed, "config": asdict(config), "seconds, all seeds": seconds,
            "peak_gb": peak_gb(), "device": str(jax.devices()[0].device_kind), "parameters": core.count_parameters(core.with_parameters(config, params)),
            "log": watcher.logs[seed]}, indent=1))
    print("DONE", arm, seeds, "seconds", seconds, "peak", peak_gb())


# --- measuring, CPU ---


def measure(seed):
    cards = make_ladder(seed)
    lean = j07.leaners(cards)
    unseen = j07.unseen_places(cards)

    def cells_of(card):
        names = list(j07.cells_of(card))
        if j07.NEW_PAIR in names:
            names.append(WITH_LEANER if lean & j07.objects_of(card) else NO_LEANER)
        if j07.NEW_SIDE in names:
            never = (card["answer"], card["recipe"][1][1]) in unseen
            names.append(f"{j07.NEW_SIDE} | " + ("answer never seen on that side" if never else "answer is the other object"))
        return names

    with np.load(OUT / f"mse_seed{seed}.npz") as file:
        base = {key: file[key] for key in ("texts", "card", "answer_id", "answers", "split")}
    card, right, answers = base["card"], base["answer_id"], base["answers"].tolist()
    if [text for one in cards for text in one["questions"]] != base["texts"].tolist():
        raise ValueError("saved texts are not those of the cards")
    if [answers[a] for a in right] != [cards[c]["answer"] for c in card]:
        raise ValueError("saved right answers are not those of the cards")
    names = [cells_of(one) for one in cards]
    cells = {}
    for row, one in enumerate(card):
        for name in names[one]:
            cells.setdefault(name, []).append(row)
    cells = {name: np.array(rows) for name, rows in sorted(cells.items())}

    players = {}
    for arm in [*TEACHER_ARMS, CONTROL]:
        with np.load(OUT / f"{arm}_seed{seed}.npz") as file:
            if (file["texts"] != base["texts"]).any() or (file["answer_id"] != right).any():
                raise ValueError(f"{arm} was run on other cards")
            for key in file.files:
                if "K=" in key:
                    players[f"{arm}, {key}"] = file[key].astype(int)
    test = np.flatnonzero(base["split"] != "train")
    with np.load(j07.OUT / f"predictions_seed{seed}.npz") as file:
        if (file["texts"] != base["texts"][test]).any():
            raise ValueError("J07 has other cards")
        for way in j07.WAYS:
            players[f"J07 {way}"] = np.full(len(card), -2)  # J07 did not save its answers to training texts
            players[f"J07 {way}"][test] = solved.choose(file[way], file["answer_vectors"], file["mean_answer"])

    def detail(picked):
        result = {}
        for name, rows in cells.items():
            if (picked[rows] == -2).any():
                continue
            given = Counter(picked[rows].tolist())
            one = {"top1": float((picked[rows] == right[rows]).mean()),
                   "given": {answers[a] if a >= 0 else "(tie)": n / len(rows) for a, n in given.most_common(4)}}
            if name.startswith("2"):
                one["names one of the two"] = float(np.mean([p >= 0 and answers[p] in j07.objects_of(cards[c])
                                                               for p, c in zip(picked[rows], card[rows])]))
            result[name] = one
        return result

    scores = {name: detail(picked) for name, picked in players.items()}
    old = json.loads((j07.OUT / f"measures_seed{seed}.json").read_text())
    for way in j07.WAYS:  # the old numbers must come out again
        for name, one in old["ways"][f"{way}, k={j07.MAIN}"]["cells"].items():
            if name in scores[f"J07 {way}"] and abs(one["top1"] - scores[f"J07 {way}"][name]["top1"]) > 1e-9:
                raise ValueError(f"J07 {way} {name} is not reproduced")

    # Lazy players, computed again on these cards.
    def lazy(name):
        if name in (NO_LEANER, WITH_LEANER) or name.startswith(j07.NEW_SIDE + " |"):
            kept = [c for c in cards if (c["level"] == 2 and c["split"] == "train") or name in cells_of(c)]
            parent = j07.NEW_PAIR if name.startswith(j07.NEW_PAIR) else j07.NEW_SIDE
            return j07.lazy_of(parent, kept)
        return j07.lazy_of(name, cards)

    # Level 2, "on", new pairs: does the answer follow the asked side?
    follows = {}
    for cell in (j07.NEW_PAIR, NO_LEANER):
        rows = cells[cell]
        where = {row: i for c in np.unique(card[rows]) for i, row in enumerate(np.flatnonzero(card == c))}
        scenes = [(cards[card[r]]["recipe"][0], where[r]) for r in rows]
        sides = [cards[card[r]]["recipe"][1][1] for r in rows]
        objects = np.array([" ".join(sorted(j07.objects_of(cards[c]))) for c in card[rows]])
        told = {(scene, side): j07.scene_text(cards[card[r]], where[r]) for scene, side, r in zip(scenes, sides, rows)}
        same = np.flatnonzero([told[scene, side] == told[scene, j07.OPPOSITE[side]] for scene, side in zip(scenes, sides)])
        follows[cell] = {name: {
            "favourite share": j07.favourite_share(objects, picked[rows]),
            "answer changes": j07.answer_changes(scenes, sides, picked[rows]),
            "answer changes, same scene text": j07.answer_changes([scenes[i] for i in same], [sides[i] for i in same], picked[rows][same]),
        } for name, picked in {**players, "perfect": right}.items()}

    result = {
        "seed": seed, "texts": {n: len(r) for n, r in cells.items()}, "cards": {n: int(len(np.unique(card[r]))) for n, r in cells.items()},
        "lazy": {n: lazy(n) for n in cells}, "scores": scores, "follows": follows,
        "others": {n: {c: one["top1"] for c, one in old["others"][n]["cells"].items()} for n in ("average vector", "commonest answer")},
        "runs": {arm: json.loads((OUT / f"{arm}_seed{seed}.json").read_text()) for arm in [*TEACHER_ARMS, CONTROL]},
    }
    (OUT / f"measures_seed{seed}.json").write_text(json.dumps(result))
    print(f"seed {seed} measured, {len(cells)} cells")


def interval(values):
    """Mean and 95 % t interval over the five seeds."""
    values = np.asarray(values, float)
    if len(values) != len(SEEDS):
        raise ValueError(f"need {len(SEEDS)} seeds, got {len(values)}")
    half = j07.T_95 * values.std(ddof=1) / np.sqrt(len(values))
    return {"mean": float(values.mean()), "low": float(values.mean() - half), "high": float(values.mean() + half), "seeds": values.tolist()}


def decide(runs):
    """The rules at the top of this file."""
    k = {arm: runs[0]["runs"][arm]["config"]["thinking"] for arm in runs[0]["runs"]}

    def top1(run, player, cell):
        return run["scores"][player][cell]["top1"]

    table = {}
    for cell, lazy_players in j07.BARS.items():
        for arm in [*TEACHER_ARMS, CONTROL]:
            mine = [top1(run, f"{arm}, trained, K={k[arm]}", cell) for run in runs]
            solved_ = [max(top1(run, f"J07 {way}", cell) for way in j07.WAYS) for run in runs]
            bar = [max(run["lazy"][cell][player] for player in lazy_players) for run in runs]
            over_j07, over_lazy = interval(np.subtract(mine, solved_)), interval(np.subtract(mine, bar))
            table[f"{cell} || {arm}"] = {
                "top1": float(np.mean(mine)), "J07": float(np.mean(solved_)), "bar": float(np.mean(bar)),
                "minus J07": over_j07, "minus lazy": over_lazy, "above lazy": over_lazy["low"] > 0,
                "passed": over_j07["low"] > 0 and over_lazy["low"] > 0,
            }
    passed = [f"{cell} || {arm}" for cell in DECIDING for arm in TEACHER_ARMS if table[f"{cell} || {arm}"]["passed"]]
    claims = {}
    for arm in [*TEACHER_ARMS, CONTROL]:
        clean = interval([top1(run, f"{arm}, trained, K={k[arm]}", NO_LEANER) - 0.5 for run in runs])
        claims[arm] = {
            "without a leaning object, minus 50 %": clean,
            "uses the relation": table[f"{j07.NEW_PAIR} || {arm}"]["passed"] and clean["low"] > 0,
            "chains facts": table[f"3 | test_longer || {arm}"]["above lazy"],
        }
    against_mse = {f"{cell} || {arm} - mse": interval([top1(r, f"{arm}, trained, K={k[arm]}", cell) - top1(r, f"mse, trained, K={k['mse']}", cell)
                                                       for r in runs]) for cell in j07.BARS for arm in ("sigreg", "infonce", CONTROL)}
    return {"kill rule passed": bool(passed), "cells passed": passed, "comparisons": len(DECIDING) * len(TEACHER_ARMS),
            "cells": table, "claims": claims, "against mse": against_mse}


# --- looked at afterwards: added after the review, decides nothing ---


SIDE_FIRST = 4  # level 2 wording "on the left is the A, on the right is the B."
T_95_FOUR = 3.182  # Student's t, 3 degrees of freedom


def wording_details(cards, card, wording, picked, right, answers):
    """Held-out wordings of levels 2 and 3 one by one: share right, and which wrong answers are given."""
    rows = {}
    for row, (c, w) in enumerate(zip(card, wording)):
        if cards[c]["split"] == "test_wording" and cards[c]["level"] > 1:
            kind = f"2 {cards[c]['recipe'][1][0]}" if cards[c]["level"] == 2 else "3"
            rows.setdefault(f"{kind} | wording {w}", []).append(row)
    result = {}
    for name, places in rows.items():
        given = [answers[picked[i]] if picked[i] >= 0 else "(tie)" for i in places]
        wrong = [(g, cards[card[i]]) for g, i in zip(given, places) if picked[i] != right[i]]
        one = {"texts": len(places), "right": 1 - len(wrong) / len(places)}
        if name.startswith("2"):
            one["the other object"] = sum(g in j07.objects_of(c) for g, c in wrong) / len(places)
        else:
            sides = {"left", "right"}
            one["the opposite side"] = sum({g, c["answer"]} == sides for g, c in wrong) / len(places)
            one["an object"] = sum(g not in sides | {CANNOT_TELL} for g, _ in wrong) / len(places)
        result[name] = one
    return result


def drop_one_seed(values):
    """The 95 % t interval over the four other seeds, for every seed left out."""
    result = {}
    for seed in SEEDS:
        rest = np.delete(np.asarray(values, float), SEEDS.index(seed))
        half = T_95_FOUR * rest.std(ddof=1) / 2
        result[str(seed)] = {"mean": float(rest.mean()), "low": float(rest.mean() - half), "high": float(rest.mean() + half)}
    return result


def afterwards(runs, decision):
    """Numbers for the reading of the result, from the saved answers."""
    from jepa_play.core import split_words

    arms = [*TEACHER_ARMS, CONTROL]
    seeds = {arm: [] for arm in arms}
    for seed in SEEDS:
        cards = make_ladder(seed)
        card = np.array([i for i, c in enumerate(cards) for _ in c["questions"]])
        wording = np.array([w for c in cards for w in c["wordings"]])
        texts = [text for c in cards for text in c["questions"]]
        length = np.array([len(split_words(text)) for text in texts])
        longest = max(n for n, c in zip(length, card) if cards[c]["split"] == "train")
        new_pair = np.array([j07.NEW_PAIR in j07.cells_of(c) for c in cards])[card]
        short_4 = np.array([len(c["recipe"][0]) == 3 for c in cards])[card] & (length <= longest)
        for arm in arms:
            with np.load(OUT / f"{arm}_seed{seed}.npz") as file:
                if file["texts"].tolist() != texts:
                    raise ValueError(f"{arm} was run on other cards")
                picked, right, answers = file[f"trained, K={COMMON['thinking']}"].astype(int), file["answer_id"], file["answers"].tolist()
            hit = picked == right
            wordings = wording_details(cards, card, wording, picked, right, answers)
            other = [one for name, one in wordings.items() if name.startswith("2 on") and name != f"2 on | wording {SIDE_FIRST}"]
            seeds[arm].append({
                "seed": seed, "new wordings": wordings, "2 on, new wordings without number 4": float(np.mean([one["right"] for one in other])),
                "wrong texts, new pair, on": int((~hit[new_pair]).sum()), "texts, new pair, on": int(new_pair.sum()),
                "length 4, texts no longer than in training": float(hit[short_4].mean()),
            })
    result = {"note": "added after the review, decides nothing", "arms": {}}
    triple = "3 | test_combination, new triple"
    for arm in arms:
        last = [run["runs"][arm]["log"][-1] for run in runs]
        new = [run["scores"][f"{arm}, trained, K={COMMON['thinking']}"]["3 | test_wording"]["top1"] for run in runs]
        result["arms"][arm] = {
            "seeds": seeds[arm],
            "3, new wording, minus one fact": interval([a - run["lazy"]["3 | test_wording"]["one_fact"] for a, run in zip(new, runs)]),
            "new triple minus lazy, one seed left out": drop_one_seed(decision["cells"][f"{triple} || {arm}"]["minus lazy"]["seeds"]),
            "level 3 at the end, training and tune": [[one["train top1"]["3"], one["tune top1"]["3"]] for one in last],
        }
    top = {arm: [run["scores"][f"{arm}, trained, K={COMMON['thinking']}"][triple]["top1"] for run in runs] for arm in arms}
    result["new triple, infonce minus control"] = interval(np.subtract(top["infonce"], top[CONTROL]))
    return result


def print_afterwards(result):
    def gap(one):
        return f"{100 * one['mean']:.1f} ({100 * one['low']:.1f} to {100 * one['high']:.1f})"

    print("\nLOOKED AT AFTERWARDS, decides nothing")
    for arm, one in result["arms"].items():
        print(f"{arm}: 3 new wording minus one fact {gap(one['3, new wording, minus one fact'])}")
        print("  triples minus lazy without seed: " + ", ".join(f"{s}: {gap(g)}" for s, g in one["new triple minus lazy, one seed left out"].items()))
        print("  level 3 training / tune: " + ", ".join(f"{100 * a:.0f}/{100 * b:.0f}" for a, b in one["level 3 at the end, training and tune"]))
        for key in ("2 on, new wordings without number 4", "length 4, texts no longer than in training"):
            print(f"  {key}: {100 * np.mean([s[key] for s in one['seeds']]):.1f}")
        print("  wrong texts, new pair, on:", [s["wrong texts, new pair, on"] for s in one["seeds"]])
        for s in one["seeds"]:
            for name, row in s["new wordings"].items():
                print(f"  seed {s['seed']} {name}: " + ", ".join(f"{k} {100 * v:.0f}" for k, v in row.items() if k != "texts"))
    print("new triple, infonce minus control", gap(result["new triple, infonce minus control"]))


def combine():
    runs = [json.loads((OUT / f"measures_seed{seed}.json").read_text()) for seed in SEEDS]
    tries = [json.loads(line) for line in (OUT / "settings.jsonl").read_text().splitlines()]
    decision = decide(runs)
    result = {"decision": decision, "gate": json.loads((OUT / "gate.json").read_text()),
              "tries": [{**one, "log": one["log"][-1:]} for one in tries], "seeds": runs,
              "afterwards": afterwards(runs, decision)}
    RESULT.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print_tables(result)
    print_afterwards(result["afterwards"])


def print_tables(result):
    runs, decision = result["seeds"], result["decision"]

    def show(values):
        values = 100 * np.array(values)
        return f"{values.mean():.1f} ± {values.std(ddof=1):.1f}"

    def gap(one):
        return f"{100 * one['mean']:.1f} ({100 * one['low']:.1f} to {100 * one['high']:.1f})"

    print("KILL RULE passed:", decision["kill rule passed"], decision["cells passed"], "of", decision["comparisons"])
    for name, one in decision["cells"].items():
        print(f"{name}: {100 * one['top1']:.1f}, minus J07 {gap(one['minus J07'])}, minus lazy {gap(one['minus lazy'])}, passed {one['passed']}")
    for arm, one in decision["claims"].items():
        print(arm, "clean cards", gap(one["without a leaning object, minus 50 %"]), "relation", one["uses the relation"], "chains", one["chains facts"])
    for name, one in decision["against mse"].items():
        print(name, gap(one))
    for cell in runs[0]["texts"]:
        print(f"\n### {cell}  texts {[r['texts'][cell] for r in runs]}")
        print("lazy: " + ", ".join(f"{p} {show([r['lazy'][cell][p] for r in runs])}" for p in runs[0]["lazy"][cell]))
        if cell in runs[0]["others"]["average vector"]:
            print("others: " + ", ".join(f"{p} {show([r['others'][p][cell] for r in runs])}" for p in runs[0]["others"]))
        for player in runs[0]["scores"]:
            rows = [r["scores"][player].get(cell) for r in runs]
            if None in rows:
                continue
            given = Counter()
            for row in rows:
                given.update({a: s / len(rows) for a, s in row["given"].items()})
            two = f" two {show([r['names one of the two'] for r in rows])}" if "names one of the two" in rows[0] else ""
            print(f"  {player}: {show([r['top1'] for r in rows])}{two} | " + ", ".join(f"{a} {100 * s:.0f}" for a, s in given.most_common(3)))
    print("\nLevel 2, on, new pairs: follows the asked side?")
    for cell in runs[0]["follows"]:
        for player in runs[0]["follows"][cell]:
            if "K=1" not in player and "K=8" not in player:
                rows = [r["follows"][cell][player] for r in runs]
                print(cell, "|", player, "|", ", ".join(f"{key} {show([r[key] for r in rows])}" for key in rows[0]))
    print("\nLogs, mean of five seeds")
    for arm in runs[0]["runs"]:
        logs = [r["runs"][arm]["log"] for r in runs]
        for i in range(len(logs[0])):
            at = [log[i] for log in logs]
            line = f"{arm} step {at[0]['step']}: std mean {np.mean([a['std mean'] for a in at]):.3f} min {np.mean([a['std min'] for a in at]):.3f}, " \
                   f"rank {np.mean([a['effective rank'] for a in at]):.1f}"
            for key in ("probe", "tune top1", "train top1", "cosine minus average vector", "error / error of average vector"):
                if key in at[0]:
                    line += f" | {key} " + " ".join(f"{g}:{np.mean([a[key][g] for a in at]):.3f}" for g in at[0][key])
            print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", choices=["overfit", "gate", "settings", "train", "measure", "combine"])
    parser.add_argument("--arm", choices=[*TEACHER_ARMS, CONTROL])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--set", nargs="*", default=[], help="name=value")
    parser.add_argument("--note", default="")
    a = parser.parse_args()
    if a.job in ("settings", "train") and a.arm is None or a.job == "measure" and a.seed is None:
        parser.error("settings and train need --arm, measure needs --seed")
    if a.job == "settings":
        settings(a.arm, {name: json.loads(value) for name, value in (one.split("=") for one in a.set)}, a.note)
    elif a.job == "train":
        train(a.arm, a.seeds)
    elif a.job == "measure":
        measure(a.seed)
    else:
        {"overfit": overfit, "gate": gate, "combine": combine}[a.job]()
