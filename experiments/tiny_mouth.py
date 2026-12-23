"""Say it and draw it from the same frozen vector, and check that the mouth reads the vector.

    check            fake teachers through the same scoring and deciding code
    run --seed 0     train and score one seed, on text vectors and on picture vectors (CPU, about a minute)
    afterwards --seed 0   is the side in the vectors? simple readers, and the mouth with rescaled input (decides nothing)
    combine          all seeds -> notes/results/tiny-mouth.json, the example sheet and the tables on the screen

Needs the saved vectors of experiments/left_or_right.py. Everything runs on the CPU.
The mouth's shape, steps and rate were chosen on MiniLM vectors with other splits. The rules in `kill_rule` and
`reads_new_combinations` were written before the first EmbeddingGemma vector went into a mouth.
`afterwards` was added after a review, when the results were known.
"""
import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_play.cards.shapes import OBJECTS
from jepa_play.cards.sides import SIDES, make_cards
from jepa_play.mouth import (PictureChecker, count_parameters, draw_scene, read_words, speak, train_mouth, true_words,
                             WORDS)

VECTORS = ROOT / ".data" / "left_or_right"
RUNS = ROOT / ".data" / "tiny_mouth"
RESULT = ROOT / "notes" / "results" / "tiny-mouth.json"
SHEET = ROOT / "notes" / "results" / "tiny-mouth.png"

SEEDS = [0, 1, 2, 3, 4]
KINDS = {"text": "text vectors", "picture": "768 picture vectors"}
FOLLOW = 0.90  # the kill rule of the brief
OPPOSITE = np.array([1, 0, 3, 2])  # positions in SIDES
PAIRS = np.array([(o, s) for o in range(len(OBJECTS)) for s in range(len(SIDES))])


# --- the deciding rules ---


def kill_rule(follow_per_seed):
    """Passed if, on training combinations, the swapped-in vector is followed in at least 90 % of swaps in every seed.

    Followed: the words and the drawing both name the object and the side of the card the vector came from.
    Decided on the text-vector mouth only.
    """
    return all(share >= FOLLOW for share in follow_per_seed)


def reads_new_combinations(scores):
    """For unseen combinations: object and side both right beats every lazy player and the shuffled twin in every seed.

    Asked of the words and of the drawing; both must do it.
    """
    lazy = ["average_vector", "zero_vector", "nearest_vector", "nearest_centred", "shuffled_twin"]
    return all(
        seed["unseen"][out]["both"] > max(seed[name][out]["both"] for name in lazy)
        for seed in scores
        for out in ("words", "drawing")
    )


# --- splits, scores ---


def held_out_side(seed):
    """One side per object is never trained. Each side is held out for five objects, so opposites are balanced."""
    side = np.empty(len(OBJECTS), int)
    side[np.random.default_rng(seed).permutation(len(OBJECTS))] = np.arange(len(OBJECTS)) % len(SIDES)
    return side


def score(answers, truth):
    """Shares for ids [n, 2] of (object, side). `sides` counts what is answered: row = true side, last column = nothing."""
    right = answers == truth
    table = np.zeros((len(SIDES), len(SIDES) + 1), int)
    np.add.at(table, (truth[:, 1], answers[:, 1]), 1)  # -1 lands in the last column
    return {
        "object": right[:, 0].mean(),
        "side": right[:, 1].mean(),
        "both": right.all(1).mean(),
        "opposite_side": (answers[:, 1] == OPPOSITE[truth[:, 1]]).mean(),
        "nothing": (answers == -1).any(1).mean(),
        "sides": table.tolist(),
    }


def answers_of(mouth, vectors, checker):
    word_ids, drawings = speak(mouth, vectors)
    return word_ids, drawings, np.array([read_words(w) for w in word_ids]), checker(drawings)[0]


def score_mouth(said, drawn, truth, word_ids, drawings):
    agree = (said == drawn).all(1) & (said >= 0).all(1)
    target = np.stack([draw_scene(o, s) for o, s in truth])
    shared, either = np.minimum(drawings, target).sum((1, 2)), np.maximum(drawings, target).sum((1, 2))
    return {
        "words": score(said, truth) | {
            "sentence": (word_ids == np.stack([true_words(o, s) for o, s in truth])).all(1).mean()},
        "drawing": score(drawn, truth) | {"overlap_with_target": (shared / either).mean()},
        "agree": agree.mean(),
        "agree_and_right": (agree & (said == truth).all(1)).mean(),
        "agree_and_wrong": (agree & ~(said == truth).all(1)).mean(),
    }


def swap(said, drawn, truth, rng):
    """Every card gets the vector of another card with another object and another side.

    The vector is the mouth's only input, so this can only fail when the other card itself is read wrongly.
    """
    donors = np.array([rng.choice(np.flatnonzero((truth != card).all(1))) for card in truth])
    words, drawing = (said[donors] == truth[donors]).all(1), (drawn[donors] == truth[donors]).all(1)
    old = (said[donors] == truth).any(1) | (drawn[donors] == truth).any(1)
    return {"words": words.mean(), "drawing": drawing.mean(), "both_outputs": (words & drawing).mean(),
            "names_part_of_the_old_card": old.mean()}


def nearest(train, train_truth, test):
    """The lazy lookup: answer with the card of the most similar training vector."""
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    return train_truth[(unit(test) @ unit(train).T).argmax(1)]


def measure(vectors, truth, seed, checker):
    """Train one mouth and its shuffled twin, and score them. Returns the scores and the raw answers."""
    unseen = held_out_side(seed)[truth[:, 0]] == truth[:, 1]
    train, train_truth = vectors[~unseen], truth[~unseen]
    mouth, losses = train_mouth(train, train_truth[:, 0], train_truth[:, 1], seed)
    result = {"parameters": count_parameters(mouth), "first_loss": float(losses[0]), "last_loss": float(losses[-1]),
              "train_vectors": len(train), "unseen_vectors": int(unseen.sum())}

    word_ids, drawings, said, drawn = answers_of(mouth, vectors, checker)
    for name, rows in (("train", ~unseen), ("unseen", unseen)):
        result[name] = score_mouth(said[rows], drawn[rows], truth[rows], word_ids[rows], drawings[rows])
        result[f"swap_{name}"] = swap(said[rows], drawn[rows], truth[rows], np.random.default_rng(seed))

    # Lazy players, scored on the unseen combinations. The first two get one vector for every card.
    for name, vector in (("average_vector", train.mean(0)), ("zero_vector", np.zeros_like(train[0]))):
        _, _, one_said, one_drawn = answers_of(mouth, vector[None], checker)
        n = unseen.sum()
        result[name] = {"words": score(one_said.repeat(n, 0), truth[unseen]),
                        "drawing": score(one_drawn.repeat(n, 0), truth[unseen]),
                        # The best any fixed answer can do on all 80 combinations is 5, 25 and 1.25 %.
                        "all_80": {"words": score(one_said.repeat(len(PAIRS), 0), PAIRS),
                                   "drawing": score(one_drawn.repeat(len(PAIRS), 0), PAIRS)}}
    mean = train.mean(0)
    for name, found in (("nearest_vector", nearest(train, train_truth, vectors[unseen])),
                        ("nearest_centred", nearest(train - mean, train_truth, vectors[unseen] - mean))):
        result[name] = {"words": score(found, truth[unseen]), "drawing": score(found, truth[unseen])}

    # The twin learns the cards of other combinations. It can only learn by heart.
    combinations = np.unique(train_truth, axis=0)
    other = combinations[np.random.default_rng(1000 + seed).permutation(len(combinations))]
    index = {tuple(c): i for i, c in enumerate(combinations)}
    wrong_truth = other[[index[tuple(t)] for t in train_truth]]
    twin, _ = train_mouth(train, wrong_truth[:, 0], wrong_truth[:, 1], seed)
    ids, pictures, twin_said, twin_drawn = answers_of(twin, vectors, checker)
    result["shuffled_twin"] = score_mouth(twin_said[unseen], twin_drawn[unseen], truth[unseen], ids[unseen],
                                          pictures[unseen])
    result["shuffled_twin"]["swap_train_on_its_own_cards"] = swap(
        twin_said[~unseen], twin_drawn[~unseen], wrong_truth, np.random.default_rng(seed))
    raw = {"truth": truth, "unseen": unseen, "word_ids": word_ids, "drawings": drawings, "said": said, "drawn": drawn}
    return result, raw


# --- looked at afterwards: is the side in the vectors? Nothing here touches the rules ---

PENALTIES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
DIRECTIONS = [40, 80, 160]


def ridge_reader(train, labels, count, test, penalty):
    """A linear reader with a penalty on its weights. Input scaled as in the mouth: training mean 0, one common scale."""
    mean = train.mean(0)
    scale = np.sqrt(((train - mean) ** 2).mean())
    x, new = (train - mean) / scale, (test - mean) / scale
    target = np.eye(count)[labels]
    weights = np.linalg.solve(x @ x.T + penalty * np.eye(len(x)), target - target.mean(0))
    return (new @ x.T @ weights + target.mean(0)).argmax(1)


def ridge_answers(train, train_truth, test, penalty):
    return np.stack([ridge_reader(train, train_truth[:, part], count, test, penalty)
                     for part, count in enumerate((len(OBJECTS), len(SIDES)))], 1)


def choose_penalty(train, train_truth, unseen_side):
    """Uses training cards only: hold out each object's three trained sides in turn. On a tie the largest penalty wins."""
    shares = []
    for penalty in PENALTIES:
        right = []
        for turn in (1, 2, 3):
            out = train_truth[:, 1] == (unseen_side[train_truth[:, 0]] + turn) % len(SIDES)
            right.append((ridge_answers(train[~out], train_truth[~out], train[out], penalty) == train_truth[out]).all(1).mean())
        shares.append(np.mean(right))
    return PENALTIES[np.flatnonzero(np.isclose(shares, max(shares)))[-1]]


def sum_reader(train, train_truth, test):
    """Least squares: vector = one part per object + one part per side. Answers with the nearest of the 80 sums."""
    hot = lambda pairs: np.hstack([np.eye(len(OBJECTS))[pairs[:, 0]], np.eye(len(SIDES))[pairs[:, 1]]])
    parts = np.linalg.lstsq(hot(train_truth), train, rcond=None)[0]
    sums = hot(PAIRS) @ parts
    return PAIRS[((test[:, None] - sums[None]) ** 2).sum(2).argmin(1)]


def equal_scale(train, vectors, count):
    """The `count` main directions of the training vectors, each brought to spread 1 on the training vectors."""
    mean = train.mean(0)
    _, spread, directions = np.linalg.svd(train - mean, full_matrices=False)
    return ((vectors - mean) @ directions[:count].T / spread[:count] * np.sqrt(len(train))).astype(np.float32)


def look_afterwards(vectors, truth, seed, checker, retrain):
    unseen_side = held_out_side(seed)
    unseen = unseen_side[truth[:, 0]] == truth[:, 1]
    vectors64 = vectors.astype(np.float64)
    train, test, train_truth, test_truth = vectors64[~unseen], vectors64[unseen], truth[~unseen], truth[unseen]
    chosen = choose_penalty(train, train_truth, unseen_side)
    result = {"ridge_by_penalty": {str(p): score(ridge_answers(train, train_truth, test, p), test_truth) for p in PENALTIES},
              "ridge_penalty_chosen_on_training_cards": chosen,
              "ridge": score(ridge_answers(train, train_truth, test, chosen), test_truth),
              "object_side_sum": score(sum_reader(train, train_truth, test), test_truth)}

    # Control: every object gets its own renaming of the sides, so no side means the same for two objects.
    rng, control = np.random.default_rng(2000 + seed), []
    for _ in range(20):
        names = np.array([rng.permutation(len(SIDES)) for _ in OBJECTS])
        renamed = names[truth[:, 0], truth[:, 1]]
        control.append((ridge_reader(train, renamed[~unseen], len(SIDES), test, chosen) == renamed[unseen]).mean())
    result["ridge_side_with_sides_renamed_per_object"] = control

    if retrain:  # the same mouth and training; only the input is rescaled
        for count in DIRECTIONS:
            inputs = equal_scale(train, vectors64, count)
            mouth, losses = train_mouth(inputs[~unseen], train_truth[:, 0], train_truth[:, 1], seed)
            ids, drawings, said, drawn = answers_of(mouth, inputs, checker)
            result[f"mouth_{count}_directions"] = {"last_loss": float(losses[-1])} | {
                name: score_mouth(said[rows], drawn[rows], truth[rows], ids[rows], drawings[rows])
                for name, rows in (("train", ~unseen), ("unseen", unseen))}
    return result


# --- commands ---


def load(kind, seed):
    path = VECTORS / ("text.npz" if kind == "text" else f"pictures_seed{seed}.npz")
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run experiments/left_or_right.py embed first")
    with np.load(path, allow_pickle=False) as saved:
        vectors = saved["gemma" if kind == "text" else "gemma_768"]
        return vectors, np.stack([saved["object_ids"], saved["side_ids"]], 1), json.loads(str(saved["info"]))["gemma"]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    return {name: file_hash(ROOT / name) for name in ("experiments/tiny_mouth.py", "jepa_play/mouth.py")}


def run(seed):
    RUNS.mkdir(parents=True, exist_ok=True)
    checker = PictureChecker()
    for kind in KINDS:
        vectors, truth, teacher = load(kind, seed)
        result, raw = measure(vectors, truth, seed, checker)
        result |= {"seed": seed, "teacher": teacher, "code": code_hashes()}
        np.savez(RUNS / f"{kind}_seed{seed}.npz", **raw)
        (RUNS / f"{kind}_seed{seed}.json").write_text(json.dumps(result, indent=1, default=float))
        print(seed, kind, "swap", result["swap_train"]["both_outputs"], "| unseen, both parts right: words",
              result["unseen"]["words"]["both"], "drawing", result["unseen"]["drawing"]["both"], flush=True)


def afterwards(seed):
    checker = PictureChecker()
    result = {"seed": seed, "code": code_hashes()}
    for kind in KINDS:
        vectors, truth, _ = load(kind, seed)
        result[kind] = look_afterwards(vectors, truth, seed, checker, retrain=kind == "picture")
    (RUNS / f"afterwards_seed{seed}.json").write_text(json.dumps(result, indent=1, default=float))
    print(seed, "afterwards, done", flush=True)


def print_afterwards(looks):
    print("\n## looked at afterwards, unseen combinations, % per seed")
    show = lambda name, shares: print(f"{name}: {np.mean(shares) * 100:.1f} |", np.round(np.array(shares) * 100, 1).tolist())
    for kind in KINDS:
        runs = [one[kind] for one in looks]
        print(kind, "penalties chosen", [one["ridge_penalty_chosen_on_training_cards"] for one in runs])
        for name in ("ridge", "object_side_sum"):
            for part in ("object", "side", "both", "opposite_side"):
                show(f"{kind} {name} {part}", [one[name][part] for one in runs])
        for p in PENALTIES:
            for part in ("side", "opposite_side"):
                show(f"{kind} ridge penalty {p} {part}", [one["ridge_by_penalty"][str(p)][part] for one in runs])
        control = np.array([one["ridge_side_with_sides_renamed_per_object"] for one in runs])
        print(f"{kind} control, sides renamed: mean {100 * control.mean():.1f}, highest {100 * control.max():.1f}")
    for count in DIRECTIONS:
        for part in ("train", "unseen"):
            for out in ("words", "drawing"):
                for what in ("object", "side", "both"):
                    show(f"mouth, {count} directions, {part} {out} {what}",
                         [one["picture"][f"mouth_{count}_directions"][part][out][what] for one in looks])


def combine():
    scores = {kind: [json.loads((RUNS / f"{kind}_seed{s}.json").read_text()) for s in SEEDS] for kind in KINDS}
    looks = [json.loads((RUNS / f"afterwards_seed{s}.json").read_text()) for s in SEEDS]
    now = code_hashes()
    if any(one["code"] != now for runs in [*scores.values(), looks] for one in runs):
        raise RuntimeError("a run was made with other code: run all seeds again")
    follow = {kind: [one["swap_train"]["both_outputs"] for one in runs] for kind, runs in scores.items()}
    packages = ["jax", "equinox", "optax", "numpy", "pillow"]
    result = {
        "kill_rule": {"passed": kill_rule(follow["text"]), "needed_in_every_seed": FOLLOW, "follow_per_seed": follow},
        "reads_new_combinations": {kind: reads_new_combinations(runs) for kind, runs in scores.items()},
        "versions": {name: importlib.metadata.version(name) for name in packages} | {"device": "cpu"},
        "side_names": SIDES, "object_names": OBJECTS, "code": now, "seeds": scores,
        "looked_at_afterwards": looks,
    }
    RESULT.write_text(json.dumps(result, indent=1) + "\n")
    print("kill rule passed:", result["kill_rule"]["passed"], follow)
    print("reads new combinations:", result["reads_new_combinations"])
    for kind, runs in scores.items():
        print(f"\n## {KINDS[kind]}\n\n| | Words: object | side | both | Drawing: object | side | both | Agree |")
        print("|---|---|---|---|---|---|---|---|")
        for name in ["train", "unseen", "nearest_vector", "nearest_centred", "average_vector", "zero_vector", "shuffled_twin"]:
            cells = [[one[name][out][part] for one in runs] for out in ("words", "drawing") for part in ("object", "side", "both")]
            cells.append([one[name].get("agree", np.nan) for one in runs])
            print(f"| {name} | " + " | ".join(f"{100 * np.mean(c):.1f} ± {100 * np.std(c, ddof=1):.1f}" for c in cells) + " |")
        for out in ("words", "drawing"):
            print(f"\nunseen, {out}: true side in rows, answer in columns {SIDES + ['nothing']}")
            print(np.sum([one["unseen"][out]["sides"] for one in runs], axis=0))
    print_afterwards(looks)
    draw_sheet()


def draw_sheet():
    """Chosen by rule: all 20 unseen combinations of seed 0, 10 swaps of seed 0, then failures of all seeds in order."""
    font, small, zoom = ImageFont.load_default(13), ImageFont.load_default(11), 3
    width, height, columns = 32 * zoom * 2 + 14, 32 * zoom + 40, 5
    red, white = (255, 110, 110), (235, 235, 235)

    def cell(left, raw, i, top_line):
        """Left picture beside the mouth's drawing, and the mouth's words. Red: that output is wrong."""
        tile = Image.new("RGB", (width, height), (40, 40, 40))
        for x, picture in ((2, left), (32 * zoom + 6, raw["drawings"][i])):
            big = np.kron(picture * 255, np.ones((zoom, zoom))).astype(np.uint8)
            tile.paste(Image.fromarray(big), (x, 18))
        pen, truth = ImageDraw.Draw(tile), raw["truth"][i]
        if (raw["drawn"][i] != truth).any():
            pen.rectangle([32 * zoom + 5, 17, 32 * zoom * 2 + 6, 18 + 32 * zoom], outline=red, width=2)
        pen.text((3, 2), top_line, font=small, fill=(170, 170, 170))
        sentence = " ".join(WORDS[w] for w in raw["word_ids"][i])
        pen.text((3, height - 20), sentence, font=font, fill=red if (raw["said"][i] != truth).any() else white)
        return tile

    def true_picture(raw, i):
        return draw_scene(*raw["truth"][i])

    def name(raw, i):
        return f"{OBJECTS[raw['truth'][i, 0]]} {SIDES[raw['truth'][i, 1]]}"

    raws = {}
    for kind in KINDS:
        for seed in SEEDS:
            with np.load(RUNS / f"{kind}_seed{seed}.npz") as saved:
                raws[kind, seed] = {key: saved[key] for key in saved.files}
    sections = []
    for kind in KINDS:
        raw = raws[kind, 0]
        rows = np.flatnonzero(raw["unseen"])
        per_card = len(rows) // len(OBJECTS)
        tiles = [cell(true_picture(raw, i), raw, i, name(raw, i)) for i in rows[::per_card]]
        sections.append((f"{KINDS[kind]}, seed 0: all 20 unseen combinations, first vector of each. Left: what it should draw. Right: what it drew.", tiles))
        if kind == "text":
            trained, rng = np.flatnonzero(~raw["unseen"]), np.random.default_rng(0)
            tiles = []
            for i in rng.choice(trained, 10, replace=False):
                j = rng.choice(trained[(raw["truth"][trained] != raw["truth"][i]).all(1)])
                tiles.append(cell(true_picture(raw, i), raw, j, f"{name(raw, i)}, vector of {name(raw, j)}"))
            sections.append(("Swapped vectors, training cards. Left: the card. Right: the drawing from the other card's vector.", tiles))
        failed = []
        for seed in SEEDS:
            raw = raws[kind, seed]
            wrong = raw["unseen"] & ((raw["said"] != raw["truth"]) | (raw["drawn"] != raw["truth"])).any(1)
            failed += [(raw, i, seed) for i in np.flatnonzero(wrong)]
        shown = failed[:: max(1, -(-len(failed) // 20))]
        tiles = [cell(true_picture(raw, i), raw, i, f"{name(raw, i)}, seed {seed}") for raw, i, seed in shown]
        sections.append((f"{KINDS[kind]}: {len(shown)} of the {len(failed)} unseen vectors with a wrong output, evenly picked from all seeds.", tiles))

    total = 26 + sum(28 + (height + 4) * -(-len(tiles) // columns) for _, tiles in sections)
    sheet = Image.new("RGB", (columns * (width + 4) + 4, total), (20, 20, 20))
    pen, y = ImageDraw.Draw(sheet), 26
    pen.text((4, 5), "Red words or a red frame: that output is wrong or unreadable.", font=font, fill=red)
    for title, tiles in sections:
        pen.text((4, y + 6), title, font=font, fill=white)
        y += 28
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (4 + (i % columns) * (width + 4), y + (i // columns) * (height + 4)))
        y += (height + 4) * -(-len(tiles) // columns)
    sheet.save(SHEET, optimize=True)


def check():
    """Fake teachers: the scoring must accept a good one and reject the broken ones."""
    checker = PictureChecker()
    rng = np.random.default_rng(0)

    # Answers known by hand. A perfect reader follows every swap and never names a part of the old card.
    perfect = swap(PAIRS, PAIRS, PAIRS, np.random.default_rng(0))
    points = rng.normal(size=(len(PAIRS), 768))
    nothing, blank = np.full_like(PAIRS, -1), np.zeros((len(PAIRS), 32, 32))
    no_words = np.zeros((len(PAIRS), len(true_words(0, 0))), int)
    silent = score_mouth(nothing, nothing, PAIRS, no_words, blank)
    if (perfect["both_outputs"], perfect["names_part_of_the_old_card"]) != (1, 0):
        raise SystemExit("check failed: swap")
    if (nearest(points, PAIRS, points + 0.01) != PAIRS).any():
        raise SystemExit("check failed: nearest")
    if silent["agree"] != 0 or silent["words"]["both"] != 0:
        raise SystemExit("check failed: two unreadable outputs count as agreeing")

    truth = PAIRS.repeat(3, 0)
    objects, sides, noise = rng.normal(size=(20, 768)), rng.normal(size=(4, 768)), rng.normal(size=(len(truth), 768))
    fakes = {
        "object and side": objects[truth[:, 0]] + 0.5 * sides[truth[:, 1]] + 0.2 * noise,
        "object only, same vector for all sides": objects[truth[:, 0]],
        "object only, each vector a little different": objects[truth[:, 0]] + 0.2 * noise,
    }
    outcome = {}
    for name, vectors in fakes.items():
        result, _ = measure(vectors.astype(np.float32), truth, 0, checker)
        outcome[name] = (kill_rule([result["swap_train"]["both_outputs"]]), reads_new_combinations([result]))
        print(f"{name}: swap {result['swap_train']['both_outputs']:.3f}, unseen side: words "
              f"{result['unseen']['words']['side']:.3f}, drawing {result['unseen']['drawing']['side']:.3f}, twin swap "
              f"{result['shuffled_twin']['swap_train_on_its_own_cards']['both_outputs']:.3f}, rules {outcome[name]}", flush=True)
    good, blind, noisy = outcome.values()
    if good != (True, True) or blind != (False, False) or noisy[1]:
        raise SystemExit("check failed")
    print("check passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "run", "afterwards", "combine"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    given = parser.parse_args()
    if given.command in ("run", "afterwards"):
        if given.seed is None:
            parser.error(f"{given.command} needs --seed")
        {"run": run, "afterwards": afterwards}[given.command](given.seed)
    else:
        {"check": check, "combine": combine}[given.command]()
