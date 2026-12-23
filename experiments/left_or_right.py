"""Idea 07: does the teacher know "ball left" from "ball right", in words and in pictures?

    embed   --seed 0   draw the cards of one seed, save the teacher's vectors with their ids (GPU)
    embed-prompts      the captions again with other prefixes and wordings, for the follow-up (GPU)
    measure --seed 0   the measures for one seed, from the saved vectors (CPU, numpy only)
    combine            all seeds -> notes/results/07-left-or-right.json, and the tables on the screen
    check              fake teachers through the same measuring and deciding code

The rules in `clearly_above`, `kill_rule` and `outcome` were written before any real vector was measured.
The follow-up (`embed-prompts` and `look_again`) was written after the results were known, so it decides nothing.
"""
import argparse
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: more threads made the probe slower

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_play import measure
from jepa_play.cards.sides import SIDES, WORDINGS, captions_for, make_cards

VECTORS = ROOT / ".data" / "left_or_right"
RESULT = ROOT / "notes" / "results" / "07-left-or-right.json"

SEEDS = [0, 1, 2, 3, 4]
JITTER = 4  # pictures per recipe
TEACHER_SIZE = 768  # the teacher takes this size without resizing
OPPOSITES = [(0, 1), (2, 3)]  # positions in SIDES
PAIRS = {"0 vs 1": "left vs right", "2 vs 3": "top vs bottom"}
RUNS = 40  # shuffled twins per number
SEEDS_NEEDED = 4  # out of the five
# Follow-up only: every prefix with every wording. The first prefix and the first three wordings are the planned ones.
PROMPT_PREFIXES = {
    "similarity": "task: sentence similarity | query: ",
    "search": "task: search result | query: ",
    "document": "title: none | text: ",
    "none": "",
}
PROMPT_WORDINGS = [
    *WORDINGS,
    "a picture of {article} {object} on the {side} side",
    "a white {object} on the {side} side of a black picture",
]
MARGIN = 0.05  # MiniLM does "as well" on text if its mean analogy score is at most this much lower


# --- vectors ---


def embed(seed):
    """Text goes into text.npz (the same for every seed), pictures into pictures_seed<seed>.npz."""
    import jax

    from jepa_play.teachers import embed_image, embed_text

    cards = make_cards(seed, sizes=(32, TEACHER_SIZE), jitter=JITTER)
    packages = ["jax", "numpy", "meristax", "eqx-zoo", "equinox", "pillow"]
    made_with = {name: importlib.metadata.version(name) for name in packages}
    made_with["device"] = jax.devices()[0].device_kind
    VECTORS.mkdir(parents=True, exist_ok=True)

    captions = [caption for recipe in cards["captions"] for caption in recipe]
    gemma, gemma_record = embed_text("embeddinggemma-2", captions, batch_size=8)
    minilm, minilm_record = embed_text("minilm", captions, batch_size=8)
    np.savez(
        VECTORS / "text.npz",
        captions=captions,
        object_ids=np.repeat(cards["recipe_object"], len(WORDINGS)),
        side_ids=np.repeat(cards["recipe_side"], len(WORDINGS)),
        wording_ids=np.tile(np.arange(len(WORDINGS)), len(cards["captions"])),
        gemma=gemma,
        minilm=minilm,
        info=json.dumps({"gemma": gemma_record, "minilm": minilm_record, "made_with": made_with}),
    )

    small = cards["pictures"][32]
    scale = TEACHER_SIZE // 32
    enlarged = small.repeat(scale, axis=1).repeat(scale, axis=2)
    large_vectors, record = embed_image("embeddinggemma-2", list(cards["pictures"][TEACHER_SIZE]), batch_size=4)
    small_vectors, _ = embed_image("embeddinggemma-2", list(enlarged), batch_size=4)
    np.savez(
        VECTORS / f"pictures_seed{seed}.npz",
        object_ids=cards["picture_object"],
        side_ids=cards["picture_side"],
        gemma_768=large_vectors,
        gemma_32=small_vectors,
        info=json.dumps({"gemma": record, "made_with": made_with}),
    )
    print(f"seed {seed}: {len(captions)} captions, 2 x {len(small)} pictures on {made_with['device']}")


def embed_prompts():
    """Follow-up: captions for every prefix and wording, saved as [prefix, wording, object, side, d]."""
    from jepa_play.cards.shapes import OBJECTS
    from jepa_play.teachers import TEACHERS, _gemma_text, make_record

    if PROMPT_PREFIXES["similarity"] != TEACHERS["embeddinggemma-2"]["text_prefix"]:
        raise ValueError("the first prefix must be the planned one")
    captions = [
        prefix + wording.format(object=name, side=side, article=captions_for(name, side)[1].split()[0])
        for prefix in PROMPT_PREFIXES.values()
        for wording in PROMPT_WORDINGS
        for name in OBJECTS
        for side in SIDES
    ]
    # Not through embed_text, because that always puts the planned prefix in front.
    vectors = _gemma_text(captions, 8).astype(np.float32)
    if not np.isfinite(vectors).all():
        raise RuntimeError("the teacher returned NaN or infinity")
    shape = (len(PROMPT_PREFIXES), len(PROMPT_WORDINGS), len(OBJECTS), len(SIDES), -1)
    record = make_record("embeddinggemma-2", "text") | {"prefix": "in the captions"}
    np.savez(VECTORS / "text_prompts.npz", captions=captions, gemma=vectors.reshape(shape), info=json.dumps(record))
    print(f"{len(captions)} captions")


def load(name):
    path = VECTORS / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `embed` first")
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


# --- shuffled twins ---


def rename_sides(side_ids, object_ids, rng, within_pairs=False):
    """New side names, drawn separately for each object. `within_pairs` only swaps left/right and top/bottom."""
    renamed = side_ids.copy()
    for one in np.unique(object_ids):
        if within_pairs:
            names = np.concatenate([rng.permutation(pair) for pair in OPPOSITES])
        else:
            names = rng.permutation(len(SIDES))
        rows = object_ids == one
        renamed[rows] = names[side_ids[rows]]
    return renamed


def twins(function, side_ids, object_ids, seed, within_pairs=False):
    """`function(side_ids)` for RUNS shuffles of the side labels."""
    return [
        function(rename_sides(side_ids, object_ids, np.random.default_rng([seed, run]), within_pairs))
        for run in range(RUNS)
    ]


def with_twins(score, shuffled, chance=None, per_object=None):
    result = {
        "score": score,
        "chance": chance,
        "shuffled_mean": float(np.mean(shuffled)),
        "shuffled_spread": float(np.std(shuffled, ddof=1)),
        "shuffled_max": float(np.max(shuffled)),
    }
    if per_object is not None:
        result["object_interval"] = list(measure.object_interval(per_object))
    return result


# --- the measures ---


def cosines(vectors, object_ids, side_ids, seed):
    """Measures 1 and 2. For 2 the mean comes from 16 objects and the cosines from the other 4, five times."""

    def raw(sides):
        groups = measure.cosine_groups(vectors, object_ids, sides, OPPOSITES)
        return {name: group["mean"] for name, group in groups.items() if group["pairs"]}

    folds = np.array_split(np.random.default_rng(seed).permutation(np.unique(object_ids)), 5)

    def centred(sides):
        parts = []
        for fold in folds:
            test = np.isin(object_ids, fold)
            moved = measure.subtract_mean(vectors[test], vectors[~test].mean(axis=0, dtype=np.float64))
            groups = measure.cosine_groups(moved, object_ids[test], sides[test], OPPOSITES)
            parts.append({name: group["mean"] for name, group in groups.items() if group["pairs"]})
        return {name: float(np.mean([part[name] for part in parts])) for name in parts[0]}

    result = {}
    for name, function in (("raw", raw), ("mean_removed", centred)):
        real, shuffled = function(side_ids), twins(function, side_ids, object_ids, seed)
        result[name] = {group: with_twins(real[group], [one[group] for one in shuffled]) for group in real}
    return result


def probe(vectors, object_ids, side_ids, seed):
    """Measure 4."""
    real = measure.linear_probe(vectors, object_ids, side_ids, OPPOSITES, seed=seed)
    control = measure.shuffled_probes(vectors, object_ids, side_ids, OPPOSITES, runs=RUNS, seed=seed)
    result = {"four sides": with_twins(real["accuracy"], control["accuracies"], 0.25, real["per_object"])}
    result["four sides"]["per_side"] = {SIDES[i]: score for i, score in real["per_side"].items()}
    for key, name in PAIRS.items():
        pair = real["opposites"][key]
        result[name] = with_twins(
            pair["accuracy"], control["opposites"][key]["accuracies"], 0.5, pair["per_object"]
        )
    return result


def retrieval(image, object_ids, side_ids, text, text_objects, text_sides, seed):
    """Measure 3, for one wording."""

    def run(sides):
        return measure.retrieve(image, object_ids, sides, text, text_objects, text_sides, OPPOSITES)

    real = run(side_ids)
    four = twins(run, side_ids, object_ids, seed)
    swapped = twins(run, side_ids, object_ids, seed, within_pairs=True)
    result = {"four sides": with_twins(real["accuracy"], [r["accuracy"] for r in four], 0.25, real["per_object"])}
    result["four sides"]["per_side"] = {SIDES[i]: score for i, score in real["per_side"].items()}
    for key, name in PAIRS.items():
        pair = real["opposites"][key]
        shuffled = [r["opposites"][key]["accuracy"] for r in swapped]
        result[name] = with_twins(pair["accuracy"], shuffled, 0.5, pair["per_object"])
    return result


def transfer(text, text_objects, text_sides, image, object_ids, side_ids, seed):
    """Measure 5. The text direction is averaged over all three wordings."""
    result = {}
    for (a, b), name in zip(OPPOSITES, PAIRS.values()):

        def run(sides):
            return measure.transfer_direction(text, text_objects, text_sides, image, object_ids, sides, a, b)

        real, shuffled = run(side_ids), twins(run, side_ids, object_ids, seed, within_pairs=True)
        result[name] = with_twins(real["accuracy"], [r["accuracy"] for r in shuffled], 0.5, real["per_object"])
        result[name]["per_side"] = {SIDES[i]: score for i, score in real["per_side"].items()}
        result[name + ", same object"] = with_twins(
            real["same_object_pairs"], [r["same_object_pairs"] for r in shuffled], 0.5
        )
    return result


def analogies(vectors, object_ids, side_ids, seed):
    """Measure 6, for one wording. Read the score against "lazy", not against 1 in 77."""
    result = {}
    for (a, b), name in zip(OPPOSITES, PAIRS.values()):

        def run(sides):
            return measure.analogy(vectors, object_ids, sides, a, b)

        real, shuffled = run(side_ids), twins(run, side_ids, object_ids, seed)
        result[name] = with_twins(real["accuracy"], [r["accuracy"] for r in shuffled], 1 / (len(vectors) - 3))
        result[name]["lazy"] = real["lazy_accuracy"]
    return result


def average_vector(vectors, object_ids, seed):
    """Measure 7: the mean of 16 objects as the answer for the other 4. Uses no labels, so it has no twin."""
    folds = np.array_split(np.random.default_rng(seed).permutation(np.unique(object_ids)), 5)
    parts = []
    for fold in folds:
        test = np.isin(object_ids, fold)
        parts.append(measure.average_vector_score(vectors[~test], vectors[test]))
    return {
        key: {"score": float(np.mean([part[key] for part in parts])), "fold_spread": float(np.std([part[key] for part in parts], ddof=1))}
        for key in parts[0]
    }


def picture_measures(image, object_ids, side_ids, seed):
    return {
        "cosines": cosines(image, object_ids, side_ids, seed),
        "probe": probe(image, object_ids, side_ids, seed),
        "average_vector": average_vector(image, object_ids, seed),
    }


def against_text(image, object_ids, side_ids, text, words, seed):
    """Measures 3 and 5, for a teacher that has both words and pictures."""
    by_wording = {}
    for i, wording in enumerate(WORDINGS):
        rows = words["wording_ids"] == i
        by_wording[wording] = retrieval(
            image, object_ids, side_ids, text[rows], words["object_ids"][rows], words["side_ids"][rows], seed
        )
    return {
        "retrieval": by_wording,
        "transfer": transfer(text, words["object_ids"], words["side_ids"], image, object_ids, side_ids, seed),
    }


def text_measures(text, words, seed):
    objects, sides = words["object_ids"], words["side_ids"]
    result = {
        "cosines_all_wordings": cosines(text, objects, sides, seed),
        "probe": probe(text, objects, sides, seed),
        "average_vector": average_vector(text, objects, seed),
        "cosines": {},
        "analogy": {},
    }
    for i, wording in enumerate(WORDINGS):
        rows = words["wording_ids"] == i
        result["cosines"][wording] = cosines(text[rows], objects[rows], sides[rows], seed)
        result["analogy"][wording] = analogies(text[rows], objects[rows], sides[rows], seed)
    return result


def measure_seed(seed):
    words, saved = load("text.npz"), load(f"pictures_seed{seed}.npz")
    objects, sides = saved["object_ids"], saved["side_ids"]
    result = {"text": {}, "pictures": {}}
    for name in ("gemma", "minilm"):
        result["text"][name] = text_measures(words[name], words, seed)
        print(f"seed {seed}: text {name} done", flush=True)
    for name in ("gemma_768", "gemma_32"):
        result["pictures"][name] = {
            **picture_measures(saved[name], objects, sides, seed),
            **against_text(saved[name], objects, sides, words["gemma"], words, seed),
        }
        print(f"seed {seed}: pictures {name} done", flush=True)
    pixels = make_cards(seed, sizes=(32, 256), jitter=JITTER)
    if not (np.array_equal(pixels["picture_object"], objects) and np.array_equal(pixels["picture_side"], sides)):
        raise ValueError("the saved vectors do not belong to these cards")
    for size, pictures in pixels["pictures"].items():
        flat = pictures.reshape(len(pictures), -1) / 255.0
        result["pictures"][f"pixels_{size}"] = picture_measures(flat, objects, sides, seed)
        print(f"seed {seed}: pixels {size} done", flush=True)
    write_json(VECTORS / f"measured_seed{seed}.json", result)


# --- follow-up, written after the results were known: decides nothing ---


FOLLOW_UP_SCORES = {  # name in the JSON -> column title
    "answers_second_side": "answers right or bottom",
    "caption_choice": "choice",
    "choice_object_average_removed": "choice, object average removed",
    "direction_same_object": "direction, same object",
}


def swaps_as_high(per_object):
    """Swapping the two sides of an object turns its score x into 1 - x. Share of all 2^20 ways that score as high.

    This only asks whether the objects agree with each other. They also agree when a direction that has nothing to do
    with the side overlaps the pictures' left/right by accident, see `check`. So read it with `unrelated_as_high`.
    """
    number = len(per_object)
    signs = 1.0 - 2.0 * ((np.arange(2**number)[:, None] >> np.arange(number)) & 1)
    offset = per_object - 0.5
    return float((signs @ offset >= offset.sum() - 1e-9).mean())  # so that rounding cannot break a tie


def sorted_pairs(images, directions, a, b):
    """Of two pictures of one object, how often is side a further along? One score per direction, seeds pooled."""
    along_a = np.einsum("nosjd,kd->nosjk", images[:, :, [a]], directions)[:, :, 0]  # [seeds, objects, jitter, k]
    along_b = np.einsum("nosjd,kd->nosjk", images[:, :, [b]], directions)[:, :, 0]
    return (along_a[:, :, :, None] > along_b[:, :, None]).mean(axis=(0, 1, 2, 3))


def two_way(image, captions, a, b):
    """One seed and one wording. `image` [objects, sides, jitter, d], `captions` [objects, sides, d], all unit length."""
    lead = np.einsum("osjd,od->osj", image[:, [a, b]], captions[:, a] - captions[:, b])  # above 0: answers side a
    centred = lead - lead.mean(axis=(1, 2), keepdims=True)  # uses pictures of both sides, but not which is which

    def right(scores):  # per object
        return ((scores[:, 0] > 0).mean(axis=1) + (scores[:, 1] < 0).mean(axis=1)) / 2

    direction = []
    for one in range(len(image)):
        others = np.arange(len(image)) != one  # as in measure.transfer_direction
        text_direction = (captions[others, a] - captions[others, b]).mean(axis=0, keepdims=True)
        direction.append(sorted_pairs(image[None, [one]], text_direction, a, b)[0])
    return [(lead < 0).mean(axis=(1, 2)), right(lead), right(centred), np.array(direction)]


def look_again(images, captions, pair):
    """`images` [seeds, objects, sides, jitter, d], `captions` [objects, sides, d], `pair` a row of OPPOSITES."""
    a, b = pair
    x, y = next(other for other in OPPOSITES if other != pair)
    table = np.array([two_way(image, captions, a, b) for image in images])  # [seeds, scores, objects]
    result = {name: table[:, i].mean(axis=1).tolist() for i, name in enumerate(FOLLOW_UP_SCORES)}
    # Text directions from one object name to another, both ways round. They have nothing to do with the side.
    names = captions.mean(axis=1)
    first, second = np.triu_indices(len(names), 1)
    unrelated = sorted_pairs(images, names[first] - names[second], a, b)
    unrelated = np.concatenate([unrelated, 1 - unrelated])
    result["swaps_as_high"] = swaps_as_high(table[:, 3].mean(axis=0))
    result["unrelated_as_high"] = float((unrelated >= table[:, 3].mean() - 1e-9).mean())
    result["other_axis_direction"] = float(
        sorted_pairs(images, (captions[:, x] - captions[:, y]).mean(axis=0, keepdims=True), a, b)[0]
    )
    return result


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def follow_up():
    words, prompts = load("text.npz"), load("text_prompts.npz")["gemma"].astype(np.float64)

    def by_recipe(vectors, objects, sides):
        return unit(np.stack([
            [vectors[(objects == one) & (sides == side)] for side in range(len(SIDES))] for one in np.unique(objects)
        ]).astype(np.float64))

    planned = by_recipe(words["gemma"], words["object_ids"], words["side_ids"])  # rows of a recipe run over the wordings
    planned = {wording: planned[:, :, i] for i, wording in enumerate(WORDINGS)}
    grid = {
        f"{prefix}: {wording}": unit(prompts[i, j])
        for i, prefix in enumerate(PROMPT_PREFIXES)
        for j, wording in enumerate(PROMPT_WORDINGS)
    }
    result = {
        "status": "written after the results were known; decides nothing",
        "how_to_read": {
            "scores": "one number per seed; direction_same_object is measure 5 for this wording alone",
            "swaps_as_high": "share of all 2^20 swaps of the two sides per object that score as high, seeds pooled",
            "unrelated_as_high": "share of 380 text directions from one object name to another that score as high",
            "other_axis_direction": "the same picture pairs sorted by the text direction of the other pair of sides",
        },
    }
    for size in ("gemma_768", "gemma_32"):
        saved = [load(f"pictures_seed{seed}.npz") for seed in SEEDS]
        images = np.stack([by_recipe(one[size], one["object_ids"], one["side_ids"]) for one in saved])
        result[size] = {
            table: {
                name: {title: look_again(images, vectors, pair) for pair, title in zip(OPPOSITES, PAIRS.values())}
                for name, vectors in captions.items()
            }
            for table, captions in (("planned_wordings", planned), ("prompts", grid))
        }
    return result


# --- deciding: fixed before the run ---


def clearly_above(seeds):
    """The rule of the brief: above all 40 shuffled runs, in at least 4 of 5 seeds."""
    above = [one["score"] > one["shuffled_max"] for one in seeds]
    return {"seeds_above_all_shuffles": sum(above), "passes": sum(above) >= SEEDS_NEEDED}


def kill_rule(probes):
    """`probes`: measure 4 on 768 pictures, one per seed. Both pairs must pass. Four sides never decide."""
    pairs = {name: clearly_above([one[name] for one in probes]) for name in PAIRS.values()}
    usable = all(pair["passes"] for pair in pairs.values())
    return {"pairs": pairs, "verdict": "teacher_usable_for_pictures" if usable else "teacher_not_usable_for_pictures"}


def outcome(pictures, text):
    """Which rows of the table in idea 07 apply. "3 works" needs both pairs, in all three wordings."""
    large, small = pictures["gemma_768"], pictures["gemma_32"]
    probe_large = kill_rule([one["probe"] for one in large])["verdict"] == "teacher_usable_for_pictures"
    probe_small = kill_rule([one["probe"] for one in small])["verdict"] == "teacher_usable_for_pictures"
    by_wording = {
        wording: {name: clearly_above([one["retrieval"][wording][name] for one in large]) for name in PAIRS.values()}
        for wording in WORDINGS
    }
    retrieval_works = all(pair["passes"] for pairs in by_wording.values() for pair in pairs.values())
    if not probe_large and not probe_small:
        row = "4 fails on all pictures"
    elif not probe_small:
        row = "4 fails on pictures, larger pictures work"
    elif not probe_large:
        row = "none: 4 works at 32 but fails at 768"
    elif retrieval_works:
        row = "3 works"
    else:
        row = "3 fails, 4 works on pictures"

    def mean_analogy(name):  # captions are the same for every seed, so one seed is enough
        return float(np.mean([w[pair]["score"] for w in text[name][0]["analogy"].values() for pair in PAIRS.values()]))

    gemma, minilm = mean_analogy("gemma"), mean_analogy("minilm")
    return {
        "row": row,
        "probe_passes_768": probe_large,
        "probe_passes_32": probe_small,
        "retrieval_768": by_wording,
        "retrieval_works_768": retrieval_works,
        "mean_analogy": {"gemma": gemma, "minilm": minilm},
        "boring_control_as_good_on_text": minilm >= gemma - MARGIN,
    }


# --- output ---


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1, allow_nan=False) + "\n")


def over_seeds(seeds):
    """Turn a list of equal trees, one per seed, into one tree whose leaves are lists."""
    if isinstance(seeds[0], dict):
        return {key: over_seeds([one[key] for one in seeds]) for key in seeds[0]}
    return seeds


def combine():
    parts = []
    for seed in SEEDS:
        path = VECTORS / f"measured_seed{seed}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run `measure --seed {seed}` first")
        parts.append(json.loads(path.read_text()))
    pictures = {name: [part["pictures"][name] for part in parts] for name in parts[0]["pictures"]}
    text = {name: [part["text"][name] for part in parts] for name in parts[0]["text"]}
    result = {
        "config": {
            "seeds": SEEDS,
            "pictures_per_recipe": JITTER,
            "objects": 20,
            "sides": SIDES,
            "wordings": WORDINGS,
            "teacher_picture_size": TEACHER_SIZE,
            "small_pictures": "drawn at 32, enlarged to 768 by repeating pixels",
            "raw_pixel_sizes": [32, 256],
            "shuffled_runs": RUNS,
            "seeds_needed": SEEDS_NEEDED,
            "text_margin": MARGIN,
        },
        "status_of_port": "text matches published vectors; picture path partly verified; MiniLM checked against ONNX",
        "teachers": {
            "text": json.loads(str(load("text.npz")["info"])),
            "pictures": [json.loads(str(load(f"pictures_seed{seed}.npz")["info"])) for seed in SEEDS],
        },
        "measured_with": {"python": platform.python_version(), "numpy": np.__version__},
        "kill_rule": kill_rule([one["probe"] for one in pictures["gemma_768"]]),
        "outcome": outcome(pictures, text),
        "how_to_read": "every list holds one number per seed, in the order of config.seeds",
        "pictures": {name: over_seeds(seeds) for name, seeds in pictures.items()},
        "text": {name: over_seeds(seeds) for name, seeds in text.items()},
        "follow_up": follow_up(),
    }
    write_json(RESULT, result)
    print_tables(result)


def print_tables(result):
    print(json.dumps({"kill_rule": result["kill_rule"], "outcome": result["outcome"]}, indent=1))

    def show(tree, path=()):
        if isinstance(tree, dict) and isinstance(tree.get("score"), list):
            scores = np.array(tree["score"])
            line = f"| {' / '.join(path)} | {scores.mean():.3f} ± {scores.std(ddof=1):.3f}"
            if "shuffled_mean" in tree:
                chance = tree["chance"][0]
                line += f" | {'-' if chance is None else round(chance, 3)}"
                line += f" | {np.mean(tree['shuffled_mean']):.3f} ± {np.mean(tree['shuffled_spread']):.3f}"
                line += f" | {sum(s > m for s, m in zip(tree['score'], tree['shuffled_max']))}/5"
            if "object_interval" in tree:
                low, high = np.mean(tree["object_interval"], axis=0)
                line += f" | {low:.3f} to {high:.3f}"
            if "lazy" in tree:
                line += f" | lazy {np.mean(tree['lazy']):.3f}"
            print(line + " |")
        elif isinstance(tree, dict):
            for key, branch in tree.items():
                show(branch, (*path, key))

    print("| what | mean ± SD over seeds | chance | shuffled ± SD of runs | above all shuffles | object interval |")
    show(result["pictures"])
    show(result["text"])

    print(f"| follow-up | {' | '.join(FOLLOW_UP_SCORES.values())} | swaps as high | unrelated as high | other axis |")
    for size in ("gemma_768", "gemma_32"):
        for table in ("planned_wordings", "prompts"):
            for name, pairs in result["follow_up"][size][table].items():
                for pair, one in pairs.items():
                    cells = [100 * np.mean(one[key]) for key in FOLLOW_UP_SCORES]
                    cells += [100 * one[key] for key in ("swaps_as_high", "unrelated_as_high", "other_axis_direction")]
                    print(f"| {size}, {name}: {pair} | {' | '.join(f'{cell:.1f}' for cell in cells)} |")


def check():
    """The deciding code must pass a teacher that knows the side, and reject two that do not."""
    objects = np.repeat(np.arange(20), 4 * JITTER)
    sides = np.tile(np.repeat(np.arange(4), JITTER), 20)
    wanted = {"object and side": "usable", "object and axis only": "not_usable", "object only": "not_usable"}
    for kind, answer in wanted.items():
        probes = []
        for seed in SEEDS:
            rng = np.random.default_rng([99, seed])
            vectors = rng.normal(size=(20, 64))[objects] + 0.1 * rng.normal(size=(len(objects), 64))
            if kind != "object only":
                directions = rng.normal(size=(4, 64))
                vectors += directions[sides // 2 if "axis" in kind else sides]
            probes.append(probe(vectors, objects, sides, seed))
        verdict = kill_rule(probes)
        four = np.mean([one["four sides"]["score"] for one in probes])
        print(f"{kind}: four sides {four:.3f}, {verdict}", flush=True)
        if verdict["verdict"] != f"teacher_{answer}_for_pictures":
            raise AssertionError(f"wrong verdict for the teacher '{kind}'")
    check_follow_up()


def check_follow_up():
    """A shared side must be found in spite of a caption bias. An unrelated one must rarely pass `unrelated_as_high`."""
    rng = np.random.default_rng(99)
    names, directions = rng.normal(size=(20, 1, 64)), rng.normal(size=(4, 64))
    pull = np.array([0, 3, 0, 0])[:, None]  # "right" captions lie nearer to every picture of their object
    captions = unit(names + directions + pull * names)

    def look(picture_sides):
        noise = 0.3 * rng.normal(size=(len(SEEDS), 20, 4, JITTER, 64))
        return look_again(unit(names[:, None] + 0.2 * picture_sides[:, None] + noise), captions, OPPOSITES[0])

    shared = look(directions)
    print("follow-up, the same side in words and pictures:", {k: round(float(np.mean(v)), 3) for k, v in shared.items()})
    if not (np.mean(shared["caption_choice"]) < 0.6 < 0.9 < np.mean(shared["choice_object_average_removed"])):
        raise AssertionError("removing the object average should undo the caption bias")
    unrelated = [look(rng.normal(size=(4, 64))) for _ in range(40)]
    passed = {key: sum(one[key] < 0.05 for one in unrelated) for key in ("swaps_as_high", "unrelated_as_high")}
    print(f"follow-up, unrelated sides in words and pictures: under 5 % in {passed} of 40 teachers", flush=True)
    if shared["unrelated_as_high"] >= 0.05 or passed["unrelated_as_high"] > 6:
        raise AssertionError("the unrelated directions give the wrong answer for a fake teacher")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["embed", "embed-prompts", "measure", "combine", "check"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    options = parser.parse_args()
    if (options.seed is None) == (options.step in ("embed", "measure")):
        parser.error("embed and measure need --seed, the other steps take none")
    if options.step == "embed":
        embed(options.seed)
    elif options.step == "measure":
        measure_seed(options.seed)
    else:
        {"embed-prompts": embed_prompts, "combine": combine, "check": check}[options.step]()
