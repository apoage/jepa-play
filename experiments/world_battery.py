"""M5BW: the battery and the gate of the world corpus (M4, version m4-world-v2). Reached through `battery.py`:

    python -m experiments.battery --core scale --ckpt '.../w64m-infonce{s}/ckpt_00040000.npz' \
        --corpus '.../world-v2/full-{s}' --out battery-w64m-infonce.json
    python -m experiments.battery --battery battery-w64m-infonce.json --against battery-w16m-infonce.json \
        --twin battery-w64m-classes.json battery-w16m-classes.json --out gate-world.json

Cells are the corpus's own (`corpus.cells`) on its scored rows (`corpus.scored_rows`), one cell per split and one
per `split | cell`. The bar is `controls.bars` / `controls.cell_scores` (the strongest lazy reader by ask, never
the script solver), per seed. `--splits` limits the splits (default: all the corpus has); a split without vectors
stops the run.

Missing information (the lead's review item): `eval_missing` has the bar 1.0 because abstaining is always right.
It is scored with a matched answerable sibling per item (`sibling`), in two numbers: right on the siblings, and
"cannot tell" on the missing and contradictory items. The rule and the gate are written in
notes/results/world-plan.md ("Gate").
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import battery as B
from experiments import build_world, tiny_core as j08
from jepa_play import controls, corpus as C, world as W

VERSION = build_world.VERSION
PICK_STEPS = (1, 2, 4, 8)
PAIR_SPLITS = ("dev", "eval_missing")  # the splits with missing and contradictory items that are scored
PAIR_SIBLING, PAIR_MISSING, PAIR_BOTH = "answerable sibling", "cannot tell on missing", "pair"
T_95_BY_DOF = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}

# --- the gate of the world corpus: proposed by the builder, the lead fixes it before any score ---

WORLD_SEEDS = [101, 102, 103]
WORLD_K, WORLD_STEPS, WORLD_BATCH = 4, 40_000, 128
WORLD_SIZES = {"new": {"width": 576, "depth": 15, "heads": 6, "state": 640},  # s64m
               "reference": {"width": 384, "depth": 7, "heads": 6, "state": 640}}  # s16m
WORLD_ARM, WORLD_TWIN = "infonce", "classes"
WORLD_DECIDING = "eval_longer_chains | form_held_out"
WORLD_FLOOR = ("eval_known", "eval_longer_chains | form_train")
WORLD_TRANSFER = ("eval_new_object | answer_side", "eval_transfer", "eval_pictures")
WORLD_PAIR = (f"eval_missing | {PAIR_SIBLING}", f"eval_missing | {PAIR_MISSING}")
WORLD_BESIDE = ("eval_new_wording",)  # reported, can only make outcome 5
WORLD_CELLS = (WORLD_DECIDING, *WORLD_FLOOR, *WORLD_TRANSFER, *WORLD_PAIR, *WORLD_BESIDE)
MAX_NO_SIBLING = 0.25  # above this share of eval_missing without a sibling the pair is not a verdict (seed 0 full: 0.15)

PASS, TEACHER_GAIN = "pass", "teacher's gain, not size"
BESIDE_ONLY = "gain on transfer or new wording, not on longer chains"
FAIL_LOST, FAIL_NO_GAIN = "fail: cells lost", "fail: no gain on longer chains"
INCONCLUSIVE, NO_VERDICT = "inconclusive", "no world verdict"


def is_world(corpus, seeds=None):
    """Does the corpus template (with `{s}`) name a world corpus? Read from the meta.json of the first seed there."""
    for seed in seeds or WORLD_SEEDS:
        meta = Path(corpus.format(s=seed)) / "meta.json"
        if meta.exists():
            return str(json.loads(meta.read_text()).get("version", "")).startswith("m4-world")
    return False


def interval(values):
    """Mean and 95 % t interval over the seeds, with the t of the number of seeds (two degrees of freedom for three)."""
    values = np.asarray(values, float)
    half = 0.0
    if len(values) > 1:
        half = T_95_BY_DOF[len(values) - 1] * values.std(ddof=1) / np.sqrt(len(values))
    return {"mean": float(values.mean()), "low": float(values.mean() - half), "high": float(values.mean() + half),
            "seeds": values.tolist()}


def verdict(values):
    """As `battery.verdict`, with this module's interval."""
    one = interval(values)
    if one["low"] > 0:
        return "won"
    if one["high"] < 0:
        return "lost"
    if all(v == 0 for v in values):
        return "tied"
    return "inconclusive"


# --- the sibling of a missing or contradictory item ---


def train_keys(data):
    objects = set(data.meta["objects"])
    return {C.recipe_key(text, objects) for text in data.split("train").texts}


def sibling(data, name, row, seen):
    """The answerable sibling of one missing or contradictory item, or None. Fixed by the item and the corpus seed.

    Same number of facts and same form, one fact changed, and a recipe (facts and ask) train never tells (`seen`):
      one fact told, one missing   the told fact is replaced by a fact about the two asked objects (the same axis
                                   first, then the other); the ask stays. Answer: a side.
      two facts that contradict    one of the two is kept, the other is replaced by a fact that continues the line
                                   to a third train object (no held-out pair or triple); the ask moves to the two
                                   ends of that chain. Answer: a side.
    Returns {"text", "answer", "recipe"}. None when every candidate is a train recipe."""
    meta, split = data.meta, data.split(name)
    names, plan = meta["objects"], meta["plan"]
    facts, ask = C.read_question(split.texts[row], set(names))
    if ask[0] != "where" or len(facts) not in (1, 2):
        return None
    rng = np.random.default_rng([int(meta["seed"]), 5, C.SPLITS.index(name), int(row)])
    x, y = ask[1], ask[2]
    candidates = []  # (facts as normal (a, side, b), ask)
    if len(facts) == 1:
        (axis, _, _), = facts
        for new_axis in (axis, 1 - axis):
            for flip in rng.permutation(2):
                a, b = (x, y) if flip == 0 else (y, x)
                candidates.append(([(a, ("left", "top")[new_axis], b)], ask))
    else:
        listed = sorted(facts)
        held = {names[int(i)] for i in plan["objects_held_out"]}
        held_pairs = {frozenset(names[int(i)] for i in p) for p in plan["pairs_held_out"]}
        held_triples = {frozenset(names[int(i)] for i in t) for t in plan["triples_held_out"]}
        thirds = [o for o in names if o not in held and o not in (x, y)]
        for kept in rng.permutation(2):
            axis, p, q = listed[kept]
            for third in [thirds[i] for i in rng.permutation(len(thirds))]:
                after = bool(rng.integers(2))  # p q third, or third p q: a straight line either way
                first, last = (p, third) if after else (third, q)
                new = (q, third) if after else (third, p)
                if frozenset(new) in held_pairs or frozenset((p, q, third)) in held_triples:
                    continue
                ends = (first, last) if rng.integers(2) else (last, first)
                side = ("left", "top")[axis]
                candidates.append(([(p, side, q), (new[0], side, new[1])], ("where", *ends)))
    for new_facts, new_ask in candidates:
        recipe = (tuple(sorted(new_facts)), new_ask)
        text = W.question(int(split.form_id[row]), recipe, rng)
        order, read_ask = C.read_question(text, set(names))
        if (order, C._recipe_key_from_parts(order, read_ask)[1]) in seen:
            continue
        answer = controls.solve_text(order, read_ask)
        if answer == C.CANNOT_TELL:
            raise RuntimeError(f"the sibling of {name} row {row} is not answerable: {text!r}")
        return {"text": text, "answer": answer, "recipe": recipe}
    return None


def siblings(data, name, seen=None):
    """(rows of missing or contradictory items with a sibling, their siblings, number without one)."""
    seen = train_keys(data) if seen is None else seen
    split = data.split(name)
    rows, found, none = [], [], 0
    for row in np.flatnonzero(split.label_kind != 0):
        one = sibling(data, name, int(row), seen)
        if one is None:
            none += 1
        else:
            rows.append(int(row))
            found.append(one)
    return np.array(rows, np.int64), found, none


def tokens_of(data, texts):
    vocab = {word: i for i, word in enumerate(data.vocab)}
    return build_world.encode(texts, vocab, data.meta["token_length"])


def sibling_controls(data, name, rows, found):
    """The lazy readers of `controls` on the two halves: {reader: {sibling, missing}} for information, and the script
    solver on the siblings (it must be 1.0)."""
    split = data.split(name)
    n = len(found)
    answer_id = np.array([data.answers.index(one["answer"]) for one in found], np.int32)
    made = C.Split("siblings", tokens_of(data, [f["text"] for f in found]), answer_id, None, np.zeros(n, np.int8), None,
                   split.level[rows], split.form_id[rows], split.objects[rows], np.zeros(n, np.int8),
                   split.group[rows], [f["text"] for f in found], np.full(n, -1, np.int8))
    missing = C.Split("missing", split.tokens[rows], split.answer_id[rows], None, split.input_kind[rows], None,
                      split.level[rows], split.form_id[rows], split.objects[rows], np.zeros(n, np.int8),
                      split.group[rows], [split.texts[r] for r in rows], None)
    view = C.Corpus(data.root, data.meta, data.vocab, data.answers,
                    {"train": data.split("train"), "siblings": made, "missing": missing})
    scores = controls.lazy_scores(view)
    out = {reader: {PAIR_SIBLING: scores["siblings"].get(reader), PAIR_MISSING: scores["missing"].get(reader)}
           for reader in controls.READERS}
    return out, controls.script_scores(view)["siblings"]


# --- a scale core on the world ---


def forward(model, tokens, pictures, is_picture, steps=PICK_STEPS, chunk=512):
    """{K: head output [items, d]}, the encoder run once per item. Text and picture items alike."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    @eqx.filter_jit
    def run(model, tokens, pictures, is_picture):
        def one(text, picture, flag):
            state = model.encode(text, picture, flag)
            return jax.vmap(model.answer)(model.think(state, max(steps))[jnp.array(steps) - 1])

        return jax.vmap(one)(tokens, pictures, is_picture)

    out = []
    for i in range(0, len(tokens), chunk):
        parts = [tokens[i : i + chunk], pictures[i : i + chunk], is_picture[i : i + chunk]]
        n = len(parts[0])
        filled = [np.concatenate([p, np.zeros((chunk - n, *p.shape[1:]), p.dtype)]) for p in parts]
        out.append(np.asarray(run(model, *(jnp.asarray(f) for f in filled)))[:n])
    out = np.concatenate(out)
    return {k: out[:, i] for i, k in enumerate(steps)}


def one_seed(ckpt, corpus, seed, splits=None):
    """The answers of one checkpoint and the controls of one corpus."""
    from experiments import train_core_scale as trainer
    from jepa_play import core_scale

    root = Path(corpus)
    data = C.load(root)
    if data.meta.get("version") != VERSION:
        raise ValueError(f"{root}: version {data.meta.get('version')}, this battery scores {VERSION}")
    if data.meta["seed"] != seed:
        raise ValueError(f"{root}: meta.json says seed {data.meta['seed']}, this is seed {seed}")
    splits = list(splits or data.splits)
    for name in splits:
        if data.split(name).input_vec is None:
            raise ValueError(f"{root}/{name}.npz has no vectors; embed it (experiments/embed_world.py) or leave it "
                             f"out with --splits")
        if len(data.split(name).texts) != len(data.split(name)):
            raise ValueError(f"{root}: questions.json does not hold the texts of {name}")
    leakage = "not checked: the corpus lacks splits"
    if set(C.SPLITS) <= set(data.splits):
        C.check_leakage(data)
        leakage = "clean"

    model, config, meta = B.load_scale(ckpt, seed)
    fingerprint = trainer.fingerprint(root)
    if meta.get("fingerprint") != fingerprint:
        raise ValueError(f"{ckpt} does not record {root} as the data it was trained on")
    train = trainer.load_corpus(root, core_scale.SLOTS)
    targets = None if config.arm == j08.CONTROL else trainer.answer_targets(train)[0]

    def pick(tokens, pictures, is_picture):
        outputs = forward(model, np.asarray(tokens, np.int32), np.asarray(pictures, np.float32), np.asarray(is_picture, bool))
        return {k: j08.pick(v, targets, config.arm).astype(int) for k, v in outputs.items()}

    seen = train_keys(data)
    picked, pairs = {}, {}
    for name in splits:
        split = data.split(name)
        picked[name] = pick(split.tokens, split.input_vec, split.input_kind == 1)
        if name in PAIR_SPLITS:
            rows, found, none = siblings(data, name, seen)
            if not found:
                continue
            made = pick(tokens_of(data, [f["text"] for f in found]), np.zeros((len(found), config.dim), np.float32),
                        np.zeros(len(found), bool))
            sibling_right = np.array([data.answers.index(f["answer"]) for f in found])
            lazy, script = sibling_controls(data, name, rows, found)
            pairs[name] = {"rows": rows, "none": none, "picked": made, "right": sibling_right, "lazy": lazy,
                           "script": script, "examples": [f["text"] for f in found[:3]]}

    # the controls, over the splits asked for and train (the readers are fitted on it)
    view = C.Corpus(data.root, data.meta, data.vocab, data.answers,
                    {n: data.split(n) for n in dict.fromkeys(("train", *splits))})
    lazy = controls.lazy_scores(view)
    facts = {"arm": config.arm, "config": meta["config"], "parameters": core_scale.param_count(config),
             "step": meta["step"], "final step": meta["step"] == config.steps, "batch": meta.get("batch"),
             "corpus fingerprint": fingerprint, "leakage": leakage,
             "teacher": {"name": data.meta["teacher"], "revision": data.meta["teacher_revision"]}}
    return {"seed": seed, "data": data, "view": view, "splits": splits, "picked": picked, "pairs": pairs, "facts": facts,
            "lazy": lazy, "bars": controls.bars(view, lazy), "script": controls.script_scores(view),
            "cell controls": {name: controls.cell_scores(view, name) for name in splits}}


def scores_of(run, k):
    """{cell: {"top1", "texts", "bar", "readers"}} of one seed at K = k."""
    data, out = run["data"], {}
    for name in run["splits"]:
        split, picked = data.split(name), run["picked"][name][k]
        right = picked == split.answer_id
        rows = C.scored_rows(data, name)
        lazy = run["lazy"][name]
        out[name] = {"top1": float(right[rows].mean()), "texts": int(len(rows)), "bar": run["bars"][name][0],
                     "readers": {r: s for r, s in lazy.items() if r != "by_ask"}, "script": run["script"][name],
                     "given": {data.answers[a] if a >= 0 else "(tie)": n / len(rows)
                               for a, n in Counter(picked[rows].tolist()).most_common(4)}}
        for cell, members in C.cells(data, name).items():
            one = run["cell controls"][name][cell]
            out[f"{name} | {cell}"] = {"top1": float(right[members].mean()), "texts": int(len(members)), "bar": one["bar"],
                                       "readers": {r: s for r, s in one.items() if r not in ("bar", "n")}}
        if name in run["pairs"]:
            pair = run["pairs"][name]
            cannot = data.answers.index(C.CANNOT_TELL)
            halves = {PAIR_SIBLING: float(np.mean(pair["picked"][k] == pair["right"])),
                      PAIR_MISSING: float(np.mean(picked[pair["rows"]] == cannot))}
            for half, value in halves.items():
                # always abstaining: all of the missing half, none of the siblings
                out[f"{name} | {half}"] = {"top1": value, "texts": int(len(pair["rows"])),
                                           "bar": 1.0 if half == PAIR_MISSING else 0.0,
                                           "readers": {r: s[half] for r, s in pair["lazy"].items() if s[half] is not None}}
            out[f"{name} | {PAIR_BOTH}"] = {"top1": float(np.mean(list(halves.values()))), "texts": 2 * int(len(pair["rows"])),
                                            "bar": 0.5, "readers": {"always_abstain": 0.5}}
    return out


def world_battery(ckpt, corpus, arm=None, seeds=None, k=WORLD_K, splits=None, ready_manifest=None, comparisons=()):
    """One row per cell over seeds: the core, the bar, their paired difference, every reader beside. `ckpt` and
    `corpus` have `{s}` for the seed. A seed without a checkpoint is listed under `missing seeds`."""
    seeds = list(seeds or WORLD_SEEDS)
    if ready_manifest is not None:
        from jepa_play.readiness import preflight
        binding = preflight(ready_manifest, "world", ckpt, corpus, seeds, arm, k, WORLD_SEEDS, WORLD_SIZES,
                            comparisons)
        # A partial corpus would silently skip C.check_leakage in one_seed.
        for seed in seeds:
            meta = json.loads((Path(corpus.format(s=seed)) / "meta.json").read_text())
            if meta.get("version") != VERSION or not set(C.SPLITS) <= set(meta["splits"]):
                raise ValueError(f"{ckpt.format(s=seed)}: readiness refused: incomplete world leakage coverage")
    missing = [s for s in seeds if not Path(ckpt.format(s=s)).exists()]
    seeds = [s for s in seeds if s not in missing]
    if not seeds:
        raise FileNotFoundError(f"no checkpoint of any seed: {ckpt}")
    if k not in PICK_STEPS:
        raise ValueError(f"--k {k}: the battery reads K = {PICK_STEPS}")
    runs = [one_seed(Path(ckpt.format(s=s)), corpus.format(s=s), s, splits) for s in seeds]
    facts = [run["facts"] for run in runs]
    if arm is not None and any(f["arm"] != arm for f in facts):
        raise ValueError(f"--arm {arm}, but the checkpoints are {sorted({f['arm'] for f in facts})}")
    if any(f["config"] != facts[0]["config"] for f in facts):
        raise ValueError("the seeds do not have the same config")
    if any(run["splits"] != runs[0]["splits"] for run in runs):
        raise ValueError("the seeds do not have the same splits")
    per_k = {kk: [scores_of(run, kk) for run in runs] for kk in PICK_STEPS}
    common = [c for c in per_k[k][0] if all(c in one for one in per_k[k])]  # a rare cell may be empty in a seed
    rows = {}
    for cell in common:
        mine = [one[cell]["top1"] for one in per_k[k]]
        bars = [one[cell]["bar"] for one in per_k[k]]
        readers = set.intersection(*(set(one[cell]["readers"]) for one in per_k[k]))
        difference = np.subtract(mine, bars).tolist()
        rows[cell] = {
            "texts": [one[cell]["texts"] for one in per_k[k]], "core": interval(mine), "bar": interval(bars),
            "core minus bar": interval(difference), "verdict": verdict(difference),
            "floor only": all(b == 1.0 for b in bars),
            "controls": {r: interval([one[cell]["readers"][r] for one in per_k[k]]) for r in sorted(readers)},
            **{f"core, K={kk}": interval([one[cell]["top1"] for one in per_k[kk]]) for kk in PICK_STEPS if kk != k},
        }
        if "given" in per_k[k][0][cell]:
            rows[cell]["given"] = per_k[k][0][cell]["given"]
            rows[cell]["script, information only"] = [one[cell]["script"] for one in per_k[k]]
    return {
        **({"readiness": binding} if ready_manifest is not None else {}),
        "world": True, "core": "scale", "arm": facts[0]["arm"], "checkpoint": ckpt, "corpus": corpus,
        "seeds": seeds, "missing seeds": missing, "player": f"core, K={k}", "splits": runs[0]["splits"],
        "final step": [f["final step"] for f in facts], "batch": [f["batch"] for f in facts],
        "corpus fingerprints": [f["corpus fingerprint"] for f in facts], "leakage": [f["leakage"] for f in facts],
        "teacher": facts[0]["teacher"], "parameters": facts[0]["parameters"], "config": facts[0]["config"],
        "host supplied": ["the world corpus of experiments/build_world.py and its vocabulary and texts",
                          "the teacher's answer and picture vectors (experiments/embed_world.py)",
                          "the targets scaled by the trainer and the training configuration (M1)",
                          "the lazy readers and the bar (jepa_play/controls.py)",
                          "the sibling texts of the paired rule (experiments/world_battery.py)"],
        "cells": rows,
        "pairs": [{name: {"items": int(len(p["rows"])), "without a sibling": p["none"], "script on siblings": p["script"],
                          "examples": p["examples"]} for name, p in run["pairs"].items()} for run in runs],
        "per seed": [{"seed": run["seed"], "scores": {f"core, K={kk}": {c: {"top1": v["top1"]} for c, v in per_k[kk][i].items()}
                                                     for kk in PICK_STEPS}}
                     for i, run in enumerate(runs)],
    }


def print_world(result):
    print(f"world battery: arm {result['arm']}, seeds {result['seeds']}, parameters {result['parameters']}, {result['player']}")
    if result["missing seeds"] or result["seeds"] != WORLD_SEEDS:
        print(f"{NO_VERDICT}: seeds {result['seeds']} of {WORLD_SEEDS}")
    print(f"{'cell':52} {'core':22} {'bar':22} {'core - bar':22} verdict")
    for cell, row in result["cells"].items():
        mark = " (floor only)" if row["floor only"] else ""
        print(f"{cell[:52]:52} {B.pct(row['core']):22} {B.pct(row['bar']):22} {B.pct(row['core minus bar']):22} "
              f"{row['verdict']}{mark}")
    for seed, one in zip(result["seeds"], result["pairs"]):
        for name, pair in one.items():
            print(f"seed {seed} {name}: {pair['items']} pairs, {pair['without a sibling']} items without a sibling")


# --- the gate ---


def _by_seed(result, cell):
    return {one["seed"]: one["scores"][f"core, K={WORLD_K}"][cell]["top1"] for one in result["per seed"]}


def _difference(new, ref, cell):
    a, b = _by_seed(new, cell), _by_seed(ref, cell)
    values = [a[s] - b[s] for s in sorted(set(a) & set(b))]
    return {**interval(values), "verdict": verdict(values)} if values else None


def world_blockers(batteries):
    """Why there is no verdict. `batteries`: {role: battery or None} for new, reference, new twin, reference twin."""
    out = [f"the {role} battery is missing" for role, b in batteries.items() if b is None]
    have = {role: b for role, b in batteries.items() if b is not None}
    for role, b in have.items():
        twin, size = role.endswith("twin"), WORLD_SIZES["new" if role.startswith("new") else "reference"]
        if not b.get("world"):
            out.append(f"{role}: not a world battery")
            continue
        if b["seeds"] != WORLD_SEEDS or b.get("missing seeds"):
            out.append(f"{role}: seeds {b['seeds']}, three are needed (missing checkpoints: {b.get('missing seeds', [])})")
        if b["arm"] != (WORLD_TWIN if twin else WORLD_ARM):
            out.append(f"{role}: arm {b['arm']}, the gate is decided for {WORLD_TWIN if twin else WORLD_ARM}")
        found = {name: b["config"].get(name) for name in size}
        if found != size:
            out.append(f"{role}: {b['parameters']} parameters ({found}), the gate asks about {size}")
        if b["config"].get("thinking") != WORLD_K or b["player"] != f"core, K={WORLD_K}":
            out.append(f"{role}: not trained and read at K = {WORLD_K}")
        if b["config"].get("steps") != WORLD_STEPS or any(x != WORLD_BATCH for x in b["batch"]):
            out.append(f"{role}: budget {b['config'].get('steps')} steps at batch {b['batch']}, "
                       f"the gate asks {WORLD_STEPS} at {WORLD_BATCH}")
        if not all(b["final step"]):
            out.append(f"{role}: a checkpoint is not the last step of its budget")
        if any(x != "clean" for x in b["leakage"]):
            out.append(f"{role}: the leakage check did not run on every split")
        absent = [c for c in WORLD_CELLS if c not in b["cells"]]
        if absent:
            out.append(f"{role}: no cell {absent}")
        for seed, one in zip(b["seeds"], b["pairs"]):
            pair = one.get("eval_missing")
            if pair and pair["without a sibling"] > MAX_NO_SIBLING * (pair["items"] + pair["without a sibling"]):
                out.append(f"{role}: seed {seed} has {pair['without a sibling']} items without a sibling")
    worlds = {role: b for role, b in have.items() if b.get("world")}
    if len(worlds) > 1:
        first = next(iter(worlds.values()))
        same = lambda b, key: b[key] == first[key]
        if not all(same(b, "teacher") for b in worlds.values()):
            out.append("the batteries name different teachers")
        for b in worlds.values():
            if b["seeds"] == first["seeds"] and not same(b, "corpus fingerprints"):
                out.append("the batteries were not trained and scored on the same corpora")
                break
        free = ("width", "depth", "heads", "state", "arm", "outputs")  # what size and arm may change
        rest = [{k: v for k, v in b["config"].items() if k not in free} for b in worlds.values()]
        if any(one != rest[0] for one in rest):
            out.append("the four configurations differ in more than size and arm")
    return out


def world_outcome_of(lost, gain, above, twin, beside):
    """The one rule. `gain`: 64M - 16M on the deciding cell; `above`: 64M - bar there; `twin`: `gain` without a
    teacher; all verdicts. `lost`: floor, transfer and pair cells lost. `beside`: transfer or wording cells gained."""
    if lost:
        return FAIL_LOST
    if gain == "won" and above == "won":
        return PASS if twin == "won" else TEACHER_GAIN
    if beside:
        return BESIDE_ONLY
    if gain in ("won", "inconclusive") and above in ("won", "inconclusive"):
        return INCONCLUSIVE
    return FAIL_NO_GAIN


def world_gate(new, reference, new_twin=None, reference_twin=None):
    """The verdict of the 64M InfoNCE battery against the 16M one, with the two sizes without a teacher."""
    batteries = {"new": new, "reference": reference, "new twin": new_twin, "reference twin": reference_twin}
    blockers = world_blockers(batteries)
    out = {"outcome": NO_VERDICT, "why": blockers, "cells": {}, "twin on the deciding cell": None,
           "64M minus bar on the deciding cell": None, "lost": [], "gained beside": []}
    if new is not None and reference is not None and new.get("world") and reference.get("world"):
        roles = {"deciding": (WORLD_DECIDING,), "floor": WORLD_FLOOR, "transfer": WORLD_TRANSFER,
                 "missing pair": WORLD_PAIR, "beside": WORLD_BESIDE}
        for cell in new["cells"]:
            if cell in reference["cells"]:
                one = _difference(new, reference, cell)
                if one is not None:
                    out["cells"][cell] = {"difference": one, "roles": [r for r, c in roles.items() if cell in c]}
    if blockers:
        return out
    cells = out["cells"]
    mine = _by_seed(new, WORLD_DECIDING)
    values = [mine[s] - bar for s, bar in zip(new["seeds"], new["cells"][WORLD_DECIDING]["bar"]["seeds"])]
    above = {**interval(values), "verdict": verdict(values)}
    twin = _difference(new_twin, reference_twin, WORLD_DECIDING)
    lost = [c for c in (*WORLD_FLOOR, *WORLD_TRANSFER, *WORLD_PAIR) if cells[c]["difference"]["verdict"] == "lost"]
    beside = [c for c in (*WORLD_TRANSFER, *WORLD_BESIDE) if cells[c]["difference"]["verdict"] == "won"]
    out["outcome"] = world_outcome_of(lost, cells[WORLD_DECIDING]["difference"]["verdict"], above["verdict"],
                                      twin["verdict"], beside)
    out.update({"64M minus bar on the deciding cell": above, "twin on the deciding cell": twin, "lost": lost,
                "gained beside": beside})
    return out


def print_world_gate(result):
    detail = result["why"] or result["lost"] or result["gained beside"]
    print(f"world gate: {result['outcome']}" + (f" ({'; '.join(detail)})" if detail else ""))
    for cell in WORLD_CELLS:
        if cell in result["cells"]:
            row = result["cells"][cell]
            print(f"{cell[:52]:52} {B.pct(row['difference']):28} {row['difference']['verdict']:12} {', '.join(row['roles'])}")
    for name in ("64M minus bar on the deciding cell", "twin on the deciding cell"):
        if result[name]:
            print(f"{name}: {B.pct(result[name])} {result[name]['verdict']}")
