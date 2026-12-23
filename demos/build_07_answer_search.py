"""Build demos/07-answer-search.html: search by the predicted answer or by the question, and when to say "dunno".

    export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
    .venv/bin/python demos/build_07_answer_search.py --parts DIR --seed 0      (and 1 to 4; a few minutes each)
    .venv/bin/python demos/build_07_answer_search.py --parts DIR               (puts the page together)

DIR is any folder for files in between. Needs what experiments/answer_search.py needs and has saved: the teacher cache, .data/core,
.data/solved, .data/answer_search and notes/results/08-2-answer-search.json. The searches are made again with the code of the
experiment, because it did not save the single cosines. Nothing is trained. The build stops if what each player names, or its
decision to speak, differs from the saved ones, or if a quoted sentence no longer stands in the result note.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments import answer_search as run  # noqa: E402
from experiments import tiny_core as j08  # noqa: E402
from jepa_play.archive import NOTHING, Archive, fee, fit_confidence  # noqa: E402

OUT = Path(__file__).with_name("07-answer-search.html")
NOTE = run.RESULT.with_suffix(".md")
CORE, ASK, CLASS = run.MAIN, "question -> questions", run.CLASSIFIER
CELLS = {  # name: (level, split, sentence form or None)
    "2 | test_combination": (2, "test_combination", None),
    "3 | test_combination": (3, "test_combination", None),
    "1 | test_wording": (1, "test_wording", None),
    "2 | test_wording": (2, "test_wording", None),
    "2 | form 4": (2, "test_wording", 4),
    "3 | test_wording": (3, "test_wording", None),
    "3 | test_longer": (3, "test_longer", None),
}
DRAWN, WRONG = 12, 4  # questions per cell and seed: drawn blindly, and added because the core gets them wrong
CARDS, ANSWERS = 4, 3  # shown per search
STEPS = 100  # of the slider: this many even ones, and as many that are finer where many scores lie

# Word for word from the result note, so the page cannot claim more than the note does.
QUOTES = {
    "main": "On unseen combinations in known sentence forms, searching with the predicted answer beats searching with the question, by "
    "56 points at level 2 and 64 at level 3. But this is the core answering, not the archive helping: there are only 24 different "
    "answers, the core learned exactly these, and a plain classifier that looks up its word shows no clear difference.",
    "twins": "Question search breaks on twin cards: the same objects, placed differently. At level 3, with all twins stored, it is as bad "
    "among 100 cards as among 10,000. Without twins it is good in a small archive (96 % among 100 cards), but then size alone hurts "
    "it too (56 % among 10,000).",
    "dunno": "The core says \"dunno\" well when an answer is removed, in sentence forms it knows. So does the plain classifier with a "
    "confidence of its own; no gain from the vector is shown. In a new form the core is confidently wrong, and its confidence does not "
    "notice.",
    "passed": "Kill rule: passed.",
    "advice": "So the advice is not \"use plain RAG\". It is not \"search by predicted answer\" either: nothing here needed an archive.",
    "adds": "Claim \"searching adds something to classifying\": no.",
    "few": "With few stored cards and hardly any twins, question search is good, if the card itself is stored. It needs no training and "
    "copes with new wordings and longer chains.",
    "claim": "Claim \"knows when to say dunno\": passed, in known sentence forms only.",
    "always": "On longer chains always saying \"dunno\" would be better than the core.",
    "honest": "Honest where the cards are like the tune cards, far too sure elsewhere.",
    "read": "Distance shows whether the predicted answer is in the archive. It does not show whether the question was read correctly.",
    "threshold": "The fee works as a rule, but a threshold is only as good as the cards it was set on.",
    "cannot": "This test cannot show that search by predicted answer is useful. The facts are in the question and the core knows all the "
    "answers. A real test needs answers that the core never saw and must fetch from the archive.",
    "points": "10,000 cards are not 10,000 answers.",
    "kind": "These cards are built from twins, so ordinary text collections may be kinder to question search.",
    "single": "Question search used the single nearest card. Voting among several was not tried.",
    "hidden": "The seeds differ a lot, so a real difference could be hidden at level 3.",
}


def plain(text):
    return " ".join(text.replace("**", "").split())


# --- one seed: search again, compare with what was saved, keep what the page shows ---


def in_cell(name, table, rows):
    level, split, form = CELLS[name]
    here = (table["level"][rows] == level) & (table["split"][rows] == split) & ~table["tune"][rows]
    return here if form is None else here & (table["wording"][rows] == form)


def staircase(one, fitted, right, tune):
    """The confidence that `judge` fitted, again, because the page shows the stated chance at every score."""
    column = 2 if fitted["kind"] == "gap" else 1
    both = ("stored", "removed")
    scores = np.concatenate([one[s][column][tune] for s in both])
    outcome = np.concatenate([run.is_right(one[s], right, s)[tune] for s in both])
    confidence = fit_confidence(scores, outcome)
    if confidence.threshold() != fitted["threshold"]:
        raise ValueError("another staircase than the fitted one")
    return column, confidence


def slider(one, fitted, right, tune, cells):
    """Right and wrong answers per step of the raw score. The player speaks if its score is at least the chosen step."""
    column, confidence = staircase(one, fitted, right, tune)
    test = np.concatenate([one[s][column][~tune & (one[s][0] != NOTHING)] for s in ("stored", "removed")]).astype(float)
    line = fitted["threshold"]
    steps = np.append(np.linspace(test.min(), test.max(), STEPS + 1), np.quantile(test, np.linspace(0, 1, STEPS + 1)))
    never = np.nextafter(test.max(), np.inf)
    steps = np.unique(np.append(steps, [never, line] if test.min() <= line <= test.max() else [never]))
    result = {
        "kind": fitted["kind"], "steps": [round(float(s), 4) for s in steps],
        "line": int(np.searchsorted(steps, min(max(line, steps[0]), never))), "threshold": round(float(line), 4) if np.isfinite(line) else None,
        "stated": [round(float(c), 4) for c in confidence(steps)], "cells": {},
    }
    for name, here in cells.items():
        counts = {"n": int(here.sum())}
        for situation in ("stored", "removed"):
            named, score = one[situation][0], one[situation][column].astype(float)
            hit, speaks = run.is_right(one[situation], right, situation), here & (named != NOTHING)
            place = np.searchsorted(steps, score, "right") - 1
            counts[situation] = [np.bincount(place[speaks & some], minlength=len(steps)).tolist() for some in (hit, ~hit)]
            # The counts at the fitted line must be the decisions of the experiment.
            answered = here & (named != NOTHING) & (confidence(score) > 0.75)
            at_line = [sum(c[result["line"]:]) for c in counts[situation]]
            if at_line != [int((answered & hit).sum()), int((answered & ~hit).sum())]:
                raise ValueError(f"{name}, {situation}: the slider does not give the saved decisions at the fitted line")
        result["cells"][name] = counts
    return result


def relation(found, own):
    """How a found card relates to the card of the question. The same four kinds as in `look`."""
    objects = lambda recipe: {name for a, _, b in recipe[0] for name in (a, b)}
    if found == own:
        return 0
    if not own[0]:  # level 1 has no scenes
        return 3
    if found[0] == own[0]:
        return 1
    return 2 if objects(found) == objects(own) else 3


def classifier_outputs(table, seed):
    """As in `settle`: the saved outputs of the classifier, and those of the level 1 tune texts from the saved model."""
    outputs = np.full((len(table["texts"]), len(table["answers"])), np.nan)
    with np.load(j08.OUT / f"{j08.CONTROL}_seed{seed}.npz") as saved:
        outputs[saved["vector_rows"]] = saved["vectors"]
    aside = np.flatnonzero(table["tune"] & (table["split"] == "train"))
    outputs[aside] = run.run_saved_core(j08.CONTROL, seed, table, [table["texts"][i] for i in aside])
    return outputs


def must_be(what, found, saved):
    if abs(found - saved) > 1e-9:
        raise ValueError(f"{what}: {found} here, {saved} saved")


def one_seed(seed):
    table, stored, predicted = run.load(seed)
    outputs = classifier_outputs(table, seed)
    measured = json.loads((run.OUT / f"measures_seed{seed}.json").read_text())["levels"]
    settled = json.loads((run.OUT / f"settle_seed{seed}.json").read_text())
    rng = np.random.default_rng([seed, 7])
    texts, number, questions, sliders = [], {}, {name: [] for name in CELLS}, {}

    def text_id(text, answer):
        if (text, answer) not in number:
            number[text, answer] = len(texts)
            texts.append([text, answer])
        return number[text, answer]

    for level in (1, 2, 3):
        entries, saved = stored[level], measured[str(level)]
        rows, own, _ = run.question_rows(level, table, entries)
        right, tune = table["answer_id"][rows], table["tune"][rows]
        ids = np.array([table["answers"].index(e[2]) for e in entries])
        cells = {name: in_cell(name, table, rows) for name in CELLS if CELLS[name][0] == level}
        cells = {name: here for name, here in cells.items() if here.any()}
        train = np.flatnonzero(table["train"] & (table["level"] == level))
        players, _ = run.level_players(level, table, entries, {CORE: predicted[CORE]}, rows, train)
        searches = {}
        for player in (CORE, ASK):
            _, queries, keys = next(way for way in players[player] if way[0] == saved["centring"][player])
            archive = Archive([str(i) for i in ids], keys, [""] * len(ids), [""] * len(ids))
            searches[player] = queries, archive, run.run_search(queries, archive, own, right, saved["entries"])

        kept = np.load(run.OUT / f"named_seed{seed}_level{level}.npz")
        if not np.array_equal(kept["rows"], rows):
            raise ValueError("the saved answers belong to other rows")
        speaks, fits = {}, {}
        for size in saved["entries"]:
            for player in (CORE, ASK):
                one = {s: searches[player][2][size, s] for s in run.SITUATIONS}
                stated, fitted = run.judge(one, right, tune)
                before = saved["fitted"][f"{size} || {player}"]
                if fitted != before:
                    raise ValueError(f"{player}, {size}: fitted {fitted}, saved {before}")
                for situation in run.SITUATIONS:
                    speaks[player, size, situation] = stated[situation] > 0.75
                    if size == run.LARGEST[level] and not (
                            np.array_equal(kept[f"{player} | {situation} | named"], one[situation][0])
                            and np.array_equal(kept[f"{player} | {situation} | stated"], stated[situation].astype(np.float32))):
                        raise ValueError(f"{player}, {situation}: other answers than saved")
                    hit = run.is_right(one[situation], right, situation)
                    for name, here in cells.items():
                        key = f"{name} || {size} || {situation} || {player}"
                        if key in saved["cells"]:
                            must_be(key, float(hit[here].mean()), saved["cells"][key]["top1"])
                            must_be(key, float(fee(speaks[player, size, situation], hit)[here].mean()), saved["cells"][key]["fee"])
                fits[player, size] = fitted
                sliders[f"{level} | {size} | {player}"] = slider(one, fitted, right, tune, cells)
        one = run.with_outputs(outputs[rows], right, own, ids)
        stated, fitted = run.judge(one, right, tune)
        for name, here in cells.items():
            for situation in run.SITUATIONS:
                key = f"{name} || {situation} || all 24 answers"
                if key in settled["classifier with confidence"]:
                    hit = run.is_right(one[situation], right, situation)
                    must_be(key, float(fee(stated[situation] > 0.75, hit)[here].mean()), settled["classifier with confidence"][key]["fee"])
        sliders[f"{level} | {run.LARGEST[level]} | {CLASS}"] = {**slider(one, fitted, right, tune, cells),
                                                             "kind": {"similarity": "log odds"}.get(fitted["kind"], fitted["kind"])}

        core_right = run.is_right(searches[CORE][2][run.LARGEST[level], "stored"], right, "stored")
        for name, here in cells.items():
            some = rng.permutation(np.flatnonzero(here))
            drawn = some[:DRAWN]
            added = [i for i in some[DRAWN:] if not core_right[i]][:WRONG]
            for i in [*drawn, *added]:
                row, card = rows[i], table["cards"][table["card"][rows[i]]]
                shown = {}
                for size, count in saved["entries"].items():
                    for situation, allowed in run.masks(own[[i]], right[[i]], ids, count).items():
                        result = [int(allowed.sum()), int((allowed[0] & (ids == right[i])).sum())]
                        for player in (CORE, ASK):
                            queries, archive, found = searches[player]
                            named, similarity, gap = (column[i] for column in found[size, situation])
                            near = np.where(allowed[0], archive.similarities(queries[[i]])[0], -np.inf)
                            order = [e for e in np.argsort(-near, kind="stable") if allowed[0][e]]
                            if player == CORE:  # equal answers are equally near, so one card stands for all of them
                                order = first_of_each(order, ids)[:ANSWERS]
                            order = order[:CARDS]
                            if abs(near[order[0]] - similarity) > 1e-5:
                                raise ValueError("the shown card is not the one that was found")
                            result.append([
                                table["answers"][named], round(float(similarity), 4), round(float(gap), 4), int(speaks[player, size, situation][i]),
                                int(run.is_right(tuple(column[[i]] for column in found[size, situation]), right[[i]], situation)[0]),
                                [[text_id(entries[e][1], entries[e][2]), round(float(near[e]), 4),
                                  int((allowed[0] & (ids == ids[e])).sum()) if player == CORE else relation(entries[e][0], entries[own[i]][0])]
                                 for e in order]])
                        shown[f"{size} | {situation}"] = result
                spoken = {s: int(stated[s][i] > 0.75) for s in run.SITUATIONS}
                questions[name].append({
                    "text": table["texts"][row], "answer": card["answer"], "added": int(i in added), "miss": int(not core_right[i]),
                    "word": table["answers"][table["class"][row]], "wordSpeaks": spoken, "found": shown})
        print(f"seed {seed} level {level}: agrees with the saved answers", flush=True)
    return {"seed": seed, "texts": texts, "questions": questions, "sliders": sliders}


def first_of_each(order, ids):
    """The nearest entry of every different answer, nearest first."""
    _, first = np.unique(ids[order], return_index=True)
    return [order[k] for k in np.sort(first)]


# --- five seeds: the numbers of the saved result ---


def cell_values(runs, name, size, situation, player, key="top1"):
    """One number per seed, None where the cell does not exist. Form 4 is the mean of its two halves, which are equally large."""
    level, split, form = CELLS[name]
    keys = [name] if form is None else [f"{level} | {split} | {kind} | form {form}" for kind in ("on", "of")]
    result = []
    for one in runs:
        found = [one["levels"][str(level)]["cells"].get(f"{k} || {size} || {situation} || {player}") for k in keys]
        if any(found) and len({f["n"] for f in found}) != 1:
            raise ValueError("the halves of form 4 are not equally large")
        result.append(float(np.mean([f[key] for f in found])) if any(found) else None)
    return result


def score_rows(runs, parts, name, size):
    """What the bars show: how often each player is right, and how often it names something when the answer is gone."""
    level, result = CELLS[name][0], {}
    for situation in ("stored", "unstored"):
        get = lambda player: cell_values(runs, name, size, situation, player)
        best = [None if None in some else max(some) for some in zip(*map(get, run.QUESTION))]
        result[situation] = {CORE: get(CORE), ASK: get(ASK), "best question": best, CLASS: get(CLASS), "random": get("random entry")}
    result["removed"] = {player: cell_values(runs, name, size, "removed", player, "answered") for player in (CORE, ASK)}
    if size == run.LARGEST[level]:
        result["removed"][CLASS] = [named_at_line(part, name, CLASS) for part in parts]
    return result


def at_line(part, name, player):
    """Counts at the fitted line in the largest archive: {situation: (right, wrong)} and the number of questions."""
    level = CELLS[name][0]
    one = part["sliders"][f"{level} | {run.LARGEST[level]} | {player}"]
    if name not in one["cells"]:
        return None, None
    counts = one["cells"][name]
    return {s: [sum(c[one["line"]:]) for c in counts[s]] for s in ("stored", "removed")}, counts["n"]


def named_at_line(part, name, player):
    counts, n = at_line(part, name, player)
    return None if counts is None else sum(counts["removed"]) / n


def fee_rows(runs, parts):
    """Mean fee per question at the fitted line, largest archive: [stored, removed] per player, mean over the seeds."""
    rows = {}
    for name in CELLS:
        rows[name] = {}
        for player in (CORE, CLASS, ASK):
            fees = []
            for part in parts:
                counts, n = at_line(part, name, player)
                if counts:
                    fees.append([(counts[s][0] - 3 * counts[s][1]) / n for s in ("stored", "removed")])
            rows[name][player] = np.mean(fees, 0).tolist()
            if player != CLASS:  # the classifier was compared in `one_seed`
                for k, situation in enumerate(("stored", "removed")):
                    saved = [v for v in cell_values(runs, name, run.LARGEST[CELLS[name][0]], situation, player, "fee") if v is not None]
                    must_be(f"fee, {name}, {player}", rows[name][player][k], float(np.mean(saved)))
    return rows


def twin_rows(settled):
    result = []
    for name in ("2 | test_combination", "3 | test_combination", "3 | test_wording", "3 | test_longer"):
        sizes = ["100", "1000", run.LARGEST[CELLS[name][0]]]
        for note in ("all twins", "no twins"):
            get = lambda size, key: float(np.mean([one["twins"][f"{name} || {size} || {note}"][key] for one in settled]))
            result.append({"cell": name, "note": note, "ask": [get(s, ASK) for s in sizes], "core": [get(s, CORE) for s in sizes]})
    return result


def stated_rows(runs):
    """Stated confidence against real accuracy of the core: per cell and bin [texts, mean stated, share right]."""
    result = {}
    for name, (level, _, form) in CELLS.items():
        if form is None and level > 1:
            total = sum(np.array(one["levels"][str(level)]["cells"][f"{name} || {run.LARGEST[level]} || {s} || {CORE}"]["reliability"])
                        for one in runs for s in ("stored", "removed"))
            result[name] = [[int(n), stated / n, right / n] if n else None for n, stated, right in total]
    return result


def build_data(folder):
    result = json.loads(run.RESULT.read_text())
    runs = [json.loads((run.OUT / f"measures_seed{seed}.json").read_text()) for seed in run.SEEDS]
    settled = [json.loads((run.OUT / f"settle_seed{seed}.json").read_text()) for seed in run.SEEDS]
    parts = [json.loads((folder / f"seed{seed}.json").read_text()) for seed in run.SEEDS]
    decision = result["decision"]
    if run.slim(run.decide(runs)) != decision:
        raise ValueError("the saved measures and the saved result do not belong together")
    if not decision["kill rule passed"] or not decision["knows when to say dunno"] or decision["searching adds to classifying"]:
        raise ValueError("the result changed, so the words on this page need another look")
    five = result["settled afterwards, decides nothing"]["five seeds"]
    versus = five["infonce minus classifier with confidence, mean fee"]
    size_names = {level: list(runs[0]["levels"][str(level)]["entries"]) for level in (1, 2, 3)}
    return {
        "cells": {name: {"level": CELLS[name][0], "sizes": size_names[CELLS[name][0]]} for name in CELLS},
        "players": [CORE, ASK, CLASS],
        "bins": run.BINS,
        "runs": [{**part, "entries": {level: one["levels"][str(level)]["entries"] for level in (1, 2, 3)},
                  "centred": {level: one["levels"][str(level)]["centring"][ASK] == "centred" for level in (1, 2, 3)}} for part, one in zip(parts, runs)],
        "scores": {name: {size: score_rows(runs, parts, name, size) for size in size_names[CELLS[name][0]]} for name in CELLS},
        "fees": fee_rows(runs, parts),
        "twins": twin_rows(settled),
        "stated": stated_rows(runs),
        "form4": {key: cell_values(runs, "2 | form 4", "all", "stored", CORE, key) for key in ("top1", "stated", "answered", "fee")},
        "rules": [
            {"cell": cell, "question": decision["main minus better question baseline"][cell], "classifier": decision["main minus plain classifier"][cell],
             "fee": decision["fee"][cell]["fee"], "fee classifier": versus[f"{cell} || all 24 answers"]}
            for cell in decision["fee"]],
    }


def put_together(folder):
    note, page = plain(NOTE.read_text()), PAGE
    for name, quote in QUOTES.items():
        if quote not in note:
            raise ValueError(f"the result note no longer says: {quote}")
        if f"__{name.upper()}__" not in page:
            raise ValueError(f"the page does not use the quote {name}")
        page = page.replace(f"__{name.upper()}__", quote)
    text = json.dumps(build_data(folder), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    OUT.write_text(page.replace("__DATA__", text), encoding="utf-8")
    print(OUT.name, OUT.stat().st_size, "bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", type=Path, required=True, help="folder for the files in between")
    parser.add_argument("--seed", type=int, choices=run.SEEDS, help="search again for this seed; without it the page is put together")
    a = parser.parse_args()
    if a.seed is None:
        put_together(a.parts)
    else:
        a.parts.mkdir(parents=True, exist_ok=True)
        (a.parts / f"seed{a.seed}.json").write_text(json.dumps(one_seed(a.seed), separators=(",", ":"), allow_nan=False))


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Right, wrong or dunno</title>
<link rel="icon" href="data:,">
<style>
:root {
  --page: #f7f7f4; --panel: #ffffff; --ink: #1d2023; --soft: #565c63; --line: #d5d7d6; --edge: #858b90;
  --track: #e6e8e7; --accent: #17697a; --on-accent: #ffffff; --tint: #e3eff1; --miss: #a8391a; --on-miss: #ffffff;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #15181a; --panel: #1e2224; --ink: #e9e9e5; --soft: #a9b0b5; --line: #353b3f; --edge: #7b848a;
    --track: #32383b; --accent: #6fc0cf; --on-accent: #0e2429; --tint: #20383e; --miss: #f29b7c; --on-miss: #35130a;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 16px/1.55 system-ui, sans-serif; }
main { max-width: 1000px; margin: 0 auto; padding: 28px 16px 64px; }
h1 { font-size: 1.75rem; line-height: 1.2; margin: 0 0 4px; }
h2 { font-size: 1.35rem; line-height: 1.25; margin: 56px 0 4px; }
h3 { font-size: 1.05rem; margin: 0 0 8px; }
p { margin: 0 0 12px; max-width: 68ch; }
.soft { color: var(--soft); }
.small { font-size: .875rem; }
.gap { margin-top: 20px; }
button { font: inherit; color: var(--ink); background: var(--panel); border: 1px solid var(--edge);
  border-radius: 6px; padding: 8px 12px; min-height: 44px; cursor: pointer; }
button:hover:enabled { border-color: var(--accent); }
button:disabled { color: var(--soft); border-style: dashed; cursor: default; }
button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
.row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
.two { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 28px 32px; margin-top: 20px; }
.two > * { min-width: 0; }
.top { display: flex; justify-content: space-between; gap: 12px; align-items: baseline; }
.value { font-weight: 650; font-variant-numeric: tabular-nums; white-space: nowrap; }

#asked { border-left: 3px solid var(--accent); padding: 2px 0 2px 14px; margin: 20px 0; }
#question { font-size: 1.2rem; line-height: 1.4; margin-bottom: 6px; max-width: 60ch; }
#asked p:last-child { margin: 0; }
.verdict { font-size: 1.1rem; font-weight: 650; margin-bottom: 2px; }
.wrong { color: var(--miss); }
.card { padding: 9px 0 10px; border-top: 1px solid var(--line); }
.card .says { font-weight: 650; }
.track { position: relative; height: 8px; background: var(--track); margin: 6px 0 4px; }
.fill { height: 100%; background: var(--accent); }
.score { padding: 6px 0 10px; }
.score .track { height: 12px; }
.score .other { background: var(--edge); }
.score .bad { background: var(--miss); }
.chance { position: absolute; top: -4px; bottom: -4px; width: 2px; background: var(--ink); box-shadow: 0 0 0 1px var(--page); }

/* slider */
#curve { display: block; width: 100%; height: 150px; background: var(--panel); border: 1px solid var(--line); }
#curve path { fill: none; stroke: var(--accent); stroke-width: 2; vector-effect: non-scaling-stroke; }
#curve line { stroke: var(--edge); stroke-width: 1; vector-effect: non-scaling-stroke; }
#curve .fitted { stroke: var(--ink); stroke-width: 2; stroke-dasharray: 5 4; }
#curve .now { stroke: var(--miss); stroke-width: 2; }
.plot { padding: 0 11px; } /* half a thumb, so the lines stand above the thumb */
#line { appearance: none; -webkit-appearance: none; display: block; width: 100%; height: 44px; margin: 0; background: none; cursor: pointer; }
#line::-webkit-slider-runnable-track { height: 6px; background: var(--edge); border-radius: 3px; }
#line::-moz-range-track { height: 6px; background: var(--edge); border-radius: 3px; }
#line::-webkit-slider-thumb { -webkit-appearance: none; width: 22px; height: 22px; margin-top: -8px; border-radius: 50%; background: var(--accent); border: 2px solid var(--page); }
#line::-moz-range-thumb { width: 18px; height: 18px; border-radius: 50%; background: var(--accent); border: 2px solid var(--page); }
.ends { display: flex; justify-content: space-between; gap: 16px; }
.key { display: inline-block; width: 22px; border-top: 2px solid var(--accent); vertical-align: middle; margin-right: 5px; }
.key.fitted { border-top: 2px dashed var(--ink); }
.key.now { border-color: var(--miss); }
.key.zero { border-top: 1px solid var(--edge); }
.stack { display: flex; height: 26px; margin: 6px 0; background: var(--track); }
.stack .right { background: var(--accent); }
.stack .bad { background: var(--miss); }
.stack .none { background: var(--track); }
.counts { display: flex; flex-wrap: wrap; gap: 2px 18px; font-variant-numeric: tabular-nums; }
.dot { display: inline-block; width: 12px; height: 12px; margin-right: 6px; border: 1px solid var(--edge); vertical-align: -1px; }
.dot.right { background: var(--accent); }
.dot.bad { background: var(--miss); }
.dot.none { background: var(--track); }
#total { margin: 18px 0 12px; padding: 12px; background: var(--panel); border: 1px solid var(--edge); border-radius: 6px; }
#total p { margin: 0 0 4px; }
#total .big { font-size: 1.25rem; font-weight: 650; font-variant-numeric: tabular-nums; }

.scroll { overflow-x: auto; margin: 16px 0; }
table { border-collapse: separate; border-spacing: 0; font-size: .875rem; width: 100%; }
caption { text-align: left; font-weight: 650; padding-bottom: 6px; }
th, td { padding: 7px 8px; border-bottom: 1px solid var(--line); text-align: right; vertical-align: bottom; font-variant-numeric: tabular-nums; }
th:first-child { text-align: left; }
tbody th { font-weight: 400; }
.wide { min-width: 720px; }
.wide th:first-child { position: sticky; left: 0; background: var(--page); min-width: 130px; }
blockquote { margin: 0 0 12px; padding: 2px 0 2px 14px; border-left: 3px solid var(--accent); max-width: 68ch; }
li { max-width: 66ch; margin-bottom: 6px; }
ul { padding-left: 22px; margin: 0 0 12px; }
code { overflow-wrap: anywhere; }
@media (min-width: 850px) { .narrow { display: none; } }
@media (max-width: 760px) {
  .two { grid-template-columns: minmax(0, 1fr); }
  h2 { margin-top: 44px; }
  .row { gap: 6px; }
  button { padding: 7px 10px; }
  .cells { display: grid; grid-template-columns: 1fr 1fr; }
  .cells button { font-size: .875rem; line-height: 1.3; text-align: left; }
  th, td { padding: 7px 5px; }
}
</style>
</head>
<body>
<main>
<h1>Right, wrong or dunno</h1>
<p>Pick a test question, take its right answer out of the archive, and see whether the search still names something. One search uses an answer guessed by a small
  trained network, the core; the other uses the question itself. The core goes wrong most often in sentence form 4.</p>

<section aria-label="One question">
  <h3 class="gap">Kind of question</h3>
  <div class="row cells" role="group" aria-label="Kind of question"></div>
  <div class="two" style="margin-top:0; gap: 0 32px">
    <div>
      <h3>Cards in the archive</h3>
      <div class="row sizes" role="group" aria-label="Cards in the archive"></div>
    </div>
    <div>
      <h3>Training run</h3>
      <div class="row runs" role="group" aria-label="Training run"></div>
      <p class="small soft" id="run-note"></p>
    </div>
  </div>
  <h3>What the archive holds</h3>
  <div class="row situations" role="group" aria-label="What the archive holds"></div>
  <div id="asked" aria-live="polite">
    <p class="small soft" id="which"></p>
    <p id="question"></p>
    <p id="answer"></p>
    <p class="small soft" id="holds"></p>
  </div>
  <div class="row">
    <button id="another">Next question</button>
    <button id="failure">Next one the core gets wrong</button>
  </div>
  <div class="two">
    <div id="by-core"></div>
    <div id="by-question"></div>
  </div>
  <p id="by-class" class="gap"></p>
</section>
<p class="soft small">A cosine of 1 means the same direction. Compare cosines within one list, not between the two searches or between runs. "Speaks" means: its score is over the line that was fitted on practice cards.
  A right answer brings 1 point, "dunno" 0, a wrong one costs 3.</p>

<h2>Who is who</h2>
<ul>
  <li><strong>The archive</strong> is a list of cards, each a question with its answer. Level 1 cards are learned pairs, level 2 cards a scene with two
    objects, level 3 cards a chain of facts whose answer is left, right or "cannot tell".</li>
  <li><strong>Search by predicted answer:</strong> a small trained network, the core (the arm "infonce" of step 6), turns the question into a guess of the answer's
    vector. The archive is searched for the closest <em>answer</em>.</li>
  <li><strong>Search by the question:</strong> no training. The finished teacher model turns the question into a vector, and the archive is searched for the
    closest stored <em>question</em>. Its answer is taken over.</li>
  <li><strong>The plain classifier</strong> is the same small network, trained without a teacher to pick one of 24 words. It does not search,
    it only looks whether its word is in the archive. It is the one to beat if the archive is to be of any use.</li>
</ul>
<p>__POINTS__ Level 3 has 3 different answers, level 2 has 20, and the core learned all of them. So for the predicted answer a big archive is no harder than a small one.</p>

<h2>Not only this question: all of them</h2>
<p id="all-intro"></p>
<div class="row cells" role="group" aria-label="Kind of question"></div>
<div class="row sizes" role="group" aria-label="Cards in the archive"></div>
<div class="row situations" role="group" aria-label="What the archive holds"></div>
<div id="scores"></div>
<p class="small soft" id="scores-note"></p>

<h2>How sure must it be before it speaks?</h2>
<p>Move the slider. Each question is asked twice, once with its card stored and once with the right answer taken out. To the left the player speaks
  more often, to the right it says "dunno" more often.</p>
<div class="row" id="players" role="group" aria-label="Who answers"></div>
<div class="row cells" role="group" aria-label="Kind of question"></div>
<div class="two" style="margin-top:0; gap: 0 32px">
  <div class="row sizes" role="group" aria-label="Cards in the archive"></div>
  <div class="row runs" role="group" aria-label="Training run"></div>
</div>
<p class="small soft" id="only-largest"></p>
<div class="plot"><svg id="curve" viewBox="0 0 1000 150" preserveAspectRatio="none" role="img"></svg></div>
<input id="line" type="range" min="0" step="1" aria-label="Score needed before it speaks">
<div class="ends small soft"><span>always speaks</span><span>never speaks</span></div>
<p class="small"><span class="key"></span>mean fee per question &nbsp; <span class="key fitted"></span>line fitted on practice cards &nbsp;
  <span class="key now"></span>your line &nbsp; <span class="key zero"></span>fee 0, always "dunno" &nbsp; <span class="soft" id="axis"></span></p>
<div class="row"><button id="to-fitted">Back to the fitted line</button></div>
<p id="now" aria-live="polite"></p>
<div class="two" id="stacks"></div>
<div id="total"></div>
<p class="small soft" id="hindsight"></p>
<p class="small soft">Your line decides nothing: in the experiment the line was fitted on practice cards alone. The slider only counts saved answers. Its steps are
  finer where many scores lie, so it is not an even scale.</p>

<h3 class="gap">All kinds of questions at the fitted line</h3>
<p>Mean fee per question, largest archive, mean of the training runs (five, for sentence form 4 four). Always saying "dunno" gets 0. The best possible is 1.00 with the card stored, 0.00 with the answer
  taken out and 0.50 for both together.</p>
<p class="small soft narrow">Swipe the tables sideways to see all columns.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of fees"><table id="fees" class="wide"></table></div>
<blockquote>__CLAIM__</blockquote>
<blockquote>__ALWAYS__</blockquote>
<p>The classifier's columns were worked out after an outside check, when the results were known. They decide nothing. About them the note says: "__HIDDEN__"</p>

<h2>What came out</h2>
<p>Quoted from <code>notes/results/08-2-answer-search.md</code>. The "core" is the network behind the predicted answer. The "kill rule" was fixed before the first real search.</p>
<blockquote><strong>__MAIN__</strong></blockquote>
<blockquote><strong>__TWINS__</strong></blockquote>
<blockquote><strong>__DUNNO__</strong></blockquote>
<blockquote>__PASSED__ [...] __ADVICE__</blockquote>
<blockquote>__ADDS__</blockquote>
<div class="scroll" tabindex="0" role="region" aria-label="Table of the rules"><table id="rules" class="wide"></table></div>
<p class="small soft">Largest archive, mean difference over five training runs and its 95 % interval. The kill rule needed the whole interval in the first column above zero, in both rows.
  The last column was added afterwards and decides nothing.</p>

<h2>Where question search breaks: twins and size</h2>
<p>A twin is a card with other facts about the same objects: "the star is left of the ball" and the reverse. Here the archive was filled on purpose with all twins of a
  question, or with none. The question's own card is always there. Added after the outside check, so it decides nothing.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of twins and size"><table id="twins" class="wide"></table></div>
<p class="small soft" id="twins-note"></p>
<blockquote>__FEW__</blockquote>
<blockquote>__KIND__</blockquote>

<h2>Where the core breaks: sure and wrong</h2>
<p>Form 4 is "on the left is the ball, on the right is the star. name the thing on the left." In four of the five runs the core never saw this form in training. Search by
  predicted answer, own card stored, all level 2 questions in this form:</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of sentence form 4"><table id="form4"></table></div>
<p>Below: what it states, and how often it is right. Half of the questions have their answer taken out. All five runs together, largest archive.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of stated confidence"><table id="stated" class="wide"></table></div>
<p class="small soft">Each cell: percent right, and the number of questions. The core speaks above 75 %, so in the last three rows. To pay off, it must be right there in more than 75 %.</p>
<blockquote>__HONEST__</blockquote>
<blockquote>__READ__</blockquote>
<blockquote>__THRESHOLD__</blockquote>

<h2>What this does not show</h2>
<blockquote>__CANNOT__</blockquote>
<blockquote>__SINGLE__</blockquote>
<p>The cards are toy data, made by code. The five runs are five trainings, each with its own cards.</p>
<p class="small soft">Built by <code>demos/build_07_answer_search.py</code> with the search code of the experiment, <code>experiments/answer_search.py</code> and
  <code>jepa_play/archive.py</code>, and <code>notes/results/08-2-answer-search.json</code>. The build stops if any named answer or decision to speak in the largest archive differs from
  the saved ones, or if scores and fees in the smaller ones do. Runs 1 to 5 are the seeds 0 to 4 of the note. Of each kind and run the page holds 12 questions drawn blindly and up to 4
  more that the core gets wrong; all scores count every test question,
  except the ones whose text is letter for letter the stored one (about 5 %).</p>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const [CORE, ASK, CLASS] = data.players;
const cellNames = Object.keys(data.cells);
const labels = {
  "2 | test_combination": "Level 2, new combinations", "3 | test_combination": "Level 3, new combinations", "1 | test_wording": "Level 1, new wording",
  "2 | test_wording": "Level 2, new wording", "2 | form 4": "Level 2, sentence form 4", "3 | test_wording": "Level 3, new wording", "3 | test_longer": "Level 3, longer chains",
};
const situations = { stored: "Its own card is in", unstored: "Only other cards with this answer", removed: "Right answer taken out" };
const playerNames = { [CORE]: "Search by predicted answer", [ASK]: "Search by the question", [CLASS]: "Plain classifier, word looked up" };
const state = { cell: "3 | test_combination", size: "10000", run: 0, situation: "stored", player: CORE, index: 0, step: 0 };

const count = n => n.toLocaleString("en");
const percent = share => (100 * share).toFixed(1) + " %";
const signed = x => (x <= -0.005 ? "\u2212" : x >= 0.005 ? "+" : "") + Math.abs(x).toFixed(2);
const cosine = x => x.toFixed(4).replace("-", "\u2212");
const mean = list => list.reduce((a, b) => a + b, 0) / list.length;
const add = list => list.reduce((a, b) => a + b, 0);
const run = () => data.runs[state.run];
const cell = () => data.cells[state.cell];
const largest = () => cell().sizes[cell().sizes.length - 1];
const hasCell = i => data.runs[i].questions[state.cell].length > 0;
const sliderOf = (player, size) => run().sliders[`${cell().level} | ${size} | ${player}`];

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

/* ---------- buttons ---------- */
function choices(selector, names, key) { // names: () => [[value, text, disabled]]
  const boxes = [...document.querySelectorAll(selector)];
  const draw = () => boxes.forEach(box => {
    const old = [...box.children];
    names().forEach(([value, text, disabled], i) => {
      const button = old[i] || box.appendChild(make("button"));
      button.textContent = text;
      button.disabled = Boolean(disabled);
      button.setAttribute("aria-pressed", state[key] === value);
      button.onclick = () => { state[key] = value; show(key); };
    });
    old.slice(names().length).forEach(button => button.remove());
  });
  return draw;
}
const sizeText = size => count(run().entries[cell().level][size]) + (size === largest() && cell().level < 3 ? " (all)" : "");
const drawButtons = [
  choices(".cells", () => cellNames.map(name => [name, labels[name]]), "cell"),
  choices(".sizes", () => cell().sizes.map(size => [size, sizeText(size)]), "size"),
  choices(".runs", () => data.runs.map((_, i) => [i, String(i + 1), !hasCell(i)]), "run"),
  choices(".situations", () => Object.entries(situations), "situation"),
  choices("#players", () => data.players.map(name => [name, playerNames[name]]), "player"),
];

/* ---------- one question ---------- */
const relations = ["its own card", "same facts, another question", "twin: same objects, other facts", "other objects"];

function cardRow([text, near, extra], player) {
  const [question, answer] = run().texts[text], row = make("div", undefined, "card"), top = make("div", undefined, "top");
  top.append(make("span", `"${answer}"`, "says"), make("span", cosine(near), "value"));
  const track = make("div", undefined, "track"), fill = make("div", undefined, "fill");
  fill.style.width = 100 * Math.max(near, 0) + "%";
  track.append(fill);
  const kind = cell().level === 1 && extra === 3 ? "another card" : relations[extra];
  const note = player === CORE ? (extra === 1 ? "The only card with this answer." : `One of ${count(extra)} cards with this answer, all equally close.`)
    : kind[0].toUpperCase() + kind.slice(1) + ".";
  row.append(top, track, make("div", question, "small"), make("div", note, "small soft"));
  return row;
}

function panel(box, title, player, found) {
  const [named, similarity, gap, speaks, hit, cards] = found, fit = sliderOf(player, state.size);
  const verdict = make("p", `Closest: "${named}". `, "verdict");
  verdict.append(make("span", hit ? "Right." : "Wrong.", hit ? "" : "wrong"));
  const outcome = make("p", speaks ? `It speaks: "${named}", ${hit ? "+1 point." : "\u22123 points."}` : 'It says "dunno", 0 points.');
  const score = fit.kind === "gap" ? gap : similarity;
  const what = fit.kind === "gap" ? "lead over the closest other answer" : "cosine of the closest card";
  const line = fit.threshold === null ? "On practice cards no line paid off, so it never speaks."
    : `Its score here is the ${what}: ${cosine(score)}. The line is at ${cosine(fit.threshold)}.`;
  const measured = player === CORE || run().centred[cell().level]
    ? `Cosines after the average training ${player === CORE ? "answer" : "question"} was taken away, so about 0 means unrelated.`
    : "Cosines of the plain vectors. Here even unrelated questions have a high cosine, so look at the order.";
  box.replaceChildren(make("h3", title), verdict, outcome, make("p", `${line} ${measured}`, "small soft"), ...cards.map(card => cardRow(card, player)));
}

function showQuestion() {
  const list = run().questions[state.cell], one = list[state.index];
  const [entries, right, byCore, byQuestion] = one.found[`${state.size} | ${state.situation}`];
  $("which").textContent = `Question ${state.index + 1} of ${list.length} on this page` +
    (one.added ? ". Not drawn blindly: added because the core gets it wrong with the largest archive." : ", drawn blindly.");
  $("question").textContent = one.text;
  $("answer").replaceChildren("Right answer: ", make("strong", one.answer));
  $("holds").textContent = right ? `The archive holds ${count(entries)} cards, ${count(right)} with the right answer. A card picked at random is right in ${percent(right / entries)}.`
    : `The archive holds ${count(entries)} cards, none with the right answer. Only "dunno" is right here.`;
  panel($("by-core"), "Closest answers to the predicted answer", CORE, byCore);
  panel($("by-question"), "Closest stored questions to the question", ASK, byQuestion);
  $("run-note").textContent = state.cell === "2 | form 4" ? "Run 3 had this form in its training, so it is not new there." : "";
  let words = `The plain classifier, without searching, picks "${one.word}", which is ${one.word === one.answer ? "right" : "wrong"}. `;
  if (state.size !== largest()) words += "When it speaks was worked out for the largest archive only.";
  else if (one.wordSpeaks[state.situation]) words += `It speaks, ${one.word === one.answer && state.situation !== "removed" ? "+1 point." : "\u22123 points."}`;
  else words += 'With its own confidence, and after a look whether the word is in the archive, it says "dunno", 0 points.';
  $("by-class").textContent = words;
  const misses = list.filter(q => q.miss).length;
  $("failure").disabled = misses === 0;
  $("failure").textContent = misses ? "Next one the core gets wrong" : "With the card in, the core gets all of these right";
}

$("another").onclick = () => { state.index = (state.index + 1) % run().questions[state.cell].length; showQuestion(); };
$("failure").onclick = () => {
  const list = run().questions[state.cell];
  do state.index = (state.index + 1) % list.length; while (!list[state.index].miss);
  showQuestion();
};

/* ---------- all questions ---------- */
function scoreRow(title, perRun, kind, chance) {
  const known = perRun.filter(x => x !== null), value = mean(known);
  const row = make("div", undefined, "score"), top = make("div", undefined, "top");
  top.append(make("span", title), make("span", percent(value), "value"));
  const track = make("div", undefined, "track"), fill = make("div", undefined, "fill " + kind);
  fill.style.width = 100 * value + "%";
  track.append(fill);
  if (chance !== undefined) {
    const line = make("div", undefined, "chance");
    line.style.left = `calc(${100 * chance}% - 1px)`;
    track.append(line);
  }
  row.append(top, track, make("div", "Run by run: " + perRun.map(x => x === null ? "not new there" : (100 * x).toFixed(1)).join(", "), "small soft"));
  return row;
}

function showScores() {
  const now = data.scores[state.cell][state.size][state.situation];
  if (state.situation === "removed") {
    $("all-intro").textContent = "The right answer is gone. How often does each one name something all the same? Every one of these is a mistake, so lower is better. Mean of the training runs.";
    $("scores").replaceChildren(...data.players.filter(name => now[name]).map(name => scoreRow(playerNames[name], now[name], "bad")));
    $("scores-note").textContent = 'At the line fitted on practice cards. The lazy way to get 0 here is to say "dunno" always; the slider below shows what that costs.' +
      (now[CLASS] ? " The classifier's row was added afterwards and decides nothing." : " For the classifier this was worked out for the largest archive only.");
    return;
  }
  const chance = mean(now.random.filter(x => x !== null));
  $("all-intro").textContent = "How often is the closest card right, if everyone must answer? Mean of the training runs.";
  $("scores").replaceChildren(
    scoreRow(playerNames[CORE], now[CORE], "", chance), scoreRow(playerNames[ASK], now[ASK], "", chance),
    scoreRow("Best of three question searches (the score to beat for the kill rule)", now["best question"], "other", chance),
    scoreRow("Plain classifier, its word looked up (the score to beat for the archive)", now[CLASS], "other", chance));
  $("scores-note").textContent = `The upright line is a card picked at random: ${percent(chance)}. The three question searches compare the question with stored questions, with stored answers, ` +
    "and by plain words; the best one counts in each run." +
    (cell().level > 1 ? " Small archives also hold fewer twins (see further down), so the size buttons do not show size alone." : "") + (state.cell.includes("combination") ? "" : " The kill rule looked at new combinations only.");
}

/* ---------- slider: counting saved answers ---------- */
let sums; // {situation: [right from step i on, wrong from step i on]}
const sliderSize = () => state.player === CLASS ? largest() : state.size;
const fit = () => sliderOf(state.player, sliderSize());
const fromHere = list => { const out = [...list]; for (let i = out.length - 2; i >= 0; i--) out[i] += out[i + 1]; return out; };
const points = (situation, i) => sums[situation][0][i] - 3 * sums[situation][1][i];
const asked = () => fit().cells[state.cell].n;
const meanFee = i => (points("stored", i) + points("removed", i)) / (2 * asked());
const scoreText = i => i === fit().steps.length - 1 ? "above every score" : cosine(i === fit().line && fit().threshold !== null ? fit().threshold : fit().steps[i]);

function openSlider() {
  const one = fit(), counts = one.cells[state.cell];
  sums = { stored: counts.stored.map(fromHere), removed: counts.removed.map(fromHere) };
  $("line").max = one.steps.length - 1;
  state.step = one.line;
  $("only-largest").textContent = state.player === CLASS && state.size !== largest() ? `For the classifier this was worked out for the largest archive only, so ${sizeText(largest())} cards are used here.` : "";
  const kinds = { similarity: "cosine of the closest card", gap: "lead over the closest other answer", "log odds": "log odds of its word" };
  $("axis").textContent = `Score: ${kinds[one.kind]}, from ${cosine(one.steps[0])} to ${cosine(one.steps[one.steps.length - 1])}.`;
  showSlider();
}

function showSlider() {
  const one = fit(), last = one.steps.length - 1, i = state.step, n = asked();
  const fees = one.steps.map((_, k) => meanFee(k)), low = Math.min(-0.25, ...fees), high = 0.55;
  const x = k => 1000 * k / last, y = fee => 146 - 142 * (fee - low) / (high - low);
  const parts = [["line", { x1: 0, x2: 1000, y1: y(0), y2: y(0) }], ["path", { d: "M" + fees.map((fee, k) => `${x(k).toFixed(1)} ${y(fee).toFixed(1)}`).join("L") }],
    ["line", { class: "fitted", x1: x(one.line), x2: x(one.line), y1: 0, y2: 150 }], ["line", { class: "now", x1: x(i), x2: x(i), y1: 0, y2: 150 }]];
  $("curve").replaceChildren(...parts.map(([tag, given]) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(given).forEach(([name, value]) => node.setAttribute(name, value));
    return node;
  }));
  $("curve").setAttribute("aria-label", `Mean fee for every place of the slider, from ${signed(fees[0])} when it always speaks to 0 when it never does. The thin level line is a fee of 0. Now ${signed(fees[i])}.`);
  $("line").value = i;
  $("line").setAttribute("aria-valuetext", `${scoreText(i)}${i === one.line ? ", the fitted line" : ""}, mean fee ${signed(fees[i])}`);
  $("to-fitted").disabled = i === one.line;
  $("now").textContent = i === last ? "The line is above every score, so it never speaks." + (one.threshold === null ? " On practice cards no line paid off." : "")
    : `It speaks from a score of ${scoreText(i)}${i === one.line ? ", the line fitted on practice cards" : ""}. On practice cards a score like this was right in ${percent(one.stated[i])}.`;
  $("stacks").replaceChildren(...["stored", "removed"].map(situation => {
    const [right, wrong] = sums[situation].map(list => list[i]), none = n - right - wrong;
    const box = make("div"), stack = make("div", undefined, "stack"), words = make("div", undefined, "counts");
    for (const [name, number, text] of [["right", right, "right"], ["none", none, "dunno"], ["bad", wrong, "wrong"]]) {
      const part = make("div", undefined, name), item = make("span");
      part.style.width = 100 * number / n + "%";
      stack.append(part);
      item.append(make("span", undefined, "dot " + name), `${count(number)} ${text}`);
      words.append(item);
    }
    box.append(make("h3", situation === "stored" ? "Own card stored" : "Right answer taken out"), stack, words,
      make("p", `Fee: ${count(points(situation, i)).replace("-", "\u2212")} points for ${count(n)} questions. ` +
        (situation === "stored" ? `Best possible ${count(n)}.` : "Best possible 0, by never speaking."), "small soft"));
    return box;
  }));
  const right = sums.stored[0][i], wrong = sums.stored[1][i] + sums.removed[1][i];
  $("total").replaceChildren(
    make("p", `Fee total: ${count(right - 3 * wrong).replace("-", "\u2212")} points`, "big"),
    make("p", `${count(right)} right, minus 3 times ${count(wrong)} wrong. That is ${signed(fees[i])} per question asked, over ${count(2 * n)}.`),
    make("p", 'Always "dunno": 0. Best possible: +0.50 per question, because half of the answers are gone.', "small soft"));
  const best = fees.indexOf(Math.max(...fees));
  $("hindsight").textContent = `Seen only afterwards: the best place on this slider for these questions gives ${signed(fees[best])} per question (score ${scoreText(best)}); the fitted line gives ${signed(fees[one.line])}.` +
    (best === last ? " Never speaking is the best it can do." : "");
}
$("line").oninput = event => { state.step = Number(event.target.value); showSlider(); };
$("to-fitted").onclick = () => { state.step = fit().line; showSlider(); $("line").focus(); };

/* ---------- start ---------- */
function show(changed) {
  if (!cell().sizes.includes(state.size)) state.size = largest();
  if (!hasCell(state.run)) state.run = 0;
  if (changed === "cell" || changed === "run") state.index = 0;
  drawButtons.forEach(draw => draw());
  showQuestion();
  showScores();
  if (changed !== "situation") openSlider();
}
show("cell");

/* ---------- tables ---------- */
function table(box, title, head, rows) {
  const line = make("tr"), thead = make("thead"), tbody = make("tbody");
  line.append(...head.map(text => { const cell = make("th", text); cell.scope = "col"; return cell; }));
  thead.append(line);
  for (const [first, ...cells] of rows) {
    const row = make("tr"), name = make("th", first);
    name.scope = "row";
    row.append(name, ...cells.map(text => make("td", text)));
    tbody.append(row);
  }
  box.replaceChildren(make("caption", title), thead, tbody);
}
const short = { [CORE]: "Predicted answer", [CLASS]: "Classifier", [ASK]: "Question" };
table($("fees"), "Mean fee per question", ["Questions", ...[CORE, CLASS, ASK].flatMap(name => [`${short[name]}: stored`, "taken out", "both"])],
  cellNames.map(name => [labels[name], ...[CORE, CLASS, ASK].flatMap(player => { const two = data.fees[name][player]; return [...two, mean(two)].map(signed); })]));
const interval = (gap, scale, digits) => {
  const say = x => (x < 0 ? "\u2212" : "") + Math.abs(scale * x).toFixed(digits);
  return `${say(gap.mean)} (${say(gap.low)} to ${say(gap.high)})`;
};
table($("rules"), "Search by predicted answer, compared", ["Questions", "Minus best question search, points", "Minus plain classifier, points", "Mean fee, stored and taken out", "Mean fee minus classifier's"],
  data.rules.map(one => [labels[one.cell], interval(one.question, 100, 1), interval(one.classifier, 100, 1), interval(one.fee, 1, 3), interval(one["fee classifier"], 1, 3)]));
table($("twins"), "Percent right, mean of five training runs", ["Questions", "Search by the question: 100 cards", "1,000 cards", "largest", "Predicted answer: largest", "Random card: largest"],
  data.twins.map(one => {
    const sizes = data.cells[one.cell].sizes, random = data.scores[one.cell][sizes[sizes.length - 1]].stored.random;
    return [`${labels[one.cell]}, ${one.note}`, ...one.ask.map(x => (100 * x).toFixed(1)), (100 * one.core[2]).toFixed(1), (100 * mean(random)).toFixed(1)];
  }));
$("twins-note").textContent = `"Largest" is every level 2 card of the run, about 2,830, or 10,000 at level 3. The random card is for the archive as drawn. In the archives further up, small ones hold few twins and large ones hold many, so there the two causes are mixed.`;
const four = data.form4, runsText = list => list.map(x => x === null ? "trained" : (100 * x).toFixed(0) + " %");
const random4 = data.scores["2 | form 4"].all.stored;
table($("form4"), "Sentence form 4, run by run", ["", ...data.runs.map((_, i) => "Run " + (i + 1))], [
  ["Right", ...runsText(four.top1)], ["Stated chance", ...runsText(four.stated)], ["Speaks", ...runsText(four.answered)],
  ["Fee per question", ...four.fee.map(x => x === null ? "trained" : signed(x))],
  ["Best question search, right", ...runsText(random4["best question"])], ["Classifier, right", ...runsText(random4[CLASS])], ["Random card, right", ...runsText(random4.random)]]);
const statedCells = Object.keys(data.stated), edges = data.bins.map(x => Math.round(100 * Math.min(x, 1)));
table($("stated"), "Stated chance against real accuracy, search by predicted answer", ["Stated", ...statedCells.map(name => labels[name])],
  edges.slice(0, -1).map((low, b) => [`${low} to ${edges[b + 1]} %`, ...statedCells.map(name => { const one = data.stated[name][b]; return one ? `${(100 * one[2]).toFixed(0)} % of ${count(one[0])}` : "none"; })]));
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
