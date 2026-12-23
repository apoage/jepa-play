"""Build demos/06-tiny-core.html: answer a test card, then see what the trained toddlers, the control and the lazy players say.

    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python demos/build_06_tiny_core.py

Needs the saved answers in .data/core (made by experiments/tiny_core.py) and .data/solved (experiments/solved_toddler.py), and the
saved results notes/results/tiny-core.json and 08-1-solved-toddler.json. Nothing is trained and no model is run. The cards are the
same random sample as in demo 04. The build stops if the answers do not add up to the saved scores, if a shown cosine does not lead
to the saved answer, or if a quoted sentence no longer stands in the result note.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "demos")]

import build_04_solved_toddler as demo04  # noqa: E402
from build_02_ladder import png  # noqa: E402
from build_04_solved_toddler import KINDS, five, ladder_rows, plain, quiz, read_seed, spread, unit  # noqa: E402
from experiments import solved_toddler as j07  # noqa: E402
from experiments import tiny_core as run  # noqa: E402
from jepa_play.cards.ladder import CANNOT_TELL, ON, WORDINGS_2, WORDINGS_3  # noqa: E402
from jepa_play.cards.shapes import OBJECTS, draw_object  # noqa: E402

OUT = Path(__file__).with_name("06-tiny-core.html")
NOTE = run.RESULT.with_suffix(".md")
ARMS = [*run.TEACHER_ARMS, run.CONTROL]
MAIN = f"trained, K={run.COMMON['thinking']}"
START = f"untrained, K={run.COMMON['thinking']}"
CLOSEST = 5
ROUNDING = 1e-4  # of a cosine or share

# Word for word from the result note, so the page cannot claim more than the note does.
QUOTES = {
    "main": "In sentence forms it knows from training, the tiny core does what the matrix solves could not: it answers \"what is on the "
    "left?\" on unseen pairs almost without a mistake, and combines two facts about unseen triples most of the time. It does not chain "
    "facts: on longer chains every arm is below a lazy reader of the end facts.",
    "new_forms": "In new sentence forms this does not hold. One new form at level 2 is mostly answered with the wrong object, and at "
    "level 3 no arm is reliably above a reader of one fact.",
    "no_teacher": "The same network trained on plain answer numbers, without any teacher, shows no clear difference from the arms. So this "
    "shows that training helps, not that the teacher or JEPA does.",
    "passed": "Kill rule: passed, in 9 of 9 comparisons (three arms, three unseen-combination cells): above J07 and above the strongest "
    "lazy player, both intervals above zero.",
    "narrow": "Level 2 is clear for all arms. On new triples only InfoNCE is clear. MSE and MSE + SIGReg pass narrowly there: the seeds "
    "differ so much that leaving out almost any one of them loses the pass.",
    "known_only": "These cells use the sentence forms of training, so the kill rule says nothing about new forms.",
    "hides": "Level 2: the average of 81 to 86 % hides a systematic mistake.",
    "reason": "A reason that fits, not proven: most trained forms say the object first and its side after it, so the core may tie an "
    "object to the side words that follow it. Knowing two other forms with the side first did not help: 8 (\"left: A. right: B.\") "
    "and 18 (\"on the left you get the A, ...\") are trained in every seed.",
    "other_forms": "Form 4 is not the only failure: the control gets 2 % in form 6 (seed 2) and 1 % in form 15 (seed 3), sigreg 22 % in "
    "form 12 (seed 0). Those wrong answers are mostly neither of the two objects.",
    "untested": "New triples in new forms were not tested.",
    "breaks": "On longer chains the core often breaks altogether: 22 % (mse), 15 % (sigreg), 4 % (infonce) and 9 % (control) of its "
    "answers there name an object, which is never right at level 3. On triples this never happens.",
    "agree": "The scores on \"both end facts agree\" are above the lazy readers' 0 %, but they are no sign of chaining: the same models "
    "fail the easier long chains.",
    "length": "Three facts are still new there, so no cause is proven.",
    "loop": "The answer is nearly settled after one step, so the encoder does the work and the loop is close to decoration. It stays stable "
    "at K = 8. This does not say that a loop cannot help: nothing in the training asked for step-by-step work.",
    "collapse": "No collapse, also without SIGReg. Fixed targets may be the reason; no run without them was made. The std looks healthy "
    "while the rank is only 10 to 19 of 256, so the std alone would mislead.",
    "waits": "MSE sits at the average level 3 answer for a long time (error exactly that of the average vector until about step 8,000), "
    "then leaves it at a different moment in each seed. InfoNCE leaves earlier.",
    "weak": "They generalise badly; the end of training did not cut them short (looked at afterwards).",
    "between": "Between the arms nothing is settled.",
    "shaky": "Differences of 20 points between single runs at level 3 mean little.",
    "space": "Nothing here speaks for the teacher's space. The control has no teacher and no difference was shown. That is not proof of "
    "\"equally good\"",
    "deduction": "No deduction claim. A triple needs both facts, and combining them carries over from 120 trained triples to new ones, in "
    "known sentence forms only. Chains of three and four facts do not work.",
    "weak_spot": "New sentence forms are now the weak spot, at level 2 because of whole forms that fail and at level 3 in general. At level "
    "1 the solved toddler and the word counter are still better.",
}


def points(gap):
    return f"{100 * gap['mean']:+.1f} ({100 * gap['low']:+.1f} to {100 * gap['high']:+.1f})"


# --- the saved answers of one seed ---


def add_arms(data, seed, saved):
    """Put the answers of the four trained models beside those of J07, and compare them with the saved scores."""
    cards, names, owner, right = data["cards"], data["names"], data["owner"], data["right"]
    with np.load(j07.OUT / f"predictions_seed{seed}.npz") as file:
        truth, mean = file["answer_vectors"], file["mean_answer"]
    targets = unit(truth - mean)
    data["arms"], data["start"] = {}, {}
    for arm in ARMS:
        with np.load(run.OUT / f"{arm}_seed{seed}.npz") as file:
            rows = file["vector_rows"]
            if file["texts"][rows].tolist() != data["texts"] or file["answers"].tolist() != names or not np.array_equal(file["answer_id"][rows], right):
                raise ValueError(f"seed {seed}, {arm}: saved for other cards")
            if not np.allclose(file["mean"], mean, rtol=0, atol=1e-12):
                raise ValueError(f"seed {seed}, {arm}: another average answer than J07")
            guess = file["vectors"].astype(float)
            data["picked"][arm], data["start"][arm] = file[MAIN][rows].astype(int), file[START][rows].astype(int)
        if arm == run.CONTROL:  # it has no vector, only 24 numbers; shown as shares that add up to one
            share = np.exp(guess - guess.max(1, keepdims=True))
            score = share / share.sum(1, keepdims=True)
        else:
            score = unit(guess) @ targets.T  # the vectors are already centred
        # Saved with 16 bits, so two answers can tie that did not tie before. The saved answer must share the highest value.
        mine = np.take_along_axis(score, data["picked"][arm][:, None], 1)[:, 0]
        if (score.max(1) - mine > ROUNDING).any():
            raise ValueError(f"seed {seed}, {arm}: the shown numbers do not lead to the saved answers")
        ties = int((score.argmax(1) != data["picked"][arm]).sum())
        if ties:
            print(f"seed {seed}, {arm}: {ties} ties from 16-bit saving, settled by the saved answer")
        data["arms"][arm] = score
        for cell, here in data["rows"].items():
            for name, picked in ((MAIN, data["picked"][arm]), (START, data["start"][arm])):
                found, score_ = (picked[here] == right[here]).mean(), saved["scores"][f"{arm}, {name}"][cell]["top1"]
                if abs(found - score_) > 1e-9:
                    raise ValueError(f"seed {seed}, {arm}, {cell}: {found} here, but {score_} in {run.RESULT.name}")
    if not all(np.array_equal(data["start"]["mse"], data["start"][arm]) for arm in run.TEACHER_ARMS):
        raise ValueError("the teacher arms do not share their start")
    # The average vector of each level, measured like the answers.
    data["average"] = {}
    for level in (1, 2, 3):
        train = [names.index(c["answer"]) for c in cards if c["level"] == level and c["split"] == "train"]
        data["average"][level] = (unit((truth[train].mean(0) - mean)[None]) @ targets.T)[0]
    print(f"seed {seed}: trained answers agree with {run.RESULT.name}", flush=True)


def closest(data, arm, row):
    """[answer, cosine or share, place] of the closest answers, and of the right one if it is further down."""
    picked = data["picked"][arm][row]
    order = [picked, *(i for i in np.argsort(-data["arms"][arm][row], kind="stable").tolist() if i != picked)]
    order = [int(i) for i in order]
    places = sorted({*range(CLOSEST), order.index(data["right"][row])})
    return [[order[p], round(float(data["arms"][arm][row, order[p]]), 3), p + 1] for p in places]


def cards_of(data, cell, rng):
    """The random sample of demo 04, with the answers of the trained models added."""
    owner, names, cards = data["owner"], data["names"], data["cards"]
    here = data["rows"][cell]
    row_of = {data["texts"][r]: int(r) for r in here}
    if len(row_of) != len(here):
        raise ValueError(f"{cell}: a text stands twice")
    result = []
    for one in quiz(data, cell, rng):
        row = row_of[one["text"]]
        card = cards[owner[row]]
        one["toddler"] = [[answer, cosine, place] for answer, cosine, _, place in one["toddler"]]
        one["step"] = one["step"][0][0]
        one["start"] = {"arms": int(data["start"]["mse"][row]), run.CONTROL: int(data["start"][run.CONTROL][row])}
        one.update({arm: closest(data, arm, row) for arm in ARMS})
        one["average"] = round(float(data["average"][card["level"]][data["right"][row]]), 3)
        one["form"] = card["wordings"][card["questions"].index(one["text"])]
        if "twin" in one:
            twin = row_of[one["twin"]["text"]]
            one["twin"].update({arm: int(data["picked"][arm][twin]) for arm in ARMS})
        if one["habit"]:
            same = here
            if card["level"] == 2:
                same = np.array([r for r in here if j07.objects_of(cards[owner[r]]) == j07.objects_of(card)])
            ids = [names.index(name) for name in one["habit"]["names"]]
            one["habit"].update({arm: [int((data["picked"][arm][same] == i).sum()) for i in ids] for arm in ARMS})
            # Fair shares can still be all wrong, so the right ones are counted too.
            one["habit"]["hits"] = {who: int((data["picked"][who][same] == data["right"][same]).sum()) for who in (*ARMS, "toddler")}
        result.append(one)
    return result


def slips(data, seed):
    """Every wrong text of the trained models on new pairs, "on"."""
    here = data["rows"][j07.NEW_PAIR]
    return [[f"Set {seed + 1}", arm, data["texts"][r], data["names"][data["picked"][arm][r]], data["names"][data["right"][r]]]
            for arm in ARMS for r in here if data["picked"][arm][r] != data["right"][r]]


# --- tables from the saved result ---


def example(name):
    """A held-out sentence form, filled in the same way every time."""
    kind, number = name.split(" | wording ")
    if kind == "3":
        fact, glue, ask = WORDINGS_3[int(number)]
        told = glue.join(fact.format(a=a, of="left of", b=b) for a, b in (("ball", "star"), ("star", "tree")))
        return f"{told}. {ask.format(x='ball', y='tree')}"
    scene, on, of = WORDINGS_2[int(number)]
    scene = scene.format(a="ball", b="star", of_a="left of", a_on=ON["left"], b_on=ON["right"], a_side="left", b_side="right")
    return f"{scene} {on.format(on=ON['left']) if kind == '2 on' else of.format(of='left of', ref='star')}"


def nearest_by_form(data):
    """How often the nearest training question is right in each held-out form: {"2 on | wording 4": share}."""
    result = {}
    for kind, cell in (("2 on", "2 | test_wording | on"), ("2 of", "2 | test_wording | of"), ("3", "3 | test_wording")):
        here, hits = data["rows"][cell], {}
        for row in here:
            card = data["cards"][data["owner"][row]]
            form = card["wordings"][card["questions"].index(data["texts"][row])]
            hits.setdefault(form, []).append(data["picked"]["nearest"][row] == data["right"][row])
        result.update({f"{kind} | wording {form}": (len(hit), round(float(np.mean(hit)), 4)) for form, hit in hits.items()})
    return result


def forms(result, nearest):
    """kind -> per set: one row per held-out form, with the shares of the arms and of the nearest training question."""
    after = result["afterwards"]["arms"]
    table = {}
    for i in range(len(run.SEEDS)):
        rows = {arm: after[arm]["seeds"][i]["new wordings"] for arm in ARMS}
        for name in rows["mse"]:
            kind, number = name.split(" | wording ")
            texts, lazy = nearest[i][name]
            if texts != rows["mse"][name]["texts"]:
                raise ValueError(f"set {i + 1}, {name}: {texts} texts here, but {rows['mse'][name]['texts']} in {run.RESULT.name}")
            table.setdefault(kind, [[] for _ in run.SEEDS])[i].append({
                "nearest": lazy,
                "form": int(number), "example": example(name), "texts": rows["mse"][name]["texts"],
                "right": {arm: rows[arm][name]["right"] for arm in ARMS},
                "wrong": {arm: rows[arm][name].get("the other object", rows[arm][name].get("an object")) for arm in ARMS},
            })
    return table


def ladder(result, old):
    """The rows of demo 04 with the trained models beside them."""
    runs, rows = result["seeds"], ladder_rows(old)
    for row, (cell, _, _) in zip(rows, KINDS, strict=True):
        for a, b in zip(runs, old["seeds"], strict=True):
            if a["lazy"][cell] != b["lazy"][cell] or a["texts"][cell] != b["texts"][cell]:
                raise ValueError(f"{cell}: the lazy players of the two results differ")
        top = lambda player: [one["scores"][player][cell]["top1"] for one in runs]
        row["ways"] = {way: row["ways"][way][j07.MAIN] for way in demo04.WAYS}
        row["ways"].update({arm: five(top(f"{arm}, {MAIN}")) for arm in ARMS})
        row["start"] = {"arms": spread(top(f"mse, {START}")), run.CONTROL: spread(top(f"{run.CONTROL}, {START}"))}
        del row["gaps"]
        decided = {arm: result["decision"]["cells"].get(f"{cell} || {arm}") for arm in ARMS}
        if decided["mse"]:
            if abs(decided["mse"]["bar"] - row["best"]["mean"]) > 1e-12:
                raise ValueError(f"the bar shown for {cell} is not the planned one")
            row["gaps"] = {arm: {"J07": points(one["minus J07"]), "lazy": points(one["minus lazy"]), "passed": one["passed"]} for arm, one in decided.items()}
            row["decides"] = cell in run.DECIDING
    return rows


def curves(result):
    """What was written down during training, eleven looks per run. Practice cards are the tune cards."""
    runs = result["seeds"]
    steps = [look["step"] for look in runs[0]["runs"]["mse"]["log"]]
    logs = {arm: [one["runs"][arm]["log"] for one in runs] for arm in ARMS}
    if any([look["step"] for look in log] != steps for of_arm in logs.values() for log in of_arm):
        raise ValueError("the runs were not looked at in the same steps")
    get = {
        **{f"tune {g}": (lambda look, g=g: look["tune top1"][g]) for g in ("2 on", "2 of", "3")},
        **{f"train {g}": (lambda look, g=g: look["train top1"][g]) for g in ("2 on", "2 of", "3")},
        "rank": lambda look: look["effective rank"], "std": lambda look: look["std mean"], "std min": lambda look: look["std min"],
    }
    bars = {}
    for group, cell, players in (("2 on", "2 | tune | on", ["word_bag", "word_bag_kind", "commonest", "coin"]),
                                 ("2 of", "2 | tune | of", ["word_bag", "word_bag_kind", "commonest", "coin"]),
                                 ("3", "3 | tune", ["word_bag", "commonest", "one_fact"])):
        bars[group] = {"chance": runs[0]["lazy"][cell]["chance"], "lazy": [round(max(one["lazy"][cell][p] for p in players), 4) for one in runs]}
    return {"steps": steps, "bars": bars,
            "values": {key: {arm: [[round(f(look), 4) for look in log] for log in logs[arm]] for arm in ARMS} for key, f in get.items()}}


def tables(result):
    runs = result["seeds"]
    top = lambda player, cell: [one["scores"][player][cell]["top1"] for one in runs]
    lazy = lambda player, cell: 100 * np.mean([one["lazy"][cell][player] for one in runs])
    triple, longer = "3 | test_combination, new triple", "3 | test_longer"
    apart = [[name, *(spread(top(f"{arm}, {MAIN}", cell)) for arm in ARMS), *(f"{lazy(p, cell):.1f}" for p in ("one_fact", "end_facts"))] for cell, name in (
        (f"{triple} | answer left or right", "Three objects, left or right"), (f"{triple} | answer cannot tell", "Three objects, cannot tell"),
        (f"{longer} | answer left or right", "Longer, left or right"), (f"{longer} | answer cannot tell", "Longer, cannot tell"),
        (f"{longer} | answer cannot tell, end facts agree", "Longer, cannot tell, both end facts agree"),
        (f"{longer} | length 4", "Four objects, all"), (f"{longer} | length 5", "Five objects, all"))]
    thinking = [[f"{name}, {title}", *(f"{100 * np.mean(top(f'{arm}, trained, K={k}', cell)):.1f}" for k in run.KS), f"{lazy(bar, cell):.1f}"]
                for cell, name, bar in ((triple, "Three objects", "one_fact"), (f"{longer} | length 4", "Four objects", "end_facts"),
                                        (f"{longer} | length 5", "Five objects", "end_facts"))
                for arm, title in zip(ARMS, ("squared error", "with SIGReg", "InfoNCE", "control"))]
    who = [*(f"{arm}, {MAIN}" for arm in ARMS), "J07 toddler", "J07 step", f"mse, {START}", "perfect"]
    follows = [[title, *(f"{100 * np.mean([one['follows'][j07.NEW_PAIR][p][key] for one in runs]):.1f}" for p in who)] for key, title in (
        ("favourite share", "Answers that are the favourite of their pair"),
        ("answer changes, same scene text", "Answer changes when the opposite side is asked, same scene text"))]
    seeds = result["afterwards"]["arms"]
    weak = [[title, *(f"{100 * a:.0f} / {100 * b:.0f}" for a, b in seeds[arm]["level 3 at the end, training and tune"])]
            for arm, title in zip(ARMS, ("Squared error", "With SIGReg", "InfoNCE", "Control"))]
    gaps = [[title, *(points(seeds[arm]["3, new wording, minus one fact"]) for arm in ARMS)] for title in ("Minus the one-fact reader",)]
    return {"apart": apart, "thinking": thinking, "follows": follows, "weak": weak, "gaps": gaps,
            "control_gap": points(result["afterwards"]["new triple, infonce minus control"]),
            "wrong_of": sum(s["texts, new pair, on"] for s in seeds["mse"]["seeds"])}


def check_words(result):
    """The page is written around this outcome. Another outcome needs other words."""
    decision = result["decision"]
    if len(decision["cells passed"]) != 9 or decision["comparisons"] != 9 or any(c["chains facts"] for c in decision["claims"].values()):
        raise ValueError("the result changed, so the words on this page need another look")
    if any(one["3, new wording, minus one fact"]["low"] > 0 for one in result["afterwards"]["arms"].values()):
        raise ValueError("an arm is now above the one-fact reader in new forms, so the words need another look")


def build_data():
    result, old = json.loads(run.RESULT.read_text()), json.loads(j07.RESULT.read_text())
    check_words(result)
    sets, wrong, nearest, names = [], [], [], None
    for i, seed in enumerate(run.SEEDS):
        data = read_seed(seed, old["seeds"][i])
        add_arms(data, seed, result["seeds"][i])
        names = names or data["names"]
        if names != data["names"]:
            raise ValueError("the answers differ between seeds")
        rng = np.random.default_rng(seed)  # as in demo 04, so the cards are the same
        sets.append([cards_of(data, cell, rng) for cell, _, _ in KINDS])
        wrong += slips(data, seed)
        nearest.append(nearest_by_form(data))
    counted = {arm: sum(s["wrong texts, new pair, on"] for s in result["afterwards"]["arms"][arm]["seeds"]) for arm in ARMS}
    if counted != {arm: sum(row[1] == arm for row in wrong) for arm in ARMS}:
        raise ValueError("the wrong texts are not those that were counted")
    return {
        "names": names, "sets": sets, "kinds": ladder(result, old), "forms": forms(result, nearest), "curves": curves(result),
        "choices": {level: [names.index(a) for a in answers] for level, answers in (
            (1, sorted({card["answer"] for card in run.make_ladder(0) if card["level"] == 1})), (2, sorted(OBJECTS)), (3, ["left", "right", CANNOT_TELL]))},
        "icons": {name: png(draw_object(name, 64)) for name in OBJECTS}, "wrong": wrong, "tables": tables(result),
    }


def main():
    note, page = plain(NOTE.read_text()), PAGE
    for name, quote in QUOTES.items():
        if quote not in note:
            raise ValueError(f"the result note no longer says: {quote}")
        page = page.replace(f"__{name.upper()}__", quote)
    text = json.dumps(build_data(), separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    OUT.write_text(page.replace("__DATA__", text), encoding="utf-8")
    print(OUT.name, OUT.stat().st_size, "bytes")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>The first toddler who went to school</title>
<link rel="icon" href="data:,">
<style>
:root {
  --page: #f7f7f4; --panel: #ffffff; --ink: #1d2023; --soft: #565c63; --line: #d5d7d6; --edge: #858b90;
  --track: #e6e8e7; --accent: #17697a; --on-accent: #ffffff; --tint: #e3eff1; --lazy: #858b90; --miss: #a8391a;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #15181a; --panel: #1e2224; --ink: #e9e9e5; --soft: #a9b0b5; --line: #353b3f; --edge: #7b848a;
    --track: #32383b; --accent: #6fc0cf; --on-accent: #0e2429; --tint: #20383e; --lazy: #7b848a; --miss: #f29b7c;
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
.wrong { color: var(--miss); font-weight: 650; }
.gap { margin-top: 24px; }
button, select { font: inherit; color: var(--ink); background: var(--panel); border: 1px solid var(--edge);
  border-radius: 6px; padding: 8px 12px; min-height: 44px; cursor: pointer; }
button:hover:enabled, select:hover { border-color: var(--accent); }
button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
button:disabled { cursor: default; color: var(--soft); border-color: var(--line); }
button.main { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
[tabindex="-1"]:focus { outline: none; }
.row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
.row > span { align-self: center; }
label { display: block; font-size: .875rem; margin-bottom: 12px; }
select { display: block; width: 100%; margin-top: 2px; text-overflow: ellipsis; }
.two { display: grid; grid-template-columns: minmax(0, 6fr) minmax(0, 5fr); gap: 40px; margin-top: 20px; }

/* the card */
#question { font-size: 1.25rem; line-height: 1.45; margin: 12px 0 16px; overflow-wrap: anywhere; }
#choices { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 6px; }
#choices.few { grid-template-columns: repeat(3, minmax(0, 1fr)); }
#choices button { padding: 4px 2px; font-size: .85rem; }
#choices.few button { font-size: 1rem; }
#choices .picked { border: 2px solid var(--ink); color: var(--ink); }
#choices .truth { background: var(--tint); border: 2px solid var(--accent); color: var(--ink); font-weight: 650; }
#result { margin-top: 20px; }
.line { display: flex; align-items: center; flex-wrap: wrap; gap: 4px; margin: 0 0 12px; }
.line.stack { flex-direction: column; align-items: flex-start; }
.line span { text-align: center; font-size: .78rem; width: 62px; }
.line .asked { font-weight: 650; }
.line img { display: block; width: 40px; height: 40px; margin: 0 auto 2px; }
.line .asked img { outline: 3px solid var(--accent); }
.near { display: grid; grid-template-columns: 116px minmax(0, 1fr) 52px; gap: 4px 10px; align-items: center; font-size: .9rem; margin: 0 0 12px; }
.near > :nth-child(3n) { text-align: right; font-variant-numeric: tabular-nums; }
.near .track { margin: 0; }
.near .top1 { font-weight: 650; }

/* bars */
.score { padding: 8px 0 6px; }
.score.bar { background: var(--tint); margin: 0 -10px; padding: 8px 10px 6px; border-radius: 6px; }
.top { display: flex; justify-content: space-between; gap: 12px; align-items: baseline; }
.value { font-weight: 650; font-variant-numeric: tabular-nums; white-space: nowrap; }
.tag { font-size: .8rem; font-weight: 650; }
.track { position: relative; height: 12px; background: var(--track); margin: 6px 0 4px; border-radius: 0 4px 4px 0; }
.fill { height: 100%; background: var(--lazy); border-radius: 0 4px 4px 0; }
.model .fill { background: var(--accent); }
.chance { position: absolute; top: -4px; bottom: -4px; width: 2px; background: var(--ink); box-shadow: 0 0 0 1px var(--panel); }
.seed { position: absolute; top: 50%; width: 8px; height: 8px; margin: -4px 0 0 -4px; border-radius: 50%; background: var(--panel); border: 2px solid var(--ink); }

#ladder { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 32px 40px; margin-top: 16px; }

.scroll { overflow-x: auto; margin: 16px 0; }
table { border-collapse: collapse; font-size: .875rem; width: 100%; }
caption { text-align: left; font-weight: 650; padding-bottom: 6px; }
caption span { position: sticky; left: 0; display: inline-block; max-width: calc(100vw - 32px); }
th, td { padding: 7px 8px; border-bottom: 1px solid var(--line); text-align: right; vertical-align: bottom; font-variant-numeric: tabular-nums; }
th:first-child { text-align: left; }
tbody th { font-weight: 400; }
.wide td:nth-child(2), .wide td:nth-child(3) { white-space: nowrap; }
#everyone th { text-align: left; }
.scroll th:first-child { position: sticky; left: 0; background: var(--page); min-width: 150px; }
.wide { min-width: 960px; }
.middle { min-width: 660px; }
#everyone td { text-align: left; }
#everyone th, #everyone td { vertical-align: top; }
blockquote { margin: 0 0 12px; padding: 2px 0 2px 14px; border-left: 3px solid var(--accent); max-width: 68ch; }
dl { margin: 0; }
dt { font-weight: 650; margin-top: 12px; }
dd { margin: 0; max-width: 68ch; }
@media (min-width: 850px) { .narrow { display: none; } }
@media (max-width: 760px) {
  .two { grid-template-columns: minmax(0, 1fr); gap: 28px; }
  #ladder { grid-template-columns: minmax(0, 1fr); }
  h2 { margin-top: 44px; }
  #choices { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  #choices button { font-size: .8rem; }
  .near { grid-template-columns: 108px minmax(0, 1fr) 48px; gap: 4px 8px; }
  .scroll th:first-child { min-width: 120px; max-width: 150px; }
}

/* only on this page */
:root { --mse: #257de0; --sigreg: #f47230; --infonce: #00b894; --classes: #6a4ce2; }
@media (prefers-color-scheme: dark) { :root { --mse: #338ced; --sigreg: #e76624; --infonce: #00a888; --classes: #9887ef; } }
.key { display: inline-block; width: 26px; height: 10px; margin-right: 6px; vertical-align: middle; overflow: visible; }
.key line, .curve { fill: none; stroke-width: 2.5; }
.mse { stroke: var(--mse); }
.sigreg { stroke: var(--sigreg); stroke-dasharray: 9 4; }
.infonce { stroke: var(--infonce); stroke-dasharray: 2 4; stroke-linecap: round; }
.classes { stroke: var(--classes); stroke-dasharray: 10 4 2 4; }
circle.mse, circle.sigreg, circle.infonce, circle.classes { stroke: var(--page); stroke-width: 2; stroke-dasharray: none; }
circle.mse { fill: var(--mse); } circle.sigreg { fill: var(--sigreg); } circle.infonce { fill: var(--infonce); } circle.classes { fill: var(--classes); }
#charts { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 24px; margin: 8px 0; }
#charts svg { display: block; width: 100%; height: auto; cursor: pointer; touch-action: pan-y; }
#charts text { font-size: 13px; fill: var(--soft); }
.grid { stroke: var(--line); }
.now { stroke: var(--ink); stroke-width: 1.5; }
.level { stroke: var(--edge); stroke-width: 1.5; stroke-dasharray: 4 3; }
input[type=range] { display: block; width: 100%; height: 44px; margin: 0; accent-color: var(--accent); }
.legend { display: flex; flex-wrap: wrap; gap: 4px 20px; font-size: .875rem; margin: 0 0 8px; padding: 0; list-style: none; }
td { white-space: nowrap; }
td.text, th.text { text-align: left; white-space: normal; }
td.text { min-width: 200px; }
#rule td.text { min-width: 100px; white-space: nowrap; }
#rule th:first-child { min-width: 120px; }
#rule th, #rule td { padding-left: 5px; padding-right: 5px; }
#wrong td.text { min-width: 0; }
#everyone td:nth-child(3), #opposite td:nth-child(4), #all td:nth-child(8) { white-space: normal; }
#forms th:first-child { min-width: 0; }
#forms td:nth-child(2) { white-space: normal; }
#everyone td:last-child { text-align: right; }
#opposite th, #opposite td { text-align: left; vertical-align: top; }
.form { margin: 0 0 12px; padding: 8px 12px; background: var(--tint); border-radius: 6px; }
@media (max-width: 760px) { #charts { grid-template-columns: minmax(0, 1fr); } }
</style>
</head>
<body>
<main>
<h1>The first toddler who went to school</h1>
<p>Pick a level and a test card, answer it yourself, then see what four trained toddlers, the solved one and the lazy players say.</p>

<div id="levels" class="row" role="group" aria-label="Level"></div>
<div id="kinds" class="row" role="group" aria-label="Kind of card"></div>

<section class="two" aria-label="One card">
  <div>
    <div class="row" id="sets" role="group" aria-label="Card set"></div>
    <label>Card <select id="card"></select></label>
    <div class="row">
      <button id="next">Next card</button>
      <button id="failure"></button>
      <button id="form4"></button>
    </div>
    <p id="question" tabindex="-1"></p>
    <div id="choices" role="group" aria-label="Your answer"></div>
    <div id="result" tabindex="-1"></div>
  </div>
  <div>
    <h3>Scores on this kind of card</h3>
    <p class="small soft" id="new"></p>
    <div id="scores"></div>
    <p class="small soft" id="legend"></p>
  </div>
</section>

<p class="gap">All four trained toddlers are the <strong>same small network</strong> (1.3 million numbers), trained on question texts for 40,000 steps. They
  differ in what school rewards. <strong>Squared error</strong>: come close to the vector that a finished text model, the teacher, has for the right answer.
  <strong>Squared error + SIGReg</strong>: the same, plus a push that keeps the inner states spread out. <strong>InfoNCE</strong>: pick the right answer vector among
  others. <strong>The control</strong> never meets the teacher: it only learns answer numbers 1 to 24. The <strong>solved toddler</strong> is the one from
  demo 04, a few matrix solves instead of training; its sister, the step, starts from the teacher's own numbers for the question. All pick one of the same 24 answers.</p>

<h2>What came out</h2>
<p>Quoted from <code>notes/results/tiny-core.md</code>. "J07" is the solved toddler or its sister, the step, whichever is better. "Seed" 0 to 4 are the sets 1 to 5 here. The
  "arms" mse, sigreg and infonce are squared error, squared error + SIGReg and InfoNCE.</p>
<blockquote><strong>__MAIN__</strong></blockquote>
<blockquote><strong>__NEW_FORMS__</strong></blockquote>
<blockquote><strong>__NO_TEACHER__</strong></blockquote>
<p>The kill rule was fixed before the first trained toddler was scored on a test card. To pass, at least one arm had to be above J07 and above the strongest
  lazy player on at least one of three kinds of unseen combinations.</p>
<blockquote>__PASSED__ [...] __NARROW__ [...] __KNOWN_ONLY__</blockquote>
<p class="small soft narrow">Swipe the tables sideways to see all columns.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of the kill rule"><table id="rule" class="wide"></table></div>
<p class="small soft">"Lazy" is the strongest lazy player. An interval that lies above zero in both rows passes. The control and the longer chains are shown, but could not save the rule.</p>

<h2>Where it breaks: a new way to say it</h2>
<p>Every set keeps 6 of 20 sentence forms per level away from training. The scenes and facts in them are known. Everything in this part was
  <strong>looked at afterwards and decides nothing</strong>.</p>
<blockquote>__HIDES__</blockquote>
<p>Form 4 is "on the left is the ball, on the right is the star. name the thing on the left." It is new in four of the five sets.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of sentence form 4"><table id="four" class="middle"></table></div>
<blockquote>__REASON__</blockquote>
<blockquote>__OTHER_FORMS__</blockquote>
<h3 class="gap">All new forms, one by one</h3>
<div class="row" id="form-kinds" role="group" aria-label="Kind of question"></div>
<div class="row" id="form-sets" role="group" aria-label="Set of forms"></div>
<div class="scroll" tabindex="0" role="region" aria-label="Table of new sentence forms"><table id="forms" class="wide"></table></div>
<p class="small soft" id="form-note"></p>
<div class="scroll" tabindex="0" role="region" aria-label="Level 3 in new forms against one fact"><table id="gaps" class="middle"></table></div>
<blockquote>__UNTESTED__</blockquote>

<h2>Where it breaks: longer chains</h2>
<p>Trained on three objects, tested on four and five. Two lazy players stand beside the scores: one reads one fact, the other the two end facts.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of level 3 taken apart"><table id="apart" class="wide"></table></div>
<blockquote>__BREAKS__</blockquote>
<blockquote>__AGREE__</blockquote>
<p>Many longer chains are also longer texts than any in training. The shorter ones do badly too (looked at afterwards), but the note adds: "__LENGTH__"</p>

<h2>School days</h2>
<p>Move the slider through training, or click in a chart. Each run was looked at eleven times, from step 0 on, with practice cards: new pairs and new
  threesomes in known sentence forms, never the test cards. The settings were chosen on the practice cards of set 1.</p>
<div class="row" id="curve-groups" role="group" aria-label="Kind of practice card"></div>
<div class="row" id="curve-sets" role="group" aria-label="Which runs"></div>
<label><strong id="step-name"></strong><input type="range" id="step" min="0" max="10" step="1" value="0" aria-label="Training step"></label>
<ul class="legend" id="curve-legend"></ul>
<div id="charts"></div>
<div class="scroll" tabindex="0" role="region" aria-label="Table of this step"><table id="look" class="wide"></table></div>
<p class="small soft"><strong>Effective rank</strong>: how many directions the 256 inner numbers really use. <strong>Standard deviation</strong>: how much each inner number
  varies between questions, on average; near zero would mean that all questions look the same inside.</p>
<blockquote>__WAITS__</blockquote>
<blockquote>__COLLAPSE__</blockquote>
<h3 class="gap">Some runs learned their lessons but not the subject</h3>
<div class="scroll" tabindex="0" role="region" aria-label="Table of training and practice cards"><table id="weak" class="middle"></table></div>
<p>About the weak runs in this table the note says: "__WEAK__" It also warns: "__SHAKY__"</p>

<h2>The ladder</h2>
<p>All test cards, five sets, each with its own training. A circle is one set, the bar is their mean. Did school get past the lazy player?</p>
<div class="row" id="ladder-levels" role="group" aria-label="Level of the ladder"></div>
<div id="ladder"></div>
<p class="small soft gap">The upright line is chance: one divided by the number of different answers at the level. The number after ± is the standard
  deviation over the five sets. 100.0 is rounded; every wrong answer on a new pair is listed further down. The strongest lazy score is the best one of each set; its name is the player that is best on average.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of all scores"><table id="all" class="wide"></table></div>
<p class="small soft">The lazy column also counts "nearest training question", a player the note's table leaves out. It is higher only where just the wording is new at
  levels 2 ("on the left?") and 3. No comparison of the kill rule changes.</p>
<blockquote>__BETWEEN__</blockquote>
<p id="control-gap"></p>

<h2>Does the answer follow the question?</h2>
<p>The solved toddler had a favourite object in each pair and mostly named it whatever was asked. New pairs, "what is on the left?", mean of five sets:</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of favourites"><table id="follows" class="wide"></table></div>
<p id="wrong-intro"></p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of wrong texts"><table id="wrong" class="middle"></table></div>

<h2>Does thinking longer help?</h2>
<p>The network runs the same thinking block four times. Here it was run 1, 2, 4 or 8 times after training.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of thinking steps"><table id="thinking" class="middle"></table></div>
<blockquote>__LOOP__</blockquote>

<h2>What this does not show</h2>
<blockquote>__SPACE__ [...]</blockquote>
<blockquote>__DEDUCTION__</blockquote>
<blockquote>__WEAK_SPOT__</blockquote>

<h2>Who are the lazy players?</h2>
<dl>
  <dt>Average vector</dt><dd>Gives the mean of the training answers of the level, whatever the question.</dd>
  <dt>Commonest answer</dt><dd>Always gives the answer that was most common in training at that level.</dd>
  <dt>Word counter</dt><dd>Learns which words go with which answer, but never sees the order of the words. The second version learned only from the same
    kind of question.</dd>
  <dt>Nearest training question</dt><dd>Copies the answer of the training question that shares the most words and word pairs.</dd>
  <dt>Coin flip</dt><dd>Level 2, "what is on the left?". Picks one of the two objects in the scene. Its score is worked out, not played.</dd>
  <dt>Name the other one</dt><dd>Level 2, "what is left of the ball?". Names the object that is not in the question. Always right.</dd>
  <dt>One fact</dt><dd>Level 3. Finds the fact about the object you are asked for and repeats its side.</dd>
  <dt>Two end facts</dt><dd>Level 3. Reads the facts about the two objects in the question and skips those in between.</dd>
</dl>

<h2>How far to trust this</h2>
<p>The cards are toy data, made by code, and text only. The answers and scores are the saved ones of the real experiment. The cards you can pick are the same random sample
  as in demo 04, 40 per kind and set, not chosen by hand, so the counts on them differ a little from the scores of all cards.</p>
<p class="small soft">Built by <code>demos/build_06_tiny_core.py</code> from the saved answers and <code>notes/results/tiny-core.json</code>. The build stops if the answers of
  all test cards do not add up to the saved scores. No model was saved in the middle of training, so the slider shows what was measured then, not single answers.</p>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const LEVELS = { 1: "Association", 2: "Relation", 3: "Deduction" };
const ARMS = { mse: "Squared error", sigreg: "Squared error + SIGReg", infonce: "InfoNCE", classes: "Control, no teacher" };
const ARM = Object.keys(ARMS);
const WHO = { ...ARMS, toddler: "Solved toddler" };
const GROUPS = new Map([["2 on", `Level 2, "on the left?"`], ["2 of", `Level 2, "left of the ...?"`], ["3", "Level 3, three objects"]]);

const now = { kind: 1, set: 0, card: 0, who: "mse", twin: false };
const look = { group: "3", set: "mean", step: 0 };
const formsNow = { kind: "2 on", set: 0 };
const given = new Map(); // "kind set card" -> the visitor's answer

const cardsNow = () => data.sets[now.set][now.kind];
const kindNow = () => data.kinds[now.kind];
const keyNow = () => [now.kind, now.set, now.card].join(" ");
const nameOf = id => id < 0 ? "a tie, no answer" : data.names[id];
const said = (card, who) => who === "step" ? card.step : card[who][0][0];
const percent = share => (100 * share).toFixed(1) + " %";
const whole = share => (100 * share).toFixed(0);
const isNewForm = kind => kind.split === "test_wording";

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

// A row of buttons of which one is pressed.
function picker(box, options, choose) {
  box.replaceChildren(...options.map(([value, label]) => {
    const button = make("button", label);
    button.dataset.value = value;
    button.onclick = () => choose(value);
    return button;
  }));
}

function press(box, value) {
  for (const button of box.children) button.setAttribute("aria-pressed", button.dataset.value === String(value));
}

function table(box, title, head, rows) {
  const line = make("tr"), thead = make("thead"), tbody = make("tbody"), caption = make("caption");
  caption.append(make("span", title));
  line.append(...head.map((text, i) => {
    const cell = make("th", text, rows[0][i] instanceof Node ? rows[0][i].className : "");
    cell.scope = "col";
    return cell;
  }));
  thead.append(line);
  for (const [first, ...cells] of rows) {
    const row = make("tr"), name = make("th", first);
    name.scope = "row";
    row.append(name, ...cells.map(cell => cell instanceof Node ? cell : make("td", cell)));
    tbody.append(row);
  }
  box.replaceChildren(caption, thead, tbody);
  return box;
}

/* ---------- one card ---------- */
const missed = card => ARM.filter(arm => said(card, arm) !== card.answer);
const wrongCards = () => cardsNow().map((card, i) => i).filter(i => missed(cardsNow()[i]).length);
const fourCards = () => kindNow().level === 2 && isNewForm(kindNow()) ? cardsNow().map((card, i) => i).filter(i => cardsNow()[i].form === 4) : [];

function openCard(card, focus) {
  now.card = card;
  now.twin = false;
  showCard();
  if (focus) $("question").focus({ preventScroll: true });
}

function openKind(kind) {
  now.kind = kind;
  const level = data.kinds[kind].level;
  const same = data.kinds.map((k, i) => [i, k.name]).filter(([i]) => data.kinds[i].level === level);
  picker($("kinds"), same, id => { openKind(id); $("kinds").querySelector("[aria-pressed=true]").focus(); });
  $("kinds").style.display = same.length < 2 ? "none" : "";
  press($("levels"), level);
  press($("kinds"), kind);
  $("new").textContent = data.kinds[kind].new;
  openSet(now.set);
}

function openSet(set) {
  now.set = set;
  press($("sets"), set);
  $("card").replaceChildren(...cardsNow().map((card, i) => {
    const option = make("option", `${i + 1}. ${card.text}`);
    option.value = i;
    return option;
  }));
  const wrong = wrongCards().length, four = fourCards().length, all = cardsNow().length;
  $("failure").textContent = wrong ? `Next card a trained toddler gets wrong (${wrong} of ${all})` : `No trained toddler gets any of these ${all} wrong`;
  $("failure").disabled = !wrong;
  $("form4").textContent = `Next card in sentence form 4 (${four} of ${all})`;
  $("form4").style.display = four ? "" : "none";
  openCard(0);
}

function showCard() {
  const card = cardsNow()[now.card], mine = given.get(keyNow()), done = mine !== undefined, level = kindNow().level;
  $("card").value = now.card;
  $("question").textContent = card.text;
  $("choices").className = level === 3 ? "few" : "";
  $("choices").replaceChildren(...data.choices[level].map(id => {
    const button = make("button", nameOf(id));
    button.disabled = done;
    if (done && id === mine) button.classList.add("picked");
    if (done && id === card.answer) button.classList.add("truth");
    button.onclick = () => { given.set(keyNow(), id); showCard(); $("result").focus({ preventScroll: true }); };
    return button;
  }));
  $("result").replaceChildren(...(done ? result(card, mine) : []));
  showScores();
}

const mark = right => make("span", right ? "correct" : "wrong", right ? "" : "wrong");

function sentence(...parts) {
  const p = make("p");
  p.append(...parts);
  return p;
}

function result(card, mine) {
  const bad = missed(card), both = make("div"), level = kindNow().level;
  const verdict = bad.length === 0 ? "All four trained toddlers are right." : bad.length === 4 ? "All four trained toddlers are wrong."
    : `Wrong: ${bad.map(arm => ARMS[arm]).join("; ")}. The other trained toddlers are right.`;
  const parts = [make("h3", verdict), sentence(`The correct answer is "${nameOf(card.answer)}". You said "${nameOf(mine)}": `, mark(mine === card.answer), ".")];
  if (card.scene) parts.push(scene(card.scene, nameOf(card.answer)));
  if (card.lines) {
    parts.push(make("p", card.lines.length === 1 ? "The two objects in the question can only be this way round:" : "Both of these rows fit every fact, so nobody can tell:"));
    for (const names of card.lines) parts.push(line(names, card.asked));
  }
  if (isNewForm(kindNow()) && level > 1) parts.push(formLine(card, level));
  parts.push(everyone(card, mine));
  if (card.twin) parts.push(twin(card));
  const ways = make("div", undefined, "row gap");
  ways.setAttribute("role", "group");
  ways.setAttribute("aria-label", "Whose closest answers");
  const showWho = who => {
    now.who = who;
    press(ways, who);
    both.replaceChildren(...details(card));
  };
  picker(ways, Object.entries(WHO), showWho);
  parts.push(ways, both);
  showWho(now.who);
  return parts;
}

function formLine(card, level) {
  const kind = level === 3 ? "3" : kindNow().name.includes("of the") ? "2 of" : "2 on";
  const row = data.forms[kind][now.set].find(one => one.form === card.form);
  return make("p", `Sentence form ${card.form}, new in this set. In all ${row.texts} questions like this in this form, right: ${ARM.map(arm => `${ARMS[arm]} ${whole(row.right[arm])} %`).join("; ")}.
    ${{ "2 on": "A coin flip between the two objects gets 50 %.", "2 of": "Naming the other object gets 100 %.", 3: "Reading one fact gets 66.7 %." }[kind]} The nearest training question gets ${whole(row.nearest)} %.`, "form small");
}

function picture(name, asked) {
  const item = make("span", undefined, asked ? "asked" : ""), image = make("img");
  image.src = data.icons[name];
  image.alt = "";
  item.append(image, name);
  return item;
}

function line(names, asked) {
  const box = make("div", undefined, "line");
  box.append(...names.map(name => picture(name, asked.includes(name))));
  return box;
}

function scene([first, side, second], answer) { // facts only say "left" or "top"
  const box = line([first, second], [answer]);
  if (side === "top") box.classList.add("stack");
  return box;
}

// Right or wrong, and what kind of wrong.
function verdictCell(id, answer, scene) {
  const cell = make("td");
  cell.append(mark(id === answer));
  if (id !== answer && scene && scene.includes(nameOf(id))) cell.append(", the other object");
  if (kindNow().level === 2 && data.choices[3].includes(id)) cell.append(", not an object");
  if (id !== answer && kindNow().level === 3 && !data.choices[3].includes(id) && id >= 0) cell.append(", an object, not a side");
  return cell;
}

function everyone(card, mine) {
  const kind = kindNow(), rows = [];
  const add = (name, id, score) => rows.push([name, nameOf(id), verdictCell(id, card.answer, card.scene), score]);
  add("You", mine, "");
  for (const arm of ARM) add(ARMS[arm], said(card, arm), kind.ways[arm].each[now.set]);
  add("Before training, teacher arms", card.start.arms, "");
  add("Before training, control", card.start.classes, "");
  add("Solved toddler", said(card, "toddler"), kind.ways.toddler.each[now.set]);
  add("Its sister, the step", card.step, kind.ways.step.each[now.set]);
  add("Average vector", card.lazy["average vector"], kind.average.each[now.set]);
  for (const [player, { name, score }] of Object.entries(kind.lazy)) {
    const title = name + (player === kind.best.player ? " (strongest lazy player)" : "");
    if (player in card.lazy) add(title, card.lazy[player], score.each[now.set]);
    else rows.push([title, "either object", "correct half of the time", score.each[now.set]]);
  }
  const box = make("table"), scroll = make("div", undefined, "scroll");
  box.id = "everyone";
  scroll.tabIndex = 0;
  scroll.setAttribute("role", "region");
  scroll.setAttribute("aria-label", "Everyone on this card");
  scroll.append(table(box, `Everyone on this card. Last column: right on all cards of this kind in this set, chance ${kind.chance.text}`, ["Player", "Answer", "", "Score"], rows));
  return scroll;
}

// The same scene and wording, asked for the opposite side.
function twin(card) {
  const box = make("div"), other = card.twin;
  if (!now.twin) {
    const button = make("button", "Now ask for the opposite side", "main");
    button.id = "twin";
    button.onclick = () => { now.twin = true; const open = twin(card); box.replaceWith(open); open.focus({ preventScroll: true }); };
    box.append(button);
    return box;
  }
  const players = [...ARM, "toddler", "step"], second = who => other[who];
  const changed = ARM.filter(arm => second(arm) !== said(card, arm)).length, right = ARM.filter(arm => second(arm) === other.answer).length;
  const rows = players.map(who => [who === "step" ? "Its sister, the step" : WHO[who], nameOf(said(card, who)), nameOf(second(who)), verdictCell(second(who), other.answer, card.scene),
    second(who) === said(card, who) ? "no" : "yes"]);
  const scroll = make("div", undefined, "scroll"), list = make("table");
  list.id = "opposite";
  box.tabIndex = -1;
  scroll.tabIndex = 0;
  scroll.setAttribute("role", "region");
  scroll.setAttribute("aria-label", "Answers for the opposite side");
  scroll.append(table(list, `Correct now: "${nameOf(other.answer)}". A coin flip is right half of the time.`, ["Player", "First answer", "Opposite side", "", "Changed?"], rows));
  box.append(sentence(make("strong", "Opposite side: "), other.text), sentence(`${changed} of the 4 trained toddlers changed the answer with the question, and ${right} of the 4 are right now. The scene may be told the other way round.`), scroll);
  return box;
}

// The closest answers of one player, and what it says to similar questions.
function details(card) {
  const control = now.who === "classes", who = WHO[now.who], list = make("div", undefined, "near");
  list.append(...["Closest answers", "", control ? "share" : "cosine"].map(text => make("span", text, "small soft")));
  for (const [id, value, place] of card[now.who]) {
    const track = make("div", undefined, "track model"), fill = make("div", undefined, "fill");
    fill.style.width = 100 * Math.max(0, value) + "%";
    track.append(fill);
    const name = make("span", `${place}. ${nameOf(id)}`, place === 1 ? "top1" : "");
    if (id === card.answer) name.append(make("span", " (correct)", "small"));
    list.append(name, track, make("span", value.toFixed(3)));
  }
  const parts = [list, make("p", control
    ? "The control has no vector, so there is no cosine. These are its shares for the 24 answers; the highest wins."
    : `Cosine between its answer and each possible answer, after the average training answer is taken away. The highest wins. For comparison: the average vector of level ${kindNow().level}, which reads
      nothing, has cosine ${card.average.toFixed(3)} to the correct answer.`, "small soft")];
  if (card.habit) {
    const { names, of, right } = card.habit, counts = card.habit[now.who], level = kindNow().level;
    const count = numbers => names.map((name, i) => `"${name}" ${numbers[i].toLocaleString("en")}`).join(", ");
    const rest = of - counts.reduce((a, b) => a + b, 0);
    parts.push(make("p", `${level === 2 ? `All ${of} questions of this kind about these two objects` : `All ${of.toLocaleString("en")} questions of this kind`} in this set.
      ${who} says ${count(counts)}${rest ? `, something else ${rest.toLocaleString("en")}` : ""}. ${count(right)} would be correct. Really right: ${card.habit.hits[now.who].toLocaleString("en")} of ${of.toLocaleString("en")}.`));
  }
  return parts;
}

/* ---------- scores beside the card ---------- */
function bar(title, value, text, detail, className, chance, seeds) {
  const box = make("div", undefined, "score " + className), top = make("div", undefined, "top"), label = make("span", title);
  if (className.includes("bar")) label.append(" ", make("span", "strongest lazy player", "tag"));
  top.append(label, make("span", text, "value"));
  const track = make("div", undefined, "track"), fill = make("div", undefined, "fill"), line = make("div", undefined, "chance");
  fill.style.width = 100 * value + "%";
  line.style.left = `calc(${100 * chance}% - 1px)`;
  track.append(fill, line);
  for (const seed of seeds || []) {
    const dot = make("div", undefined, "seed");
    dot.style.left = 100 * seed + "%";
    track.append(dot);
  }
  box.append(top, track);
  if (detail) box.append(make("div", detail, "small soft"));
  return box;
}

function showScores() {
  const kind = kindNow(), mine = [], chance = kind.chance.value;
  for (const [key, answer] of given) {
    const [k, set, card] = key.split(" ").map(Number);
    if (k === now.kind) mine.push([data.sets[set][k][card], answer]);
  }
  const count = pick => mine.filter(([card, answer]) => pick(card, answer) === card.answer).length;
  const own = pick => mine.length ? `${count(pick)} of ${mine.length} right on your cards` : "";
  const yours = count((card, answer) => answer), best = kind.best.player;
  const rows = [bar("You", mine.length ? yours / mine.length : 0, mine.length ? `${yours} of ${mine.length}` : "no answers yet",
    mine.length ? "Your cards of this kind" : "Answer the card to start", "", chance)];
  const add = (name, score, detail, className) => rows.push(bar(name, score.seeds[now.set], score.each[now.set], detail, className, chance));
  for (const arm of ARM) add(ARMS[arm], kind.ways[arm], own(card => said(card, arm)), "model");
  add("Solved toddler", kind.ways.toddler, own(card => said(card, "toddler")), "");
  add(kind.lazy[best].name, kind.lazy[best].score, mine.length && !(best in mine[0][0].lazy) ? "Worked out, not played" : own(card => card.lazy[best]), "bar");
  add("Average vector", kind.average, own(card => card.lazy["average vector"]), "");
  $("scores").replaceChildren(...rows);
  $("legend").textContent = `Except for yours, the bars count all ${kind.texts[now.set].toLocaleString("en")} questions of this kind in set ${now.set + 1} (split ${kind.split}).
    Upright line: chance, ${kind.chance.text}. The strongest lazy player is the one with the best mean over all five sets.`;
}

/* ---------- new sentence forms ---------- */
function showForms() {
  press($("form-kinds"), formsNow.kind);
  press($("form-sets"), formsNow.set);
  const three = formsNow.kind === "3", rows = data.forms[formsNow.kind][formsNow.set];
  const lazy = { "2 on": "coin flip 50", "2 of": "name the other one 100", 3: "one fact 66.7" }[formsNow.kind];
  const wrong = three ? "an object, never right" : "the other object";
  const bar = one => Math.max({ "2 on": .5, "2 of": 1, 3: 2 / 3 }[formsNow.kind], one.nearest); // the stronger lazy player in this form
  const cell = (one, arm) => {
    const td = make("td", `${whole(one.right[arm])}`);
    td.append(make("span", ` / ${whole(one.wrong[arm])}`, "soft"));
    if (one.right[arm] < bar(one) - 1e-4 && formsNow.kind !== "2 of") td.firstChild.replaceWith(make("span", whole(one.right[arm]), "wrong"));
    return td;
  };
  table($("forms"), `Percent right / percent answered with ${wrong}. Chance ${three ? "33.3" : "5"}, ${lazy}`, ["Form", "Example", ...Object.values(ARMS), "Lazy: nearest training question"],
    rows.map(one => [one.form, make("td", one.example, "text"), ...ARM.map(arm => cell(one, arm)), whole(one.nearest)]));
  $("form-note").textContent = `All ${rows[0].texts} questions per form in set ${formsNow.set + 1}. ${formsNow.kind === "2 of" ? "" : `Marked numbers are below the stronger of two lazy players in that form: the nearest training question and ${three ? "one fact" : "the coin flip"}. `}The examples show each form with the same made-up scene.`;
}

/* ---------- school days ---------- */
const mean = numbers => numbers.reduce((a, b) => a + b, 0) / numbers.length;
const readings = (key, arm) => { // eleven numbers
  const runs = data.curves.values[key][arm];
  return look.set === "mean" ? data.curves.steps.map((_, i) => mean(runs.map(run => run[i]))) : runs[look.set];
};

function draw(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

const BOX = { left: 46, right: 300, top: 14, bottom: 190 };

function chart(title, key, top, ticks, label, levels) {
  const box = make("div"), svg = draw("svg", { viewBox: "0 0 312 216", role: "img", "aria-label": `${title}. The numbers of the chosen step are in the table below.` });
  const last = data.curves.steps.length - 1;
  const x = i => BOX.left + (BOX.right - BOX.left) * i / last, y = value => BOX.bottom - (BOX.bottom - BOX.top) * value / top;
  for (const tick of ticks) svg.append(draw("line", { x1: BOX.left, x2: BOX.right, y1: y(tick), y2: y(tick), class: "grid" }),
    draw("text", { x: BOX.left - 6, y: y(tick) + 4, "text-anchor": "end" }, label(tick)));
  for (const i of [0, last / 2, last]) svg.append(draw("text", { x: x(i), y: 208, "text-anchor": i === last ? "end" : i ? "middle" : "start" }, data.curves.steps[i].toLocaleString("en")));
  for (const [name, value] of levels) svg.append(draw("line", { x1: BOX.left, x2: BOX.right, y1: y(value), y2: y(value), class: "level" }),
    draw("text", { x: BOX.right, y: y(value) - 4, "text-anchor": "end" }, name));
  svg.append(draw("line", { x1: x(look.step), x2: x(look.step), y1: BOX.top, y2: BOX.bottom, class: "now" }));
  for (const arm of ARM) svg.append(draw("polyline", { points: readings(key, arm).map((value, i) => `${x(i)},${y(value)}`).join(" "), class: "curve " + arm }));
  for (const arm of ARM) svg.append(draw("circle", { cx: x(look.step), cy: y(readings(key, arm)[look.step]), r: 5, class: arm }));
  svg.onclick = event => {
    const frame = svg.getBoundingClientRect(), at = (event.clientX - frame.left) / frame.width * 312;
    look.step = Math.min(last, Math.max(0, Math.round((at - BOX.left) / (BOX.right - BOX.left) * last)));
    showLook();
  };
  box.append(make("h3", title), svg);
  return box;
}

function showLook() {
  const { steps, bars, values } = data.curves, group = look.group, average = look.set === "mean";
  press($("curve-groups"), group);
  press($("curve-sets"), look.set);
  $("step").value = look.step;
  const words = look.step ? `Step ${steps[look.step].toLocaleString("en")} of ${steps.at(-1).toLocaleString("en")}` : "Step 0, before training";
  $("step").setAttribute("aria-valuetext", words);
  $("step-name").textContent = words;
  const lazy = average ? mean(bars[group].lazy) : bars[group].lazy[look.set], chance = bars[group].chance;
  $("charts").replaceChildren(
    chart("Right on practice cards", `tune ${group}`, 1, [0, .5, 1], t => 100 * t + " %", [[`lazy ${percent(lazy)}`, lazy], [`chance ${percent(chance)}`, chance]]),
    chart("Effective rank, of 256", "rank", 30, [0, 10, 20, 30], t => t, []),
    chart("Standard deviation", "std", 4, [0, 1, 2, 3, 4], t => t, []));
  const cell = (key, arm, show) => {
    const runs = values[key][arm].map(run => run[look.step]);
    return average ? `${show(mean(runs))} (${show(Math.min(...runs))} to ${show(Math.max(...runs))})` : show(runs[look.set]);
  };
  table($("look"), `${words}. ${GROUPS.get(group)}. ${average ? "Mean of five sets (lowest to highest set)" : "Set " + (look.set + 1)}. Chance ${percent(chance)}, strongest lazy player ${percent(lazy)}`,
    ["", "Practice cards, % right", "Training cards, % right", "Effective rank", "Standard deviation, mean", "Lowest of the 256"],
    ARM.map(arm => [ARMS[arm], cell(`tune ${group}`, arm, v => (100 * v).toFixed(1)), cell(`train ${group}`, arm, v => (100 * v).toFixed(1)),
      cell("rank", arm, v => v.toFixed(1)), cell("std", arm, v => v.toFixed(2)), cell("std min", arm, v => v.toFixed(2))]));
}

/* ---------- the ladder ---------- */
function showLadder(level) {
  press($("ladder-levels"), level);
  $("ladder").replaceChildren(...data.kinds.filter(kind => kind.level === Number(level)).map(kind => {
    const box = make("section");
    const five = (title, score, className) => bar(title, score.mean, score.text, `Sets from ${score.reach}`, className, kind.chance.value, score.seeds);
    box.append(make("h3", kind.name), make("p", `${kind.new} Split ${kind.split}, chance ${kind.chance.text}.`, "small soft"),
      ...ARM.map(arm => five(ARMS[arm], kind.ways[arm], "model")), five("Solved toddler", kind.ways.toddler, ""),
      five(kind.best.name, kind.best, "bar"), five("Average vector", kind.average, ""));
    return box;
  }));
}

/* ---------- start ---------- */
const levelOptions = Object.entries(LEVELS).map(([level, name]) => [level, `${level}. ${name}`]);
const setOptions = data.sets.map((_, i) => [i, "Set " + (i + 1)]);
picker($("levels"), levelOptions, level => openKind(data.kinds.findIndex(kind => kind.level === Number(level))));
picker($("sets"), setOptions, openSet);
$("card").onchange = () => openCard(Number($("card").value));
$("next").onclick = () => openCard((now.card + 1) % cardsNow().length, true);
const jump = cards => openCard(cards.find(i => i > now.card) ?? cards[0], true);
$("failure").onclick = () => jump(wrongCards());
$("form4").onclick = () => jump(fourCards());
openKind(now.kind);

picker($("form-kinds"), [...GROUPS], kind => { formsNow.kind = kind; showForms(); });
picker($("form-sets"), setOptions, set => { formsNow.set = set; showForms(); });
showForms();

picker($("curve-groups"), [...GROUPS], group => { look.group = group; showLook(); });
picker($("curve-sets"), [["mean", "Mean of five sets"], ...setOptions], set => { look.set = set; showLook(); });
$("step").oninput = () => { look.step = Number($("step").value); showLook(); };
$("curve-legend").replaceChildren(...ARM.map(arm => {
  const item = make("li"), key = draw("svg", { class: "key", viewBox: "0 0 26 10", "aria-hidden": "true" });
  key.append(draw("line", { x1: 0, x2: 26, y1: 5, y2: 5, class: arm }));
  item.append(key, ARMS[arm]);
  return item;
}));
showLook();

picker($("ladder-levels"), levelOptions, showLadder);
showLadder(2);

const names = Object.values(ARMS), tables = data.tables;
table($("all"), "Percent right, mean ± standard deviation over five sets", ["Cards", ...names, "Solved toddler / step", "Before training, teacher arms / control", "Strongest lazy player", "Chance", "Average vector"],
  data.kinds.map(kind => [`${kind.level}. ${kind.name}`, ...ARM.map(arm => kind.ways[arm].text.replace(" %", "")), `${percent(kind.ways.toddler.mean).replace(" %", "")} / ${percent(kind.ways.step.mean).replace(" %", "")}`,
    `${kind.start.arms} / ${kind.start.classes}`, `${percent(kind.best.mean).replace(" %", "")}, ${kind.best.name.toLowerCase()}`, kind.chance.text.replace(" %", ""), percent(kind.average.mean).replace(" %", "")]));
table($("rule"), "Difference in points, 95 % interval over five sets", ["Cards", "Compared with", ...names, "Decides?"],
  data.kinds.filter(kind => kind.gaps).flatMap(kind => [["J07", "J07"], ["lazy", `lazy, ${percent(kind.best.mean)}`]].map(([key, title]) =>
    [`${kind.level}. ${kind.name}`, make("td", title, "text"), ...ARM.map(arm => kind.gaps[arm][key]), kind.decides ? "yes" : "no"])));
const fourRows = ["2 on", "2 of"].flatMap(kind => data.forms[kind].flatMap((rows, set) => rows.filter(one => one.form === 4).map(one =>
  [`Set ${set + 1}, ${kind === "2 on" ? `"on the left?"` : `"left of the ...?"`}`, ...ARM.map(arm => `${whole(one.right[arm])} / ${whole(one.wrong[arm])}`), kind === "2 on" ? "coin flip 50" : "name the other one 100", whole(one.nearest)])));
table($("four"), "Form 4: percent right / percent answered with the other object, the wrong one (chance 5)", ["", ...names, "Lazy player", "Lazy: nearest training question"], fourRows);
table($("gaps"), "Level 3 in new forms, compared with reading one fact (66.7 %): points, 95 % interval over five sets", ["", ...names], tables.gaps);
table($("apart"), "Percent right at level 3, mean ± standard deviation over five sets (chance 33.3)", ["Cards", ...names, "One fact", "Two end facts"], tables.apart);
table($("weak"), "Level 3 after training: percent right on training cards / practice cards (chance 33.3, one fact 66.7)", ["", ...data.sets.map((_, i) => "Set " + (i + 1))], tables.weak);
table($("follows"), "Percent of answers", ["", ...names, "Solved toddler", "The step", "Before training, teacher arms", "Perfect reader"], tables.follows);
table($("thinking"), "Percent right with the thinking block run K times (chance 33.3). Trained with K = 4", ["Cards and toddler", "K = 1", "K = 2", "K = 4", "K = 8", "Lazy: one fact (three objects), two end facts (longer)"], tables.thinking);
$("control-gap").textContent = `InfoNCE minus the control on three objects: ${tables.control_gap} points, 95 % interval over five sets.`;
$("wrong-intro").textContent = `Almost without a mistake is not without a mistake. Each toddler answered ${tables.wrong_of.toLocaleString("en")} questions of this kind over the five sets. These are all the wrong answers, ${ARM.map(arm => `${ARMS[arm]} ${data.wrong.filter(row => row[1] === arm).length}`).join(", ")}:`;
table($("wrong"), "Every wrong answer on a new pair (chance 5 %, strongest lazy player " + percent(data.kinds[1].best.mean) + " right)", ["", "Toddler", "Question", "It said", "Correct"],
  data.wrong.map(([set, arm, text, answer, right]) => [set, ...[ARMS[arm], text, answer, right].map(cell => make("td", cell, "text"))]));
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
