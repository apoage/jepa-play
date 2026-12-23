"""Build demos/04-solved-toddler.html: answer a test card, then see what the solved toddler and the lazy players say.

    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python demos/build_04_solved_toddler.py

Needs the saved answers in .data/solved (made by experiments/solved_toddler.py) and the saved result
notes/results/08-1-solved-toddler.json. All test answers are worked out here again, and the build stops if the totals differ from
the saved result. Every shown card is checked by the second solver in tests/. Sentences quoted from the result note must still
stand in that note. The sample of cards is drawn at random with a fixed seed, so a second run writes the same file.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "demos"), str(ROOT / "tests")]

import test_cards_ladder as checks  # noqa: E402  (the second solver lives in the tests)
from build_02_ladder import lines_to_show, png  # noqa: E402
from experiments import solved_toddler as run  # noqa: E402
from jepa_play import solved  # noqa: E402
from jepa_play.cards.ladder import OPPOSITE, _partial_readers, lazy_scores, make_ladder  # noqa: E402
from jepa_play.cards.shapes import OBJECTS, draw_object  # noqa: E402

OUT = Path(__file__).with_name("04-solved-toddler.html")
NOTE = run.RESULT.with_suffix(".md")
CARDS = 40  # per kind and card set
CLOSEST = 5
WAYS = ("toddler", "step")
AVERAGE, COMMONEST = "average vector", "commonest answer"
NEAREST = "nearest training question, cheap features"

# Kind of card: (cell in the result, name, what is new). All are test cards.
KINDS = [
    ("1 | test_wording", "Known pair, new wording",
     "The same 21 pairs as in training, asked in words the toddler never saw."),
    ("2 | test_combination, new pair | on", "New pair of objects", "Training never shows these two objects together."),
    ("2 | test_combination, new object_side | on", "New object and side",
     "At this level, training never shows one of the two objects on the side where it is now."),
    ("2 | test_wording | on", "Known scene, new wording", "The scene is in training, but never in these words."),
    ("2 | test_combination, new pair | of", "New pair, \"left of the ...?\"",
     "A new pair, and the question names one object. The answer is always the other one, so no claim about relations is possible."),
    ("2 | test_combination, new object_side | of", "New object and side, \"left of the ...?\"",
     "A new object and side, and the question names one object. The answer is always the other one, so no claim is possible."),
    ("2 | test_wording | of", "Known scene, new wording, \"left of the ...?\"",
     "The scene is in training, but never in these words. The answer is always the object that the question does not name."),
    ("3 | test_combination, new triple", "Three objects",
     "Training never uses these three objects together. Reading the two end facts is the whole task here, so that player is no shortcut "
     "and does not count as lazy."),
    ("3 | test_longer", "Four or five objects", "Training never goes past three objects."),
    ("3 | test_wording", "Known facts, new wording",
     "The facts are in training, but never in these words. Reading the two end facts is the whole task here, so that player does not "
     "count as lazy."),
]
# The lazy players that count for a kind outside the planned bars (run.BARS).
OTHER_BARS = {1: ["word_bag", "commonest"], "on": ["word_bag", "word_bag_kind", "commonest", "coin"],
              "of": ["word_bag", "word_bag_kind", "commonest", "coin"], 3: ["word_bag", "commonest", "one_fact"]}
PLAYERS = {"word_bag": "Word counter", "word_bag_kind": "Word counter, trained on this kind of question", "coin": "Coin flip",
           "one_fact": "One fact", "end_facts": "Two end facts", "nearest": "Nearest training question",
           "commonest": "Commonest answer"}
OTHER_ONE = "Name the other one"  # what "coin" is when the question names one object

# Word for word from the result note, so the page cannot claim more than the note does.
QUOTES = {
    "main": "A few matrix solves get through association and stop there. At level 2 the toddler names one of the two objects in the "
    "scene, but it is mostly the same one whichever side is asked. At level 3 it says \"left\" to nearly everything.",
    "passed": "Kill rule: passed. On level 1 in unseen wordings both ways through the model score 100 % in all five seeds, the average "
    "vector 4.8 %.",
    "pipeline": "This shows that teacher and pipeline work. It is not an achievement: counting words also gets 100 %.",
    "claims": "Claims about relations or deduction: none. The rule asked for a score above the strongest lazy player on unseen "
    "combinations or longer chains. All eight comparisons are below it.",
    "favourite": "The 50 % is not a coin flip. It hides a favourite. The toddler mostly names the same object of a pair, whatever is "
    "asked. That scores 50 % too, because each object is the right answer half of the time.",
    "same_text": "The last row is there because the two questions of a scene may state the fact in mirrored form. About half of the texts "
    "remain in it.",
    "quirk": "Nearly all that lies above 50 % on these cards comes from a quirk of the cards. Eight combinations of object and side are "
    "held out, so in training those objects lean to their other sides.",
    "squares": "Squares and products stay 1.6 points above it (0.5 to 2.7, all five seeds): too little to call it reading the relation, "
    "and not a planned test.",
    "side": "A held-out object and side is worse than 50 %. A reason that fits: in training that object was never on that side.",
    "side_open": "This was looked at afterwards and does not prove the cause.",
    "of": "\"What is left of the ball?\" is below 50 %: more often than not it answers \"ball\", the object named in the question.",
    "constant": "Level 3 is close to a constant answer. On new triples the toddler says \"left\" to 88 % (75 to 95 % by seed), the step to "
    "70 % (62 to 78 %).",
    "cosine": "The cosine hides all of this. On new triples the toddler's cosine to the right answer is 0.938, which sounds good. The "
    "average of the level 3 answers gets 0.947 without reading anything; that player is told the level. The average over the "
    "answers of all levels gets 0.924, and the toddler is above that one.",
    "recipe": "The failure at \"left of the ball?\" is the recipe. Averaging the wordings and sharing one map cost most of it. The "
    "teacher's vector does hold it.",
    "unrepaired": "The failure at \"on the left?\" and at level 3 is not repaired by any of these.",
    "open": "We cannot say that the teacher lacks the relation. Tested were a straight line and one mild curve. A trained network may "
    "still find it.",
    "features": "Pairs of words cannot join the question to the scene. The cheap features may be too poor for \"on the left?\" whatever "
    "the teacher holds. The step row does not have this excuse.",
    "limit": "One prefix, one teacher, one short made-up world. The intervals say how the cards vary, not how other worlds would do.",
}


def plain(text):
    return " ".join(text.replace("**", "").replace("`", "").split())


def percent(share):
    return f"{100 * share:.1f} %"


def spread(shares):
    """Mean and standard deviation over the five seeds, as in the note."""
    return f"{100 * np.mean(shares):.1f} ± {100 * np.std(shares, ddof=1):.1f}"


def reach(shares):
    return f"{100 * np.mean(shares):.1f} ({100 * min(shares):.1f} to {100 * max(shares):.1f})"


def five(shares):
    """One bar: the mean, each seed, and the words beside it."""
    return {"mean": float(np.mean(shares)), "seeds": [round(float(s), 5) for s in shares], "text": spread(shares) + " %",
            "reach": f"{percent(min(shares))} to {percent(max(shares))}", "each": [percent(s) for s in shares]}


def bar_players(cell):
    ask = cell.split(" | ")[-1]
    return run.BARS.get(cell) or OTHER_BARS[ask if ask in ("on", "of") else int(cell[0])]


def lazy_score(one, player, cell):
    return one["others"][NEAREST]["cells"][cell]["top1"] if player == "nearest" else one["lazy"][cell][player]


def player_name(player, cell):
    return OTHER_ONE if player == "coin" and cell.endswith("| of") else PLAYERS[player]


def strongest(runs, cell):
    """The best lazy score of every seed, and the player that is best on average.

    The nearest training question was not in the planned bars. It is a lazy player too, and counts here; build_data checks that
    no planned bar moves by it.
    """
    players = [*bar_players(cell), "nearest"]
    best = [max(lazy_score(one, p, cell) for p in players) for one in runs]
    return best, max(players, key=lambda p: np.mean([lazy_score(one, p, cell) for one in runs]))


# --- the saved answers of one seed ---


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def nearest_answers(cards, wanted):
    """Answer id of the nearest training question by cheap features, for the wanted texts, as in run.measure. -1 for a tie."""
    table = run.make_table(cards, defaultdict(lambda: np.zeros(1)))  # no teacher needed: only texts and splits are used
    texts, train, card = table["texts"], table["train"], table["card"]
    vocabulary = solved.make_vocabulary([texts[i] for i in np.flatnonzero(train)])
    train_cards, averages = solved.average_cards(solved.cheap_features([texts[i] for i in np.flatnonzero(train)], vocabulary).astype(float), card[train])
    centre = solved.equal_levels(np.array([cards[c]["level"] for c in train_cards])) @ averages
    answers = {c: table["answers"].index(cards[c]["answer"]) for c in train_cards}
    return run.nearest_card(averages - centre, train_cards, answers, solved.cheap_features(wanted, vocabulary) - centre)


def read_seed(seed, saved):
    """All test answers of one seed, chosen again with solved.choose and compared with the saved scores."""
    cards = make_ladder(seed)
    with np.load(run.OUT / f"predictions_seed{seed}.npz") as file:
        wanted = ("texts", "card", "answer_id", "answers", "answer_vectors", "mean_answer", *WAYS)
        raw = {key: file[key] for key in wanted}
    names, truth, mean = raw["answers"].tolist(), raw["answer_vectors"], raw["mean_answer"]
    texts, owner, right = raw["texts"].tolist(), raw["card"], raw["answer_id"]
    cells_by_card = [run.cells_of(card) for card in cards]
    rows = {cell: np.array([i for i, c in enumerate(owner) if cell in cells_by_card[c]]) for cell, _, _ in KINDS}
    picked, decide, cosine = {}, {}, {}
    for way in WAYS:
        guess = raw[way].astype(float)
        picked[way] = solved.choose(guess, truth, mean)
        decide[way] = unit(guess - mean) @ unit(truth - mean).T  # the cosine that solved.choose compares
        cosine[way] = unit(guess) @ unit(truth).T
        if not np.array_equal(decide[way].argmax(1), picked[way]):
            raise ValueError(f"seed {seed}, {way}: the shown cosines do not lead to the chosen answers")
        for cell, here in rows.items():
            score = saved["ways"][f"{way}, k={run.MAIN}"]["cells"][cell]
            found = [(picked[way][here] == right[here]).mean(), cosine[way][here, right[here]].mean()]
            if not np.allclose(found, [score["top1"], score["cosine"]], rtol=0, atol=1e-7) or len(here) != saved["texts"][cell]:
                raise ValueError(f"seed {seed}, {way}, {cell}: {found} here, but {score} in {run.RESULT.name}")
    for text, c, answer in zip(texts, owner, right):
        if text not in cards[c]["questions"] or cards[c]["answer"] != names[answer]:
            raise ValueError("the saved answers do not belong to these cards")
    picked["nearest"] = np.full(len(texts), -1)
    for cell, here in rows.items():
        picked["nearest"][here] = nearest_answers(cards, [texts[i] for i in here])
        found, score = (picked["nearest"][here] == right[here]).mean(), saved["others"][NEAREST]["cells"][cell]["top1"]
        if abs(found - score) > 1e-9:
            raise ValueError(f"seed {seed}, nearest training question, {cell}: {found} here, but {score} in {run.RESULT.name}")
    print(f"seed {seed}: answers agree with {run.RESULT.name}", flush=True)
    return {"cards": cards, "names": names, "texts": texts, "owner": owner, "right": right, "rows": rows, "picked": picked,
            "decide": decide, "cosine": cosine, "saved": saved}


def closest(data, way, row):
    """[answer, deciding cosine, plain cosine, place] of the closest answers, and of the right one if it is further down."""
    order = np.argsort(-data["decide"][way][row], kind="stable").tolist()
    places = sorted({*range(CLOSEST), order.index(data["right"][row])})
    return [[order[p], round(float(data["decide"][way][row, order[p]]), 3), round(float(data["cosine"][way][row, order[p]]), 3), p + 1]
            for p in places]


def word_counter(train, chosen, names):
    """What the word counter answers. lazy_scores only marks right or wrong, so each card is marked once per possible answer."""
    level = train[0]["level"]
    possible = sorted({card["answer"] for card in train})
    trial = [card | {"questions": [text], "answer": name, "split": f"{i} {name}"}
             for i, (card, text) in enumerate(chosen) for name in possible]
    marks = lazy_scores(train + trial)
    said = []
    for i in range(len(chosen)):
        hits = [name for name in possible if marks[level, f"{i} {name}"]["word_bag"] == 1]
        if len(hits) != 1:
            raise ValueError("the word counter must give exactly one answer")
        said.append(names.index(hits[0]))
    return said


def constant(saved, player, cell, names):
    """The one answer that a player gives to every card of a cell."""
    (name, share), = saved["others"][player]["cells"][cell]["given"].items()
    if share != 1:
        raise ValueError(f"{player} is not constant on {cell}")
    return names.index(name)


def habit(data, cell, row):
    """What the toddler says to all questions like this one: same pair at level 2, same kind at level 3."""
    rows, cards, owner, names = data["rows"][cell], data["cards"], data["owner"], data["names"]
    card = cards[owner[row]]
    if card["level"] == 1:
        return None
    if card["level"] == 2:
        both = run.objects_of(card)
        rows = np.array([r for r in rows if run.objects_of(cards[owner[r]]) == both])
        shown = sorted(both)
    else:
        shown = ["left", "right", "cannot tell"]
    count = lambda ids: [int((ids == names.index(name)).sum()) for name in shown]
    return {"names": shown, "of": len(rows), "right": count(data["right"][rows]),
            **{way: count(data["picked"][way][rows]) for way in WAYS}}


def check_answer(card, text):
    answer = next(a for cue, a in checks.FACTS_TO_KNOW.items() if cue == card["recipe"][1][1]) if card["level"] == 1 else checks.solve(text)
    if answer != card["answer"]:
        raise ValueError(f"the second solver disagrees: {text}")


def quiz(data, cell, rng):
    """A random sample of the test questions of one kind, with everybody's answer."""
    cards, owner, names, saved = data["cards"], data["owner"], data["names"], data["saved"]
    rows = data["rows"][cell][rng.permutation(len(data["rows"][cell]))[:CARDS]].tolist()
    chosen = [(cards[owner[row]], data["texts"][row]) for row in rows]
    level = int(cell[0])
    train = [card for card in cards if card["level"] == level and card["split"] == "train"]
    said = {"word_bag": word_counter(train, chosen, names)}
    if level == 2:
        same_kind = [card for card in train if card["recipe"][1][0] == cell[-2:]]
        said["word_bag_kind"] = word_counter(same_kind, chosen, names)
    # Where a question stands: (facts, what is asked, wording) -> row. Finds the same scene asked for the other side.
    place = {(cards[owner[r]]["recipe"], cards[owner[r]]["questions"].index(data["texts"][r])): r for r in data["rows"][cell]}
    result = []
    for i, (row, (card, text)) in enumerate(zip(rows, chosen)):
        check_answer(card, text)
        lazy = {player: answers[i] for player, answers in said.items()} | {"nearest": int(data["picked"]["nearest"][row])}
        lazy[AVERAGE], lazy["commonest"] = (constant(saved, player, cell, names) for player in (AVERAGE, COMMONEST))
        one = {"text": text, "answer": int(data["right"][row]), "lazy": lazy, "habit": habit(data, cell, row),
               **{way: closest(data, way, row) for way in WAYS}}
        if level == 3:
            lazy["one_fact"], lazy["end_facts"] = (names.index(name) for name in _partial_readers(card))
            one["lines"] = lines_to_show(card)
            one["asked"] = list(card["recipe"][1][1:])
        if level == 2:
            facts, ask = card["recipe"]
            one["scene"] = list(facts[0])
            if ask[0] == "of":
                other, = run.objects_of(card) - {ask[2]}
                lazy["coin"] = names.index(other)
            else:
                twin = place[(facts, ("on", OPPOSITE[ask[1]])), card["questions"].index(text)]
                check_answer(cards[owner[twin]], data["texts"][twin])
                one["twin"] = {"text": data["texts"][twin], "answer": int(data["right"][twin]),
                               **{way: int(data["picked"][way][twin]) for way in WAYS}}
        result.append(one)
    return result


# --- the ladder and the tables, from the saved result ---


def ladder_rows(result):
    runs, rows = result["seeds"], []
    for cell, name, new in KINDS:
        best, who = strongest(runs, cell)
        get = lambda group, player: [one[group][player]["cells"][cell]["top1"] for one in runs]
        claim = {way: result["claims"].get(f"{cell} || {way}") for way in WAYS}
        shown = [p for p in PLAYERS if p == "nearest" or p in runs[0]["lazy"][cell]]
        rows.append({
            "level": int(cell[0]), "name": name, "new": new, "split": cell.split(" | ")[1].split(",")[0],
            "chance": {"value": runs[0]["lazy"][cell]["chance"], "text": percent(runs[0]["lazy"][cell]["chance"])},
            "texts": [one["texts"][cell] for one in runs],
            "ways": {way: {k: five(get("ways", f"{way}, k={k}")) for k in run.SIZES} for way in WAYS},
            "best": five(best) | {"name": player_name(who, cell), "player": who},
            "average": five(get("others", AVERAGE)),
            "lazy": {p: {"name": player_name(p, cell), "score": five([lazy_score(one, p, cell) for one in runs])} for p in shown},
            "gaps": {way: f"{100 * c['gap']:+.1f} points ({100 * c['low']:+.1f} to {100 * c['high']:+.1f})" for way, c in claim.items() if c},
        })
    return rows


def main_table(result):
    runs, rows = result["seeds"], []
    for cell, name, _ in KINDS:
        best, who = strongest(runs, cell)
        top = lambda group, player: [one[group][player]["cells"][cell]["top1"] for one in runs]
        shuffled = [f"{100 * np.mean([one['shuffled'][f'{way}, k={run.MAIN}'][cell] for one in runs]):.1f}" for way in WAYS]
        rows.append([f"{cell[0]}. {name}", *(spread(top("ways", f"{way}, k={run.MAIN}")) for way in WAYS),
                     f"{100 * np.mean(best):.1f}, {player_name(who, cell).lower()}", percent(runs[0]["lazy"][cell]["chance"]),
                     *(f"{100 * np.mean(top('others', p)):.1f}" for p in (AVERAGE, COMMONEST)), " / ".join(shuffled),
                     " / ".join(f"{100 * np.mean(top('others', f'nearest training question, {by}')):.1f}" for by in ("cheap features", "teacher"))])
    return rows


def afterwards_tables(result):
    looks, runs, again = result["look"], result["seeds"], result["follow_up"]
    pick = lambda *path: [_get(one, path) for one in looks]
    favourite = [["Answers that are the favourite of their pair", *(reach(pick("new pair", p, "favourite share")) for p in (*WAYS, "coin", "perfect"))],
                 ["Answer changes when the opposite side is asked", *(reach(pick("new pair", p, "answer changes with the side")) for p in (*WAYS, "coin", "perfect"))],
                 ["The same, scene text letter for letter the same", *(reach(pick("same scene text", p)) for p in (*WAYS, "coin", "perfect"))]]
    squares = lambda name: [one["squares"]["chosen"]["cells"][f"{run.NEW_PAIR} | {name}"] for one in again]
    quirk = [[title, *(reach(pick(name, p)) for p in ("word_bag", *WAYS)), reach(squares(name))]
             for name, title in (("no leaning object", "Scene without such an object"), ("with a leaning object", "Scene with one"))]
    side = [[title, *(reach(pick(name, way)) for way in WAYS)] for name, title in (
        ("answer never seen on that side", "Right answer was never on that side in training"),
        ("answer is the other object", "Right answer is the other object"))]
    level_3 = [(cell, name) for cell, name, _ in KINDS if cell[0] == "3"]
    given = lambda way, cell, answer: [one["ways"][f"{way}, k={run.MAIN}"]["cells"][cell]["given"].get(answer, 0) for one in runs]
    three = ("left", "right", "cannot tell")
    rest = lambda way, cell: 1 - np.sum([given(way, cell, answer) for answer in three], 0)  # it may also name an object
    said = [[f"{name}, {way}", *(reach(given(way, cell, answer)) for answer in three), reach(np.abs(rest(way, cell)))]
            for cell, name in level_3 for way in WAYS]
    parts = [("answer left or right", "answer left or right"), ("answer cannot tell", "cannot tell"),
             ("answer cannot tell, end facts agree", "cannot tell, both end facts agree")]
    apart = []
    for cell, name in level_3[:2]:
        for part, title in parts:
            whole = f"{cell} | {part}"
            if whole in runs[0]["texts"]:
                apart.append([f"{name}, {title}", *(spread([one["ways"][f"{way}, k={run.MAIN}"]["cells"][whole]["top1"] for one in runs]) for way in WAYS),
                              *(f"{100 * np.mean([one['lazy'][whole][p] for one in runs]):.1f}" for p in ("one_fact", "end_facts"))])
    fits = {"averaged": "averaged over wordings, as planned", "single": "single question texts",
            "own": "single texts, one map per level", "squares": "single texts, squares and products too"}
    cells = ["2 | test_combination, new pair | of", "2 | test_combination, new pair | on", "2 | test_combination, new object_side | on",
             "3 | test_combination, new triple", "3 | test_longer"]
    scores = lambda fit, cell: [one[f"single, own map for level {cell[0]}" if fit == "own" else fit]["chosen"]["cells"][cell] for one in again]
    follow = [[title, *(spread(scores(fit, cell)) for cell in cells)] for fit, title in fits.items()]
    follow.append(["strongest lazy player", *(f"{100 * np.mean(strongest(runs, cell)[0]):.1f}" for cell in cells)])
    return {"favourite": favourite, "quirk": quirk, "side": side, "said": said, "apart": apart, "follow": follow}


def _get(value, path):
    for key in path:
        value = value[key]
    return value


def build_data(result):
    if not result["kill_rule"]["passed"] or any(claim["above the lazy players"] for claim in result["claims"].values()):
        raise ValueError("the result changed, so the words on this page need another look")
    if any(claim["high"] >= 0 for claim in result["claims"].values()):
        raise ValueError("a comparison is no longer clearly below the lazy player, so the words need another look")
    for key, claim in result["claims"].items():
        if abs(np.mean(strongest(result["seeds"], key.split(" || ")[0])[0]) - claim["bar"]) > 1e-12:
            raise ValueError(f"the bar shown for {key} is not the planned one")
    sets, names = [], None
    for seed, saved in zip(run.SEEDS, result["seeds"], strict=True):
        data = read_seed(seed, saved)
        if names not in (None, data["names"]):
            raise ValueError("the answers differ between seeds")
        names = data["names"]
        rng = np.random.default_rng(seed)
        sets.append([quiz(data, cell, rng) for cell, _, _ in KINDS])
    cards = make_ladder(0)
    return {
        "names": names, "sets": sets, "kinds": ladder_rows(result), "sizes": run.SIZES, "main": run.MAIN,
        "choices": {level: [names.index(a) for a in (["left", "right", "cannot tell"] if level == 3 else
                    sorted({c["answer"] for c in cards if c["level"] == level}))] for level in (1, 2, 3)},
        "icons": {name: png(draw_object(name, 64)) for name in OBJECTS},
        "table": main_table(result), "after": afterwards_tables(result),
    }


def main():
    note = plain(NOTE.read_text())
    page = PAGE
    for name, quote in QUOTES.items():
        if quote not in note:
            raise ValueError(f"the result note no longer says: {quote}")
        page = page.replace(f"__{name.upper()}__", quote)
    data = build_data(json.loads(run.RESULT.read_text()))
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    OUT.write_text(page.replace("__DATA__", text), encoding="utf-8")
    print(OUT.name, OUT.stat().st_size, "bytes")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>The toddler who never went to school</title>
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
.near { display: grid; grid-template-columns: 108px minmax(0, 1fr) 52px 52px; gap: 4px 10px; align-items: center; font-size: .9rem; margin: 0 0 12px; }
.near > :nth-child(4n), .near > :nth-child(4n + 3) { text-align: right; font-variant-numeric: tabular-nums; }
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
  .near { grid-template-columns: 92px minmax(0, 1fr) 48px 48px; gap: 4px 8px; }
  .scroll th:first-child { min-width: 120px; max-width: 150px; }
}
</style>
</head>
<body>
<main>
<h1>The toddler who never went to school</h1>
<p>Pick a level and a card, answer it yourself, then see what the toddler says and whether a lazy player does better.</p>

<div id="levels" class="row" role="group" aria-label="Level"></div>
<div id="kinds" class="row" role="group" aria-label="Kind of card"></div>

<section class="two" aria-label="One card">
  <div>
    <div class="row" id="sets" role="group" aria-label="Card set"></div>
    <label>Card <select id="card"></select></label>
    <div class="row">
      <button id="next">Next card</button>
      <button id="failure"></button>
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

<p class="gap">The toddler is <strong>solved, not trained</strong>: a few matrix solves try to copy the map from question to answer that a
  finished text model, the teacher, has. There are two ways through it. <strong>The toddler</strong> starts from cheap features: which words, and which
  ordered pairs of nearby words, are in the question. <strong>The step</strong> starts from the teacher's own numbers for the question, so
  it tests only the step from question to answer. Both squeeze the question into 64 numbers and then pick the closest of all 24 answers.
  They are not told the level.</p>

<h2>What came out</h2>
<p>Quoted from <code>notes/results/08-1-solved-toddler.md</code>. The "kill rule" was fixed before the first real score: unless both the toddler and
  the step beat the average answer and their copies fitted on shuffled answers at level 1, in at least four of five sets, the idea was dead.</p>
<blockquote><strong>__MAIN__</strong></blockquote>
<blockquote>__PASSED__ [...] __PIPELINE__</blockquote>
<blockquote>__CLAIMS__</blockquote>

<h2>The ladder</h2>
<p>All test cards, five card sets, each with its own toddler. A circle is one set, the bar is their mean. Did the toddler get past the lazy player?</p>
<div class="row" id="ladder-levels" role="group" aria-label="Level of the ladder"></div>
<div class="row" id="sizes" role="group" aria-label="Numbers kept"></div>
<p class="small soft" id="size-note"></p>
<div id="ladder"></div>
<p class="small soft gap">The upright line is chance: one divided by the number of different answers at the level. The number after ± is the standard
  deviation over the five sets. "Average vector" always gives the mean of the answers of that level. The strongest lazy score
  is the best one of each set; its name is the player that is best on average.</p>

<p class="small soft narrow">Swipe the tables sideways to see all columns.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of all scores"><table id="all" class="wide"></table></div>
<p class="small soft">Shuffled answers: the same fit with the answers of the training cards mixed up, mean of 20 runs per set. Nearest question: copy the
  answer of the most similar training question. Strongest lazy player: the best score of each set, then the mean.</p>

<h2>What hides behind 50 %</h2>
<p>At level 2 about half of the "what is on the left?" answers are right. That sounds like a coin flip. Everything in this part was
  <strong>looked at afterwards and decides nothing</strong>. Numbers are the mean of five sets, lowest to highest set in brackets.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of favourites"><table id="favourite" class="middle"></table></div>
<blockquote>__FAVOURITE__</blockquote>
<p class="small soft">About the last row of the table, the note says: "__SAME_TEXT__"</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of the quirk"><table id="quirk" class="middle"></table></div>
<blockquote>__QUIRK__ [...] __SQUARES__</blockquote>
<div class="scroll" tabindex="0" role="region" aria-label="Table of the new object and side"><table id="side"></table></div>
<blockquote>__SIDE__ [...] __SIDE_OPEN__</blockquote>
<blockquote>__OF__</blockquote>

<h2>What hides behind 33 %</h2>
<p>At level 3 there are three possible answers, each right on a third of the cards. Saying "left" to everything gets 33.3 %.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of what is answered at level 3"><table id="said" class="middle"></table></div>
<blockquote>__CONSTANT__</blockquote>
<div class="scroll" tabindex="0" role="region" aria-label="Table with the cannot-tell cards apart"><table id="apart" class="middle"></table></div>
<blockquote>__COSINE__</blockquote>

<h2>Is it the recipe or the straight line?</h2>
<p>These fits use only the step. They were written after the results were known, so they decide nothing.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of the follow-up"><table id="follow" class="wide"></table></div>
<blockquote>__RECIPE__</blockquote>
<blockquote>__UNREPAIRED__</blockquote>
<blockquote>__OPEN__</blockquote>

<h2>Who are the lazy players?</h2>
<dl>
  <dt>Average vector</dt><dd>Gives the mean of the training answers of the level, whatever the question.</dd>
  <dt>Commonest answer</dt><dd>Always gives the answer that was most common in training at that level.</dd>
  <dt>Word counter</dt><dd>Learns which words go with which answer, but never sees the order of the words. The second version
    learned only from the same kind of question.</dd>
  <dt>Nearest training question</dt><dd>Copies the answer of the training question that shares the most words and word pairs. It was not
    in the planned bar, but it does not change any planned comparison.</dd>
  <dt>Coin flip</dt><dd>Level 2, "what is on the left?". Picks one of the two objects in the scene. Its score is worked out, not played.</dd>
  <dt>Name the other one</dt><dd>Level 2, "what is left of the ball?". Names the object that is not in the question. Always right.</dd>
  <dt>One fact</dt><dd>Level 3. Finds the fact about the object you are asked for and repeats its side.</dd>
  <dt>Two end facts</dt><dd>Level 3. Reads the facts about the two objects in the question and skips those in between.</dd>
</dl>

<h2>How far to trust this</h2>
<p>The cards are toy data, made by code. The answers and scores are the saved ones of the real experiment. The cards you can pick are a random
  sample, 40 per kind and set, not chosen by hand, so the counts on them differ a little from the scores of all cards.</p>
<blockquote>__FEATURES__</blockquote>
<blockquote>__LIMIT__</blockquote>
<p class="small soft">Built by <code>demos/build_04_solved_toddler.py</code> from the saved answers and
  <code>notes/results/08-1-solved-toddler.json</code>. The build stops if the answers of all test cards do not add up to the saved scores. Each
  right answer shown here was checked by the separate solver in <code>tests/test_cards_ladder.py</code>. Sets 1 to 5 are the seeds 0 to 4 of the note.</p>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const LEVELS = { 1: "Association", 2: "Relation", 3: "Deduction" };
const WAYS = { toddler: "The toddler", step: "The step" };
const MODELS = Object.keys(WAYS);

const now = { kind: 0, set: 0, card: 0, way: "toddler", twin: false };
const ladder = { level: 1, size: data.main };
const given = new Map(); // "kind set card" -> the visitor's answer

const cardsNow = () => data.sets[now.set][now.kind];
const keyNow = () => [now.kind, now.set, now.card].join(" ");
const nameOf = id => id < 0 ? "a tie, no answer" : data.names[id];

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
  line.append(...head.map(text => { const cell = make("th", text); cell.scope = "col"; return cell; }));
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
const wrongCards = () => cardsNow().map((card, i) => i).filter(i => cardsNow()[i].toddler[0][0] !== cardsNow()[i].answer);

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
  const wrong = wrongCards().length;
  $("failure").textContent = wrong ? `Next card the toddler gets wrong (${wrong} of ${cardsNow().length})` : `The toddler gets none of these ${cardsNow().length} wrong`;
  $("failure").disabled = !wrong;
  openCard(0);
}

function showCard() {
  const card = cardsNow()[now.card], mine = given.get(keyNow()), done = mine !== undefined, level = data.kinds[now.kind].level;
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
  const said = id => card[id][0][0], both = make("div");
  const parts = [
    make("h3", `The toddler says "${nameOf(said("toddler"))}". ${said("toddler") === card.answer ? "Correct." : "Wrong."}`),
    sentence(`The correct answer is "${nameOf(card.answer)}". You said "${nameOf(mine)}": `, mark(mine === card.answer), "."),
  ];
  if (card.scene) parts.push(scene(card.scene, nameOf(card.answer)));
  if (card.lines) {
    parts.push(make("p", card.lines.length === 1 ? "The two objects in the question can only be this way round:" : "Both of these rows fit every fact, so nobody can tell:"));
    for (const names of card.lines) parts.push(line(names, card.asked));
  }
  const ways = make("div", undefined, "row");
  ways.setAttribute("role", "group");
  ways.setAttribute("aria-label", "Whose answers");
  const showWay = way => {
    now.way = way;
    press(ways, way);
    both.replaceChildren(...details(card));
  };
  picker(ways, Object.entries(WAYS), showWay);
  parts.push(ways, both, everyone(card, mine));
  showWay(now.way);
  return parts;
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

// The closest answers, and what the same player says to similar questions.
function details(card) {
  const list = make("div", undefined, "near"), who = WAYS[now.way];
  list.append(...["Closest answers", "", "decides", "plain"].map(text => make("span", text, "small soft")));
  for (const [id, decides, plain, place] of card[now.way]) {
    const track = make("div", undefined, "track model"), fill = make("div", undefined, "fill");
    fill.style.width = 100 * Math.max(0, decides) + "%";
    track.append(fill);
    const name = make("span", `${place}. ${nameOf(id)}`, place === 1 ? "top1" : "");
    if (id === card.answer) name.append(make("span", " (correct)", "small"));
    list.append(name, track, make("span", decides.toFixed(3)), make("span", plain.toFixed(3)));
  }
  const parts = [list, make("p", `Cosine between its answer and each possible answer. "Decides": after the average training answer is taken away; the highest wins. "Plain": without that, nearly all answers look close.`, "small soft")];
  const count = (names, numbers) => names.map((name, i) => `"${name}" ${numbers[i]}`).join(", ");
  if (card.twin) parts.push(twin(card, who));
  if (card.habit) {
    const { names, of, right } = card.habit, level = data.kinds[now.kind].level;
    const rest = of - card.habit[now.way].reduce((a, b) => a + b, 0);
    parts.push(make("p", `${level === 2 ? `All ${of} questions of this kind about these two objects` : `All ${of.toLocaleString("en")} questions of this kind`} in this set.
      ${who} says ${count(names, card.habit[now.way])}${rest ? `, something else ${rest}` : ""}. Correct would be ${count(names, right)}.`));
  }
  return parts;
}

// The same scene and wording, asked for the opposite side.
function twin(card, who) {
  const box = make("div"), other = card.twin;
  if (!now.twin) {
    const button = make("button", "Now ask for the opposite side");
    button.id = "twin";
    button.onclick = () => { now.twin = true; const open = twin(card, who); box.replaceWith(open); open.focus({ preventScroll: true }); };
    box.append(button);
    box.style.marginBottom = "12px";
    return box;
  }
  const first = card[now.way][0][0], second = other[now.way];
  box.tabIndex = -1;
  box.append(sentence(make("strong", "Opposite side: "), other.text), sentence(`${who} says "${nameOf(second)}": `, mark(second === other.answer),
    `. ${first === second ? "The same answer as before, although the question changed." : "Its answer changed with the question."}`));
  return box;
}

function lazyOrder(kind) {
  return Object.keys(kind.lazy);
}

function everyone(card, mine) {
  const kind = data.kinds[now.kind], rows = [];
  const add = (name, id) => {
    const cell = make("td");
    cell.append(mark(id === card.answer));
    rows.push([name, nameOf(id), cell]);
  };
  add("You", mine);
  for (const way of MODELS) add(WAYS[way], card[way][0][0]);
  add("Average vector", card.lazy["average vector"]);
  for (const player of lazyOrder(kind)) {
    if (player in card.lazy) add(kind.lazy[player].name, card.lazy[player]);
    else rows.push([kind.lazy[player].name, "either object", "correct half of the time"]);
  }
  const box = make("table");
  box.id = "everyone";
  return table(box, "Everyone on this card", ["Player", "Answer", ""], rows);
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
  const kind = data.kinds[now.kind], mine = [];
  for (const [key, answer] of given) {
    const [k, set, card] = key.split(" ").map(Number);
    if (k === now.kind) mine.push([data.sets[set][k][card], answer]);
  }
  const count = pick => mine.filter(([card, answer]) => pick(card, answer) === card.answer).length;
  const own = pick => mine.length ? `${count(pick)} of ${mine.length} right on your cards` : "";
  const yours = count((card, answer) => answer);
  const rows = [bar("You", mine.length ? yours / mine.length : 0, mine.length ? `${yours} of ${mine.length}` : "no answers yet",
    mine.length ? "Your cards of this kind" : "Answer the card to start", "", kind.chance.value)];
  for (const way of MODELS) {
    const score = kind.ways[way][data.main];
    rows.push(bar(WAYS[way], score.seeds[now.set], score.each[now.set], own(card => card[way][0][0]), "model", kind.chance.value));
  }
  rows.push(bar("Average vector", kind.average.seeds[now.set], kind.average.each[now.set], own(card => card.lazy["average vector"]), "", kind.chance.value));
  for (const player of lazyOrder(kind)) {
    const { name, score } = kind.lazy[player];
    const played = mine.length && !(player in mine[0][0].lazy) ? "Worked out, not played" : own(card => card.lazy[player]);
    rows.push(bar(name, score.seeds[now.set], score.each[now.set], played, player === kind.best.player ? "bar" : "", kind.chance.value));
  }
  $("scores").replaceChildren(...rows);
  $("legend").textContent = `Except for yours, the bars count all ${kind.texts[now.set].toLocaleString("en")} questions of this kind in set ${now.set + 1} (split ${kind.split}).
    Upright line: chance, ${kind.chance.text}. The strongest lazy player is the one with the best mean over all five sets.`;
}

/* ---------- the ladder ---------- */
function showLadder() {
  press($("ladder-levels"), ladder.level);
  press($("sizes"), ladder.size);
  $("size-note").textContent = `Numbers kept from the question. Only ${data.main} was planned to decide; the other sizes are shown beside it.`;
  $("ladder").replaceChildren(...data.kinds.filter(kind => kind.level === ladder.level).map(kind => {
    const box = make("section"), chance = kind.chance.value;
    const five = (title, score, className) => bar(title, score.mean, score.text, `Sets from ${score.reach}`, className, chance, score.seeds);
    box.append(make("h3", kind.name), make("p", `${kind.new} Split ${kind.split}, chance ${kind.chance.text}.`, "small soft"),
      five("The toddler", kind.ways.toddler[ladder.size], "model"), five("The step", kind.ways.step[ladder.size], "model"),
      five(kind.best.name, kind.best, "bar"), five("Average vector", kind.average, ""));
    if (kind.gaps.toddler) box.append(make("p", `With ${data.main} numbers, minus the strongest lazy player (95 % interval over the five sets): toddler ${kind.gaps.toddler},
      step ${kind.gaps.step}.`, "small"));
    return box;
  }));
}

/* ---------- start ---------- */
const levelOptions = Object.entries(LEVELS).map(([level, name]) => [level, `${level}. ${name}`]);
picker($("levels"), levelOptions, level => openKind(data.kinds.findIndex(kind => kind.level === Number(level))));
picker($("sets"), data.sets.map((_, i) => [i, "Set " + (i + 1)]), openSet);
picker($("ladder-levels"), levelOptions, level => { ladder.level = Number(level); showLadder(); });
picker($("sizes"), data.sizes.map(size => [size, size === 768 ? "all 768" : size + " numbers"]), size => { ladder.size = size; showLadder(); });
$("card").onchange = () => openCard(Number($("card").value));
$("next").onclick = () => openCard((now.card + 1) % cardsNow().length, true);
$("failure").onclick = () => {
  const wrong = wrongCards();
  openCard(wrong.find(i => i > now.card) ?? wrong[0], true);
};
openKind(0);
showLadder();

const four = ["The toddler", "The step", "Simulated coin", "Perfect reader"];
table($("all"), "Percent right with 64 numbers, mean ± standard deviation over five sets", ["Cards", ...four.slice(0, 2), "Strongest lazy player", "Chance", "Average vector",
  "Commonest answer", "Shuffled answers, toddler / step", "Nearest question, cheap features / teacher"], data.table);
table($("favourite"), `Level 2, "what is on the left?", new pairs, percent`, ["", ...four], data.after.favourite);
table($("quirk"), "The same cards, percent right (50 is the bar without such an object)", ["", "Word counter", "The toddler", "The step", "Squares and products (follow-up)"], data.after.quirk);
table($("side"), `Level 2, "what is on the left?", new object and side, percent right (chance 5, coin flip 50)`, ["", "The toddler", "The step"], data.after.side);
table($("said"), "What is answered at level 3, percent of all answers", ["", '"left"', '"right"', '"cannot tell"', "Another word"], data.after.said);
table($("apart"), "Percent right at level 3, by the right answer (chance 33.3)", ["", "The toddler", "The step", "One fact", "Two end facts"], data.after.apart);
table($("follow"), "Percent right, four fits of the step and the lazy player (chance: 5 in the first three columns, 33.3 in the last two)", ["Fit", 'New pair, "left of the ...?"', 'New pair, "on the left?"', 'New object and side, "on the left?"', "Three objects", "Four or five objects"], data.after.follow);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
