"""Build demos/02-ladder.html: a quiz with the ladder cards, next to the scores of the lazy players.

    JAX_PLATFORMS=cpu .venv/bin/python demos/build_02_ladder.py

Every card, picture and lazy score comes from jepa_play/cards/ladder.py. The solver in tests/test_cards_ladder.py checks
each quiz answer from its text. All seeds are fixed, so a second run writes the same file.
"""
import base64
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import test_cards_ladder as checks  # noqa: E402  (the second solver lives in the tests)
from jepa_play.cards import ladder  # noqa: E402
from jepa_play.cards.ladder import CANNOT_TELL, OPPOSITE, draw_picture, lazy_scores, make_ladder  # noqa: E402
from jepa_play.cards.shapes import draw_object  # noqa: E402

OUT = Path(__file__).with_name("02-ladder.html")
SEEDS = (0, 1, 2)  # the quiz uses the first, the others show how much the lazy scores move
QUIZ_CARDS = 30  # per kind; level 1 has only 21
SIZE = 192

# The kinds of card in the quiz: level, name, and which cards belong to it. All are held back from training.
KINDS = {
    "pairs": (1, "Known pair, new wording", lambda c: c["split"] == "test_wording"),
    "on_pair": (2, "New pair of objects", lambda c: c["held_out"] == "pair" and c["recipe"][1][0] == "on"),
    "on_side": (2, "New object and side", lambda c: c["held_out"] == "object_side" and c["recipe"][1][0] == "on"),
    "of": (2, "What is left of the ...?", lambda c: c["split"] == "test_combination" and c["recipe"][1][0] == "of"),
    "triple": (3, "Three objects", lambda c: c["split"] == "test_combination"),
    "longer": (3, "Four or five objects", lambda c: c["split"] == "test_longer"),
}
PLAYERS = ("chance", "commonest", "coin", "word_bag", "one_fact", "end_facts")


def png(pixels):
    file = io.BytesIO()
    Image.fromarray(pixels).save(file, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()


def cards_of(cards, kind):
    level, _, belongs = KINDS[kind]
    return [card for card in cards if card["level"] == level and belongs(card)]


def scores_by_kind(cards):
    """lazy_scores groups by split, so each kind gets its own split name. The train cards stay as they are."""
    train = [card for card in cards if card["split"] == "train"]
    named = [card | {"split": kind} for kind in KINDS for card in cards_of(cards, kind)]
    scores = lazy_scores(train + named)
    result = {kind: scores[KINDS[kind][0], kind] for kind in KINDS}
    for kind in KINDS:
        if KINDS[kind][0] == 2:  # a coin flip between the objects named on the card, one of which is the answer
            result[kind]["coin"] = float(np.mean([1 / len(names_in(card)) for card in cards_of(cards, kind)]))
    return result


def pick_quiz(cards, kind, rng):
    """Some cards, one wording each. On level 3 every answer and every length comes equally often."""
    groups = {}
    for card in cards_of(cards, kind):
        group = (card["answer"], len(card["recipe"][0])) if card["level"] == 3 else ""
        groups.setdefault(group, []).append(card)
    chosen = []
    for group in groups.values():
        order = rng.permutation(len(group))[:QUIZ_CARDS // len(groups)]
        chosen += [group[i] for i in order]
    chosen = [chosen[i] for i in rng.permutation(len(chosen))]
    return [card | {"questions": [card["questions"][rng.integers(len(card["questions"]))]]} for card in chosen]


def arrangements(card):
    """Every order of the objects, from left to right, that fits the facts of a level 3 card."""
    facts, _ = card["recipe"]
    names = sorted({name for a, _, b in facts for name in (a, b)})
    return [line for line in itertools.permutations(names)
            if all(line.index(a) < line.index(b) for a, _, b in facts)]


def lines_to_show(card):
    """One arrangement if the answer is certain, else one with x on each side of y."""
    _, (_, x, y) = card["recipe"]
    lines = arrangements(card)
    left = [line for line in lines if line.index(x) < line.index(y)]
    right = [line for line in lines if line.index(x) > line.index(y)]
    assert (card["answer"] == CANNOT_TELL) == bool(left and right)
    return [found[0] for found in (left, right) if found]


def quiz_data(cards, picture_id):
    """The quiz cards, each with what every lazy player scores on it (0 or 1)."""
    rng = np.random.default_rng(0)
    quiz = {kind: pick_quiz(cards, kind, rng) for kind in KINDS}
    # One made-up split per card, so that lazy_scores marks each card by itself.
    single = [card | {"split": f"{kind} {i}"} for kind in KINDS for i, card in enumerate(quiz[kind])]
    marks = lazy_scores([card for card in cards if card["split"] == "train"] + single)
    data = {}
    for kind, chosen in quiz.items():
        data[kind] = []
        for i, card in enumerate(chosen):
            text, = card["questions"]
            if card["level"] > 1:
                assert checks.solve(text) == card["answer"], text
            mark = marks[card["level"], f"{kind} {i}"]
            data[kind].append({
                "text": text,
                "answer": card["answer"],
                "picture": picture_id(card["question_picture"]),
                "answer_picture": picture_id(card["answer_picture"]),
                "lines": lines_to_show(card) if card["level"] == 3 else [],
                "lazy": {name: round(mark[name]) for name in PLAYERS[1:] if name in mark},
            })
    return data


def split_rows(cards):
    """For every level: each split with its size, what is new on it, and one example."""
    train = {level: [card for card in cards if card["level"] == level and card["split"] == "train"] for level in (1, 2, 3)}
    seen_pairs = {frozenset((a, b)) for card in train[2] for a, _, b in card["recipe"][0]}
    seen_sides = {place for card in train[2] for a, side, b in card["recipe"][0] for place in ((a, side), (b, OPPOSITE[side]))}
    seen_triples = {names_in(card) for card in train[3]}
    train_recipes = {level: {card["recipe"] for card in train[level]} for level in train}
    assert max(len(names) for names in seen_triples) == 3

    def new_here(card):
        names = sorted(names_in(card))
        held_out = card["held_out"]
        if held_out == "wording":
            assert card["recipe"] in train_recipes[card["level"]]
            return "The same content is in training, but never in this wording."
        assert card["recipe"] not in train_recipes[card["level"]]
        if held_out == "pair":
            assert frozenset(names) not in seen_pairs
            return f"Training never shows the {names[0]} and the {names[1]} together."
        if held_out == "object_side":
            (a, side, b), = card["recipe"][0]
            name, where = next(place for place in ((a, side), (b, OPPOSITE[side])) if place not in seen_sides)
            return f"At this level, training never shows the {name} {ladder.ON[where]}."
        if held_out == "triple":
            assert frozenset(names) not in seen_triples
            return "Training never uses these three objects in one card."
        if held_out == "length":
            return f"{len(names)} objects. Training never goes past three."
        return "Used to choose settings. Not for learning, and not for the final score."

    names = {"train": "Training", "tune": "Tuning", "test_wording": "New wording", "pair": "New pair",
             "object_side": "New object and side", "triple": "New three objects", "test_longer": "Longer chain"}
    rows = {}
    for level in (1, 2, 3):
        groups = {}
        for card in cards:
            if card["level"] == level:
                key = card["held_out"] if card["split"] == "test_combination" else card["split"]
                groups.setdefault(key, []).append(card)
        first = groups["train"][len(groups["train"]) // 3]
        rows[level] = []
        for key in names:
            if key not in groups:
                continue
            group = groups[key]
            example = group[len(group) // 3]
            if key == "train":
                example = first
            if key == "test_wording":  # the training example again, in other words
                example = next(card for card in group if card["recipe"] == first["recipe"])
            rows[level].append({
                "name": names[key], "code": example["split"], "seen": key == "train", "cards": len(group),
                "text": example["questions"][0], "answer": example["answer"],
                "new": "This is what a model may learn from." if key == "train" else new_here(example),
            })
    return rows


def names_in(card):
    return frozenset(name for a, _, b in card["recipe"][0] for name in (a, b))


def percent(value):
    return f"{100 * value:.0f}%"


def advice(scores, longer):
    """What a model must do on each kind, with the real numbers. bar: the lazy player it has to beat."""
    hidden = [card for card in longer if card["answer"] == CANNOT_TELL and ladder._partial_readers(card)[1] != CANNOT_TELL]
    return {
        "pairs": {"bar": None, "must":
            f"Match the word counter. It already gets {percent(scores['pairs']['word_bag'])}, because the cue word alone gives "
            "the answer away. A perfect score here shows memory, not understanding."},
        "on_pair": {"bar": "word_bag", "must":
            f"Beat {percent(scores['on_pair']['word_bag'])}. The words leave two candidates. To choose between them, a model "
            "must use which object goes with which side."},
        "on_side": {"bar": "coin", "must":
            f"Beat {percent(scores['on_side']['coin'])}, a coin flip between the two objects on the card. The word counter gets only "
            f"{percent(scores['on_side']['word_bag'])}, less than the coin, because it has learned a wrong habit: an object "
            "never seen on a side cannot be the answer there. "
            "A model must trust the card over the habit."},
        "of": {"bar": None, "must":
            f"Nothing here separates a model from the word counter, which gets {percent(scores['of']['word_bag'])}. With two "
            "objects, what is left of the ball is always the other one. A perfect score here is not evidence."},
        "triple": {"bar": "one_fact", "must":
            f"Beat {percent(scores['triple']['one_fact'])}, the score for repeating one fact. A model must join two facts, and "
            "notice when they do not settle the question."},
        "longer": {"bar": "end_facts", "must":
            f"Beat {percent(scores['longer']['end_facts'])}, the score for reading only the two end facts. A model must follow "
            f"every link. The hardest are {len(hidden)} of the {len(longer)} cards: both ends agree, but a link in the middle "
            "breaks the chain, so the answer is “cannot tell”."},
    }


def main():
    ladders = {seed: make_ladder(seed) for seed in SEEDS}
    by_seed = {seed: scores_by_kind(ladders[seed]) for seed in SEEDS}
    cards, scores = ladders[SEEDS[0]], by_seed[SEEDS[0]]
    for kind in KINDS:
        print(kind, {seed: {name: round(value, 3) for name, value in by_seed[seed][kind].items()} for seed in SEEDS})

    pictures = {}  # picture recipe -> number

    def picture_id(recipe):
        return None if recipe is None else pictures.setdefault(recipe, len(pictures))

    quiz = quiz_data(cards, picture_id)
    notes = advice(scores, cards_of(cards, "longer"))
    kinds = []
    for kind, (level, name, _) in KINDS.items():
        kinds.append({
            "id": kind, "level": level, "name": name, "cards": len(cards_of(cards, kind)),
            "split": cards_of(cards, kind)[0]["split"],
            "texts": sum(len(card["questions"]) for card in cards_of(cards, kind)),
            # Rounded, so the last bits of the arithmetic cannot change the file.
            "scores": {player: [round(by_seed[seed][kind][player], 4) for seed in SEEDS]
                       for player in PLAYERS if player in scores[kind]},
            "quiz": quiz[kind], **notes[kind],
        })
    objects = sorted({card["answer"] for card in cards if card["level"] == 2})
    data = {
        "kinds": kinds,
        "choices": {1: sorted({card["answer"] for card in cards if card["level"] == 1}), 2: objects,
                    3: ["left", "right", CANNOT_TELL]},
        "splits": split_rows(cards),
        "pictures": [png(draw_picture(recipe, SIZE)) for recipe in pictures],
        "icons": {name: png(draw_object(name, 64)) for name in objects},
        "total": len(cards),
    }
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    OUT.write_text(PAGE.replace("__DATA__", text), encoding="utf-8")
    print(OUT.name, OUT.stat().st_size, "bytes")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>The ladder: can you beat the lazy players?</title>
<link rel="icon" href="data:,">
<style>
:root {
  --page: #f7f7f4; --panel: #ffffff; --ink: #1d2023; --soft: #565c63; --line: #d5d7d6; --edge: #858b90;
  --track: #e6e8e7; --accent: #17697a; --on-accent: #ffffff; --tint: #e3eff1; --lazy: #858b90;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #15181a; --panel: #1e2224; --ink: #e9e9e5; --soft: #a9b0b5; --line: #353b3f; --edge: #7b848a;
    --track: #32383b; --accent: #6fc0cf; --on-accent: #0e2429; --tint: #20383e; --lazy: #7b848a;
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
button { font: inherit; color: var(--ink); background: var(--panel); border: 1px solid var(--edge);
  border-radius: 6px; padding: 8px 12px; min-height: 44px; cursor: pointer; }
button:hover:enabled { border-color: var(--accent); }
button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
button:disabled { cursor: default; color: var(--soft); border-color: var(--line); }
button.main { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
[tabindex="-1"]:focus { outline: none; }
.row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
.two { display: grid; grid-template-columns: minmax(0, 6fr) minmax(0, 5fr); gap: 40px; margin-top: 20px; }

/* the card */
#question { font-size: 1.25rem; line-height: 1.45; margin: 4px 0 16px; overflow-wrap: anywhere; }
.pictures { display: flex; gap: 12px; margin-bottom: 16px; }
figure { margin: 0; width: 160px; }
figure img { display: block; width: 100%; aspect-ratio: 1; border: 1px solid var(--edge); }
#choices { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 6px; }
#choices.few { grid-template-columns: repeat(3, minmax(0, 1fr)); }
#choices button { padding: 4px 2px; font-size: .85rem; }
#choices.few button { font-size: 1rem; }
#choices .picked { border: 2px solid var(--ink); color: var(--ink); }
#choices .truth { background: var(--tint); border: 2px solid var(--accent); color: var(--ink); font-weight: 650; }
#result { margin-top: 16px; }
.line { display: flex; align-items: center; flex-wrap: wrap; gap: 4px; margin: 0 0 8px; }
.line span { text-align: center; font-size: .78rem; width: 62px; }
.line .asked { font-weight: 650; }
.line img { display: block; width: 40px; height: 40px; margin: 0 auto 2px; }
.line .asked img { outline: 3px solid var(--accent); }

/* the scores */
.score { padding: 8px 0 6px; }
.score.bar { background: var(--tint); margin: 0 -10px; padding: 8px 10px 6px; border-radius: 6px; }
.score .top { display: flex; justify-content: space-between; gap: 12px; align-items: baseline; }
.score .value { font-weight: 650; font-variant-numeric: tabular-nums; white-space: nowrap; }
.tag { font-size: .8rem; font-weight: 650; }
.track { position: relative; height: 12px; background: var(--track); margin: 6px 0 4px; border-radius: 0 4px 4px 0; }
.fill { height: 100%; background: var(--lazy); border-radius: 0 4px 4px 0; }
.you .fill { background: var(--accent); }
.chance { position: absolute; top: -4px; bottom: -4px; width: 2px; background: var(--ink); box-shadow: 0 0 0 1px var(--panel); }

/* the splits */
.split { display: grid; grid-template-columns: 210px minmax(0, 1fr); gap: 4px 24px; padding: 14px 0; border-top: 1px solid var(--line); }
.split p { margin: 0 0 4px; overflow-wrap: anywhere; }
.split.seen { background: var(--tint); margin: 0 -10px; padding: 14px 10px; border-radius: 6px; border: 0; }

.scroll { overflow-x: auto; margin: 16px 0; }
table { border-collapse: collapse; font-size: .875rem; min-width: 780px; width: 100%; }
th, td { padding: 7px 8px; border-bottom: 1px solid var(--line); text-align: right; vertical-align: top; }
td { font-variant-numeric: tabular-nums; white-space: nowrap; }
th:first-child { text-align: left; min-width: 200px; }
tbody th { font-weight: 400; }
td.bar { background: var(--tint); font-weight: 650; }
dl { margin: 0; }
dt { font-weight: 650; margin-top: 12px; }
dd { margin: 0; max-width: 68ch; }
@media (max-width: 760px) {
  .two { grid-template-columns: minmax(0, 1fr); gap: 28px; }
  h2 { margin-top: 44px; }
  .split { grid-template-columns: minmax(0, 1fr); }
  table { min-width: 640px; }
  th:first-child { min-width: 130px; }
  #choices { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  #choices button { font-size: .8rem; }
}
</style>
</head>
<body>
<main>
<h1>Can you beat the lazy players?</h1>
<p>Pick a level, answer the card, and compare your score with players that never understand the question.
  <strong>No model has been trained yet</strong>: the only players are you and a few simple rules.</p>

<div id="levels" class="row" role="group" aria-label="Level"></div>
<div id="kinds" class="row" role="group" aria-label="Kind of card"></div>

<section class="two" aria-label="Quiz">
  <div>
    <p class="small soft" id="count" style="margin:0"></p>
    <p id="question" tabindex="-1"></p>
    <div class="pictures" id="pictures"></div>
    <div id="choices" role="group" aria-label="Your answer"></div>
    <div id="result" aria-live="polite"></div>
    <div class="row" id="after" style="margin-top:16px"></div>
  </div>
  <div>
    <h3>Scores on this kind of card</h3>
    <div id="scores"></div>
    <p class="small soft" id="legend"></p>
    <h3>What a model must do here</h3>
    <p id="must"></p>
  </div>
</section>

<h2>What is seen, and what is held back</h2>
<p>Pick a level to see which cards a model may learn from, and which are kept away for the test.</p>
<div id="split-levels" class="row" role="group" aria-label="Level of the splits"></div>
<div id="splits"></div>

<h2>The bar at each level</h2>
<p>A good score means little until you know what a lazy player gets on the same cards. The first number is the one to beat,
  and it is marked again under the player that sets it. On a phone, slide the table sideways to see every player.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of lazy scores"><table id="table"></table></div>
<p class="small soft">Large number: the card set used on this page (seed 0). Small numbers: the lowest and highest of three card
  sets (seeds 0, 1 and 2). Where there is nothing to beat, the word counter is already perfect. With three objects, the two end facts are
  all the facts, so reading them is the whole task and not a shortcut.</p>
<dl id="musts"></dl>

<h2>Who are the lazy players?</h2>
<dl>
  <dt>Guessing</dt><dd>Picks any of the possible answers blindly. This is the chance level.</dd>
  <dt>Commonest answer</dt><dd>Always gives the answer that was most common in training. If several are equally common, it sticks to one of them.</dd>
  <dt>Coin flip</dt><dd>Level 2 only. Picks one of the two objects named on the card. Its score is worked out, not played.</dd>
  <dt>Word counter</dt><dd>Learns from the training cards which words go with which answer, but never sees the order of the words.
    To it, “cat left of ball” and “ball left of cat” are the same.</dd>
  <dt>One fact</dt><dd>Level 3 only. Finds the fact about the object you are asked for and repeats its side.</dd>
  <dt>Two end facts</dt><dd>Level 3 only. Reads the facts about the two objects in the question and skips those in between.</dd>
</dl>

<h2>What is real here</h2>
<p>The cards are toy data, made by code. The lazy scores are real measurements on those cards. They say how easy the cards are to
  cheat on, and nothing yet about any model. Your own score covers a few cards, so it can swing a lot. The lazy players read only the
  words; at level 2 you also get the picture.</p>
<p class="small soft">Built by <code>demos/build_02_ladder.py</code> from <code>jepa_play/cards/ladder.py</code>. Each quiz answer at
  levels 2 and 3 was checked by the separate solver in <code>tests/test_cards_ladder.py</code>.</p>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const LEVELS = { 1: "Association", 2: "Relation", 3: "Deduction" };
const PLAYERS = { chance: "Guessing", commonest: "Commonest answer", coin: "Coin flip", word_bag: "Word counter", one_fact: "One fact",
  end_facts: "Two end facts" };
const percent = x => (100 * x).toFixed(0) + "%";

// answers[kind id] is the list of answers given so far, so changing the level loses nothing
const answers = Object.fromEntries(data.kinds.map(kind => [kind.id, []]));
let kind = data.kinds[0];
let shown = 0;  // which quiz card is on the table
let splitLevel = 1;

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function image(src, alt) {
  const node = make("img");
  node.src = src;
  node.alt = alt;
  return node;
}

// A row of buttons of which one is pressed.
function picker(box, options, choose) {
  const buttons = options.map(([value, label]) => {
    const button = make("button", label);
    button.onclick = () => choose(value);
    button.dataset.value = value;
    return button;
  });
  box.replaceChildren(...buttons);
}

function press(box, value) {
  for (const button of box.children) button.setAttribute("aria-pressed", button.dataset.value === String(value));
}

function openKind(next) {
  kind = next;
  press($("levels"), kind.level);
  const same = data.kinds.filter(k => k.level === kind.level);
  picker($("kinds"), same.map(k => [k.id, k.name]), id => {
    openKind(data.kinds.find(k => k.id === id));
    $("kinds").querySelector("[aria-pressed=true]").focus();
  });
  $("kinds").hidden = same.length < 2;
  $("kinds").style.display = same.length < 2 ? "none" : "";
  press($("kinds"), kind.id);
  $("must").textContent = kind.must;
  shown = Math.min(answers[kind.id].length, kind.quiz.length - 1);
  showCard();
}

function picture(id, caption, alt) {
  const figure = make("figure");
  figure.append(image(data.pictures[id], alt), make("figcaption", caption, "small soft"));
  return figure;
}

function showCard() {
  const card = kind.quiz[shown];
  const given = answers[kind.id][shown];
  const done = given !== undefined;
  $("count").textContent = `Card ${shown + 1} of ${kind.quiz.length}. ${kind.name}.`
    + (kind.level === 3 ? " Some cards do not give enough facts: then “cannot tell” is the right answer." : "");
  $("question").textContent = card.text;

  const pictures = [];
  if (card.picture !== null) pictures.push(picture(card.picture, "The card's picture", "The scene described in the question"));
  if (done) pictures.push(card.answer === "cannot tell"
    ? picture(card.answer_picture, "Answer picture: blank on purpose", "A black picture")
    : picture(card.answer_picture, "Answer picture", "Picture for the answer: " + card.answer));
  $("pictures").replaceChildren(...pictures);
  $("pictures").style.display = pictures.length ? "" : "none";

  $("choices").className = kind.level === 3 ? "few" : "";
  $("choices").replaceChildren(...data.choices[kind.level].map(choice => {
    const button = make("button", choice);
    button.disabled = done;
    if (done && choice === given) button.classList.add("picked");
    if (done && choice === card.answer) button.classList.add("truth");
    button.onclick = () => {
      answers[kind.id][shown] = choice;
      showCard();
      $("after").firstChild.focus();
    };
    return button;
  }));

  $("result").replaceChildren(...(done ? result(card, given) : []));
  $("after").replaceChildren(...(done ? [nextButton()] : []));
  showScores();
}

function nextButton() {
  const last = shown === kind.quiz.length - 1;
  const button = make("button", last ? "Start these cards again" : "Next card", "main");
  button.onclick = () => {
    if (last) answers[kind.id] = [];
    shown = last ? 0 : shown + 1;
    showCard();
    $("question").focus();
  };
  return button;
}

function result(card, given) {
  const parts = [];
  const verdict = make("p");
  verdict.append(make("strong", given === card.answer ? "Right. " : `Not quite, you said “${given}”. `),
    `The answer is “${card.answer}”.`);
  parts.push(verdict);
  const right = Object.keys(card.lazy).filter(name => card.lazy[name]).map(name => PLAYERS[name].toLowerCase());
  parts.push(make("p", right.length ? `Lazy players that also got it: ${right.join(", ")}.` : "No lazy player got this one."));
  if (card.lines.length) {
    parts.push(make("p", card.lines.length === 1 ? "The two objects in the question can only be this way round:"
      : "Both of these rows fit every fact, so nobody can tell:"));
    for (const names of card.lines) {
      const line = make("div", undefined, "line");
      for (const name of names) {
        const item = make("span", undefined, asked(card, name) ? "asked" : "");
        item.append(image(data.icons[name], ""), name);
        line.append(item);
      }
      parts.push(line);
    }
  }
  return parts;
}

// Is this one of the two objects in the question? It is the last sentence of the text.
function asked(card, name) {
  return card.text.slice(card.text.indexOf(". ")).match(/[a-z]+/g).includes(name);
}

function bar(name, value, text, detail, className) {
  const box = make("div", undefined, "score " + className);
  const top = make("div", undefined, "top");
  const label = make("span", name);
  if (className === "bar") label.append(" ", make("span", "the one to beat", "tag"));
  top.append(label, make("span", text, "value"));
  const track = make("div", undefined, "track");
  const fill = make("div", undefined, "fill");
  fill.style.width = 100 * value + "%";
  const chance = make("div", undefined, "chance");
  chance.style.left = `calc(${100 * kind.scores.chance[0]}% - 1px)`;
  track.append(fill, chance);
  box.append(top, track, make("div", detail, "small soft"));
  return box;
}

function showScores() {
  const given = answers[kind.id];
  const count = given.length;
  const right = given.filter((answer, i) => answer === kind.quiz[i].answer).length;
  const rows = [bar("You", count ? right / count : 0, count ? percent(right / count) : "no answers yet",
    count ? `${right} of ${count} right on your cards` : "Answer the card to start", "you")];
  for (const name of Object.keys(PLAYERS)) {
    if (name === "chance" || !(name in kind.scores)) continue;
    if (name === "coin") {
      rows.push(bar(PLAYERS.coin, kind.scores.coin[0], percent(kind.scores.coin[0]), "Expected score, picking one of the two objects named.",
        name === kind.bar ? "bar" : ""));
      continue;
    }
    const mine = kind.quiz.slice(0, count).filter(card => card.lazy[name]).length;
    const whole = name === "end_facts" && kind.id === "triple" ? " With three objects these are all the facts." : "";
    rows.push(bar(PLAYERS[name], kind.scores[name][0], percent(kind.scores[name][0]), (count ? `${mine} of ${count} right on your cards.` : "") + whole,
      name === kind.bar ? "bar" : ""));
  }
  $("scores").replaceChildren(...rows);
  $("legend").textContent = `Upright line: chance, ${percent(kind.scores.chance[0])}. Your bar counts your cards so far. The lazy bars `
    + `count all ${kind.texts.toLocaleString("en")} questions of this kind (${kind.cards} cards in several wordings, split ${kind.split}).`;
}

function showSplits(level) {
  splitLevel = level;
  press($("split-levels"), level);
  $("splits").replaceChildren(...data.splits[level].map(split => {
    const row = make("div", undefined, "split" + (split.seen ? " seen" : ""));
    const left = make("div");
    left.append(make("strong", split.name), make("div", `${split.seen ? "Seen in training" : "Held back"}, ${split.cards} cards`, "small"),
      make("div", split.code, "small soft"));
    const right = make("div");
    const example = make("p", split.text);
    const answer = make("p", "Answer: ");
    answer.append(make("strong", split.answer));
    right.append(example, answer, make("p", split.new, "small soft"));
    row.append(left, right);
    return row;
  }));
}

function showTable() {
  const head = make("tr");
  head.append(...["Kind of card", "To beat", ...Object.values(PLAYERS)].map(name => {
    const cell = make("th", name);
    cell.scope = "col";
    return cell;
  }));
  const rows = data.kinds.map(k => {
    const row = make("tr");
    const name = make("th", `${LEVELS[k.level]}: ${k.name[0].toLowerCase()}${k.name.slice(1)}`);
    name.scope = "row";
    row.append(name, make("td", k.bar ? percent(k.scores[k.bar][0]) : "nothing", k.bar ? "bar" : "soft"));
    for (const player of Object.keys(PLAYERS)) {
      const scores = k.scores[player];
      const cell = make("td", scores ? percent(scores[0]) : "not used", player === k.bar ? "bar" : scores ? "" : "soft");
      if (scores) {
        const low = percent(Math.min(...scores)), high = percent(Math.max(...scores));
        if (low !== high) cell.append(make("div", `${low} to ${high}`, "small soft"));
      }
      row.append(cell);
    }
    return row;
  });
  const thead = make("thead"), tbody = make("tbody");
  thead.append(head);
  tbody.append(...rows);
  $("table").replaceChildren(thead, tbody);
  for (const k of data.kinds) $("musts").append(make("dt", `${LEVELS[k.level]}: ${k.name[0].toLowerCase()}${k.name.slice(1)}`), make("dd", k.must));
}

const levelOptions = Object.entries(LEVELS).map(([level, name]) => [level, `${level}. ${name}`]);
picker($("levels"), levelOptions, level => openKind(data.kinds.find(k => k.level === Number(level))));
picker($("split-levels"), levelOptions, showSplits);
openKind(kind);
showSplits(splitLevel);
showTable();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
