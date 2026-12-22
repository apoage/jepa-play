"""Build demos/01-cards-and-rulers.html: the cards, and a guessing game with the fake teachers.

    JAX_PLATFORMS=cpu .venv/bin/python demos/build_01_cards_and_rulers.py

Every picture, caption and score comes from jepa_play and from the fake teachers in tests/test_measure.py.
All seeds are fixed, so a second run writes the same file.
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import test_measure as fakes  # noqa: E402  (the fake teachers live in the tests)
from jepa_play import measure  # noqa: E402
from jepa_play.cards.shapes import draw_object  # noqa: E402
from jepa_play.cards.sides import make_cards  # noqa: E402

OUT = Path(__file__).with_name("01-cards-and-rulers.html")
CARD_SEED = 0
JITTER = 4
SHUFFLES = 40
PROBE_DRAWS = 40  # as in the tests
QUICK_DRAWS = 400  # "two languages" is all or nothing per draw, so its average needs many draws
KINDS = ["axis only", "two languages", "good", "object only", "random pair", "offset"]


def png(picture):
    file = io.BytesIO()
    Image.fromarray(picture).save(file, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()


def card_data():
    cards = make_cards(CARD_SEED, sizes=(32, 256), jitter=JITTER)
    pixels = cards["pictures"][32].reshape(len(cards["picture_recipe"]), -1) / 255
    rows = (pixels, cards["picture_object"], cards["picture_side"], fakes.OPPOSITES)
    shuffled = measure.shuffled_probes(*rows, runs=SHUFFLES)
    return {
        "objects": cards["objects"],
        "sides": cards["sides"],
        "captions": cards["captions"],  # recipe id = 4 * object + side
        "jitter": JITTER,
        "thumbs": [png(draw_object(name, 64)) for name in cards["objects"]],
        "small": [png(p) for p in cards["pictures"][32]],  # picture id = recipe id * jitter + version
        "large": [png(p) for p in cards["pictures"][256]],
        "pixels": {
            "probe": measure.linear_probe(*rows)["accuracy"],
            "shuffled": shuffled["mean"],
            "low": min(shuffled["accuracies"]),
            "high": max(shuffled["accuracies"]),
        },
    }


def quick_scores(kind, seed):
    text, image = fakes.teacher(kind, seed)
    found = fakes.full_retrieve(text, image)
    analogy, lazy = fakes.analogy(text)
    raw = fakes.main_groups(image)
    centred = fakes.main_groups(image - image.mean(axis=0))
    return {
        "match": found["accuracy"],
        "match_lr": found["opposites"]["0 vs 1"]["accuracy"],
        "match_tb": found["opposites"]["2 vs 3"]["accuracy"],
        "transfer_lr": fakes.transfer(text, image)[0],
        "analogy": analogy,
        "lazy": lazy,
        "same_raw": raw[2],
        "opposite_raw": raw[0],
        "same_centred": centred[2],
        "opposite_centred": centred[0],
    }


def probe_scores(kind, seed):
    text, image = fakes.teacher(kind, seed)
    ids = (fakes.OBJECT_IDS, fakes.SIDE_IDS, fakes.OPPOSITES)
    from_image = measure.linear_probe(image, *ids, seed=seed)
    return {
        "probe_text": measure.linear_probe(text, *ids, seed=seed)["accuracy"],
        "probe_image": from_image["accuracy"],
        "probe_lr": from_image["opposites"]["0 vs 1"]["accuracy"],
    }


def over_draws(function, kind, draws):
    """Mean over freshly drawn teachers, and the range that holds the middle 80 % of the draws."""
    results = [function(kind, seed) for seed in range(draws)]
    summary = {}
    for name in results[0]:
        values = [one[name] for one in results]
        low, high = np.quantile(values, [0.1, 0.9])
        # Rounded, so the last bits of the arithmetic cannot change the file.
        summary[name] = {"mean": round(float(np.mean(values)), 4), "low": round(low, 4), "high": round(high, 4)}
    return summary


def main():
    teachers = {}
    for kind in KINDS:
        teachers[kind] = over_draws(quick_scores, kind, QUICK_DRAWS) | over_draws(probe_scores, kind, PROBE_DRAWS)
        print(kind, {name: score["mean"] for name, score in teachers[kind].items()}, flush=True)
    cards = card_data()
    print("raw pixels", cards["pixels"])
    data = {
        "cards": cards,
        "teachers": teachers,
        "chance4": 1 / fakes.SIDES,
        "chance2": 1 / 2,
        "analogy_choices": fakes.OBJECTS * fakes.SIDES - 3,  # all captions but the three in the question
        "probe_draws": PROBE_DRAWS,
        "quick_draws": QUICK_DRAWS,
        "shuffles": SHUFFLES,
    }
    text = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    OUT.write_text(PAGE.replace("__DATA__", text), encoding="utf-8")
    print(OUT.name, OUT.stat().st_size, "bytes")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Cards and rulers</title>
<link rel="icon" href="data:,">
<style>
:root {
  --page: #f7f7f4; --panel: #ffffff; --ink: #1d2023; --soft: #565c63; --line: #d5d7d6; --edge: #858b90;
  --track: #e6e8e7; --accent: #17697a; --on-accent: #ffffff; --tint: #e3eff1;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #15181a; --panel: #1e2224; --ink: #e9e9e5; --soft: #a9b0b5; --line: #353b3f; --edge: #7b848a;
    --track: #32383b; --accent: #6fc0cf; --on-accent: #0e2429; --tint: #20383e;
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
button:hover { border-color: var(--accent); }
button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
button:disabled { cursor: default; color: var(--soft); border-color: var(--line); }
button.main { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
[tabindex="-1"]:focus { outline: none; }
.row { display: flex; flex-wrap: wrap; gap: 8px; }
.two { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 32px; margin-top: 20px; }

/* the cards */
.pictures { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
figure { margin: 0; }
figure > img { display: block; width: 100%; aspect-ratio: 1; border: 1px solid var(--edge); }
#small { image-rendering: pixelated; }
figcaption { margin-top: 6px; }
#actual { width: 32px; height: 32px; vertical-align: middle; margin-left: 4px; }
.flip { display: flex; align-items: center; gap: 12px; margin: 14px 0; }
#captions { margin: 0; padding: 0; list-style: none; }
#captions li { padding: 6px 0; border-top: 1px solid var(--line); }
#objects { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-bottom: 20px; }
#objects button { padding: 4px 0; font-size: .78rem; min-width: 0; line-height: 1.3; }
#objects img { display: block; width: 36px; height: 36px; margin: 2px auto 3px; }

/* the scores */
#pick { margin: 20px 0 0; }
#game { margin-top: 20px; }
.score.giveaway + .score.giveaway { margin-top: 8px; }
#game .group + .group { margin-top: 24px; }
.score { padding: 8px 0 10px; }
.score .top { display: flex; justify-content: space-between; gap: 12px; align-items: baseline; }
.score .value { font-weight: 650; font-variant-numeric: tabular-nums; white-space: nowrap; }
.score.giveaway { background: var(--tint); margin: 0 -10px; padding: 8px 10px 10px; border-radius: 6px; }
#legend { margin-top: 16px; }
.tag { font-size: .8rem; font-weight: 650; }
.track { position: relative; height: 12px; background: var(--track); margin: 6px 0 8px; border-radius: 0 4px 4px 0; }
.fill { height: 100%; background: var(--accent); border-radius: 0 4px 4px 0; }
.chance { position: absolute; top: -4px; bottom: -4px; width: 2px; background: var(--ink); box-shadow: 0 0 0 1px var(--panel); }
#guesses { display: grid; gap: 8px; }
#guesses button { text-align: left; }
#guesses .picked { border: 2px solid var(--ink); color: var(--ink); }
#guesses .truth { background: var(--tint); border: 2px solid var(--accent); color: var(--ink); }
#answer { margin-top: 20px; }
@media (min-width: 850px) { .narrow { display: none; } }
.scroll { overflow-x: auto; margin: 16px 0; }
table { border-collapse: collapse; font-size: .875rem; min-width: 800px; width: 100%; }
th, td { padding: 7px 8px; border-bottom: 1px solid var(--line); text-align: right; vertical-align: bottom; }
td { font-variant-numeric: tabular-nums; }
thead th { width: 12%; }
th:first-child { text-align: left; width: 28%; min-width: 190px; position: sticky; left: 0; background: var(--page); }
tbody th { font-weight: 400; }
@media (max-width: 760px) {
  .two { grid-template-columns: minmax(0, 1fr); gap: 24px; }
  h2 { margin-top: 44px; }
  table { min-width: 640px; }
  th:first-child { min-width: 130px; width: 130px; }
  #objects { gap: 4px; }
  #objects button { font-size: .7rem; }
}
</style>
</head>
<body>
<main>
<h1>Cards and rulers</h1>
<p>Pick an object and a side, then flip through the versions of the same card.</p>

<section class="two" aria-label="The cards">
  <div>
    <div class="pictures">
      <figure><img id="large" alt=""><figcaption class="small soft">256 × 256 pixels</figcaption></figure>
      <figure><img id="small" alt=""><figcaption class="small soft">32 × 32 pixels, enlarged. Real size:
        <img id="actual" alt=""></figcaption></figure>
    </div>
    <div class="flip">
      <button id="back" aria-label="Previous version">Back</button>
      <span id="version" aria-live="polite"></span>
      <button id="next" aria-label="Next version">Next</button>
    </div>
    <h3>Its three captions</h3>
    <ul id="captions"></ul>
  </div>
  <div>
    <h3>Object</h3>
    <div id="objects" role="group" aria-label="Object"></div>
    <h3>Side</h3>
    <div id="sides" class="row" role="group" aria-label="Side"></div>
  </div>
</section>

<h2 id="game-title" tabindex="-1">Can you spot the bad teacher?</h2>
<p>Look at a mystery teacher's scores, ask it the extra question, and guess what is wrong with it. (A teacher is a model that
  turns each picture and each caption into a list of numbers. The scores test whether those numbers hold the side.)</p>
<p><strong>No real teacher has been measured yet.</strong> These five are fakes made from random numbers, each built with a
  known fault or with none.</p>
<div id="pick" class="row" role="group" aria-label="Mystery teacher"></div>
<section id="game" class="two" aria-label="Mystery teacher's scores and your guess">
  <div>
    <div class="group">
      <h3>Which of the four sides is it?</h3>
      <div id="four"></div>
    </div>
    <div class="group">
      <h3>Is it left, or right?</h3>
      <button id="ask" class="main">Ask only: left or right?</button>
      <div id="pair" tabindex="-1"></div>
    </div>
    <p class="small soft" id="legend"></p>
  </div>
  <div>
    <h3>What is wrong with it?</h3>
    <div id="guesses"></div>
    <div id="answer" tabindex="-1" aria-live="polite"></div>
  </div>
</section>

<h2>What you just saw</h2>
<p>A <strong>teacher</strong> is a finished model that turns a picture or a caption into a list of numbers. A small student
  model could learn from those numbers, but only if they contain what we want to teach. Here that is one simple thing: which
  side of the picture the object is on.</p>
<p>The <strong>cards</strong> are drawn by code, so picture, captions and label cannot disagree. Every object is its own mirror
  image, so the drawing gives no hint of left or right. The versions change the size and position a little, never the side.</p>
<p>The <strong>rulers</strong> are the scores. <span id="point"></span></p>
<p><strong>One real result:</strong> <span id="pixels"></span></p>

<h2>All the numbers</h2>
<p id="offset-note"></p>
<p class="small soft narrow">Swipe the table sideways to see all six teachers.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of all scores"><table id="table"></table></div>
<p class="small soft" id="table-note"></p>
<p class="small soft">Built by <code>demos/build_01_cards_and_rulers.py</code> from <code>jepa_play/cards</code>,
  <code>jepa_play/measure.py</code> and the fake teachers in <code>tests/test_measure.py</code>.</p>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("data").textContent);
const cards = data.cards;
const $ = id => document.getElementById(id);
const percent = x => Math.round(100 * x) + " %";

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

/* ---------- the cards ---------- */
const card = { object: 0, side: 0, version: 0 };

function choices(box, names, key, pictures) {
  names.forEach((name, i) => {
    const button = make("button");
    if (pictures) {
      const image = make("img");
      image.src = pictures[i];
      image.alt = "";
      button.append(image);
    }
    button.append(name);
    button.onclick = () => { card[key] = i; showCard(); };
    box.append(button);
  });
}

function press(box, chosen) {
  [...box.children].forEach((button, i) => button.setAttribute("aria-pressed", i === chosen));
}

function showCard() {
  const recipe = card.object * cards.sides.length + card.side;
  const picture = recipe * cards.jitter + card.version;
  const words = cards.captions[recipe];
  $("large").src = cards.large[picture];
  $("large").alt = words[1] + ", version " + (card.version + 1);
  $("small").src = $("actual").src = cards.small[picture];
  $("small").alt = "The same card with 32 by 32 pixels";
  $("version").textContent = "Version " + (card.version + 1) + " of " + cards.jitter;
  $("captions").replaceChildren(...words.map(one => make("li", one)));
  press($("objects"), card.object);
  press($("sides"), card.side);
}

function flip(step) {
  card.version = (card.version + step + cards.jitter) % cards.jitter;
  showCard();
}

choices($("objects"), cards.objects, "object", cards.thumbs);
choices($("sides"), cards.sides, "side");
$("back").onclick = () => flip(-1);
$("next").onclick = () => flip(1);
showCard();

/* ---------- the guessing game ---------- */
const four = [
  ["match", "Match a picture to its caption", "Four captions of the same object, one per side. Is the closest one the correct side?"],
  ["probe_text", "Read the side from a caption", "A simple reader is trained on some objects and tested on others."],
  ["probe_image", "Read the side from a picture", "The same kind of reader, for pictures."],
];
const pair = [
  ["match_lr", "Match a picture to its caption", "Only the left and right captions to choose from."],
  ["probe_lr", "Read the side from a picture", "Only left and right pictures, only those two answers."],
  ["transfer_lr", "Use the captions' left-right direction on pictures", "Learned from captions of other objects."],
];
const mean = (kind, name) => percent(data.teachers[kind][name].mean);
const faults = [
  ["good", "Nothing. It knows the sides"],
  ["object only", "It knows the object but ignores the side"],
  ["axis only", "It knows sideways from up-down, but not left from right"],
  ["random pair", "It memorised every card and learned no rule"],
  ["two languages", "Its captions and its pictures use different codes"],
];
const answers = {
  "axis only": {
    giveaway: ["match_lr", "probe_lr", "transfer_lr"],
    text: k => `With four choices it scores ${mean(k, "match")} where chance is ${percent(data.chance4)}. That looks as if it half
      knows every side. It does not: to this teacher left and right are the same thing, and so are top and bottom. It rules out two sides
      and guesses between the other two. Asked only "left or right?", it scores ${mean(k, "match_lr")}, and there chance is
      ${percent(data.chance2)}. Of the six scores shown here, only the left-or-right ones expose it.`,
  },
  "two languages": {
    giveaway: ["match", "match_lr", "transfer_lr"],
    text: k => `Captions alone and pictures alone are both readable (${mean(k, "probe_text")} and ${mean(k, "probe_image")}).
      But "left" in a caption has nothing to do with "left" in a picture, so every score that compares the two falls to chance on
      average. Each single draw is lucky or unlucky, which is why the range is so wide.`,
  },
  "good": {
    giveaway: [],
    text: k => `This is the healthy one. Every teacher vector is simply "object" plus "side" plus a little noise, and all six
      scores shown here are ${mean(k, "match")}. A ruler that failed this teacher would itself be broken.`,
  },
  "object only": {
    giveaway: ["match", "probe_text", "probe_image"],
    text: k => `The side never enters its numbers, so every score sits near chance: ${mean(k, "match")} with four choices,
      ${mean(k, "match_lr")} with two. This one is easy to catch, because the first group already shows it.`,
  },
  "random pair": {
    giveaway: ["probe_text", "probe_image", "probe_lr", "transfer_lr"],
    text: k => `It has a separate random code for every card, the same for caption and picture. So matching is perfect
      (${mean(k, "match")}). But there is no common idea of "left": a reader trained on some objects is at chance on the others
      (${mean(k, "probe_image")}).`,
  },
};
const order = Object.keys(answers);
const letters = "ABCDE";
let current = 0;
let state = order.map(() => ({ asked: false, guess: null }));

function scoreRow([name, title, help], chance, kind, marked) {
  const score = data.teachers[kind][name];
  const row = make("div", "", "score" + (marked ? " giveaway" : ""));
  const top = make("div", "", "top");
  top.append(make("span", title), make("span", percent(score.mean), "value"));
  const track = make("div", "", "track");
  const fill = make("div", "", "fill");
  fill.style.width = 100 * score.mean + "%";
  const line = make("div", "", "chance");
  line.style.left = `calc(${100 * chance}% - 1px)`;
  track.append(fill, line);
  if (marked) row.append(make("div", "This gave it away", "tag"));
  row.append(top, track, make("div", `Chance ${percent(chance)}. Most draws: ${percent(score.low)} to ${percent(score.high)}.`, "small"),
    make("div", help, "small soft"));
  return row;
}

function showGame() {
  const kind = order[current];
  const { asked, guess } = state[current];
  const answer = answers[kind];
  const marked = name => guess !== null && answer.giveaway.includes(name);
  $("pick").replaceChildren(...order.map((_, i) => {
    const done = state[i].guess === null ? "" : state[i].guess === order[i] ? ": solved" : ": missed";
    const button = make("button", "Teacher " + letters[i] + done);
    button.setAttribute("aria-pressed", i === current);
    button.onclick = () => { current = i; showGame(); $("pick").children[i].focus(); };
    return button;
  }));
  $("four").replaceChildren(...four.map(one => scoreRow(one, data.chance4, kind, marked(one[0]))));
  $("ask").hidden = asked;
  $("pair").replaceChildren(...(asked ? pair.map(one => scoreRow(one, data.chance2, kind, marked(one[0]))) : []));
  $("guesses").replaceChildren(...faults.map(([fault, text]) => {
    const button = make("button", text);
    if (guess !== null) {
      button.disabled = true;
      if (fault === guess) { button.className = "picked"; button.append(" (your guess)"); }
      if (fault === kind) { button.className = "truth"; button.append(" (the answer)"); }
    }
    button.onclick = () => { state[current] = { asked: true, guess: fault }; showGame(); $("answer").focus(); };
    return button;
  }));
  $("answer").replaceChildren();
  if (guess === null) return;
  const right = state.filter((one, i) => one.guess === order[i]).length;
  const left = state.filter(one => one.guess === null).length;
  $("answer").append(make("h3", guess === kind ? "Correct." : "Not this time."), make("p", answer.text(kind)));
  const again = make("button", left ? "Next teacher" : "Start over", "main");
  again.onclick = () => {
    if (left) {
      do current = (current + 1) % order.length; while (state[current].guess !== null);
    } else {
      state = order.map(() => ({ asked: false, guess: null }));
      current = 0;
    }
    showGame();
    $("game-title").focus();
  };
  $("answer").append(make("p", `${right} solved, ${left} to go.`, "soft"), again);
}

$("ask").onclick = () => { state[current].asked = true; showGame(); $("pair").focus(); };
$("legend").textContent = `The upright line on each bar marks chance. Each score is an average over many freshly drawn
  fakes of the same kind: ${data.probe_draws} draws for the readers, ${data.quick_draws} for the rest. "Most draws" is the
  range that holds the middle 80 % of them.`;
showGame();

/* ---------- explanations and the table ---------- */
$("point").textContent = `A score means little without the right chance level beside it. A teacher that cannot tell left from
  right can still score about ${percent(data.chance4 * 2)} with four choices, twice the chance level, just by knowing sideways from up-down.
  So the measuring kit also compares opposite sides directly.`;
$("pixels").textContent = `there is no teacher in this one. We gave the reader the plain 32 × 32 pixels of all
  ${cards.small.length} cards. It named the side of objects it had never seen in ${percent(cards.pixels.probe)} of cases; chance
  is ${percent(data.chance4)}. With shuffled labels it fell to ${percent(cards.pixels.shuffled)} on average, between
  ${percent(cards.pixels.low)} and ${percent(cards.pixels.high)} in ${data.shuffles} runs. So the side is plainly visible in the
  pictures. It says nothing yet about whether a real teacher keeps it.`;

const names = { "good": "healthy", "object only": "object only", "axis only": "sideways or up-down only",
  "random pair": "memorised", "two languages": "two codes", "offset": "healthy, with a big offset" };
const c4 = "chance " + percent(data.chance4), c2 = "chance " + percent(data.chance2);
const tableRows = [
  ["match", "Match, four sides", c4], ["probe_text", "Read a caption, four sides", c4],
  ["probe_image", "Read a picture, four sides", c4], ["match_lr", "Match, left or right", c2],
  ["match_tb", "Match, top or bottom", c2], ["probe_lr", "Read a picture, left or right", c2],
  ["transfer_lr", "Caption direction on pictures", c2],
  ["analogy", "Analogy", "chance " + (100 / data.analogy_choices).toFixed(1) + " %"],
  ["lazy", "Analogy, lazy shortcut", "same chance"],
  ["same_raw", "Likeness, same card", "1 = same direction"], ["opposite_raw", "Likeness, opposite sides", "1 = same direction"],
  ["same_centred", "Same card, average removed", "1 = same direction"],
  ["opposite_centred", "Opposite sides, average removed", "1 = same direction"],
];
const kinds = ["good", "offset", "object only", "axis only", "random pair", "two languages"];
const head = make("tr");
head.append(...["Ruler", ...kinds.map(kind => names[kind])].map(text => { const c = make("th", text); c.scope = "col"; return c; }));
const thead = make("thead"), tbody = make("tbody");
thead.append(head);
for (const [name, title, note] of tableRows) {
  const row = make("tr"), first = make("th", title);
  first.scope = "row";
  first.append(make("div", note, "small soft"));
  const likeness = name.endsWith("raw") || name.endsWith("centred");
  row.append(first, ...kinds.map(kind =>
    make("td", likeness ? data.teachers[kind][name].mean.toFixed(2).replace("-0.00", "0.00") : mean(kind, name))));
  tbody.append(row);
}
$("table").append(thead, tbody);
const offset = data.teachers["offset"];
$("offset-note").textContent = `The table spoils the game. It also holds a sixth fake that was not in it: a healthy teacher whose
  vectors all share one big offset. The scores do not mind, but by raw likeness its opposite sides look the same
  (${offset.opposite_raw.mean.toFixed(3)}, where 1 is the same direction). Take the average away and they come apart
  (${offset.opposite_centred.mean.toFixed(2)}).`;
$("table-note").textContent = `Analogy asks: ball left minus ball right plus star right, is that nearest to star left? The lazy
  shortcut looks only at star right. If the shortcut scores as high as the analogy, the analogy proves nothing.
  That is why the "object only" teacher gets ${mean("object only", "analogy")} without knowing any side: it finds the star, and only three star captions are left to
  choose from. The shortcut is also a second
  warning about the "sideways or up-down only" teacher. Comparing top with bottom exposes it as well.`;
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
