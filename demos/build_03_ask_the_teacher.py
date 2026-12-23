"""Build demos/03-ask-the-teacher.html: what the real teacher does with left, right, top and bottom.

    OPENBLAS_NUM_THREADS=1 .venv/bin/python demos/build_03_ask_the_teacher.py

Needs the saved vectors in .data/left_or_right (made by experiments/left_or_right.py) and the saved result
notes/results/07-left-or-right.json. Every answer per card is worked out here with jepa_play/measure.py, and the build stops
if the totals differ from the saved result. Sentences quoted from the result note must still stand in that note.
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jepa_play import measure  # noqa: E402
from jepa_play.cards.shapes import draw_object  # noqa: E402
from jepa_play.cards.sides import make_cards  # noqa: E402

OUT = Path(__file__).with_name("03-ask-the-teacher.html")
VECTORS = ROOT / ".data" / "left_or_right"
RESULT = ROOT / "notes" / "results" / "07-left-or-right.json"
NOTE = RESULT.with_suffix(".md")
SHOWN_SIZE = 256  # the teacher got the same scenes drawn at 768
COSINE_STEPS = 1_000_000  # cosines are stored as whole millionths
OPPOSITES = [(0, 1), (2, 3)]
PAIRS = {"left vs right": "0 vs 1", "top vs bottom": "2 vs 3"}

# Word for word from the result note, so the page cannot claim more than the note does.
QUOTES = {
    "main": "the side is in the teacher's picture vector, but plain comparison with captions misses it, so the student "
    "needs a small trained head.",
    "passed": "Kill rule: passed, the teacher may be used for pictures.",
    "usable": '"Usable" here means "a trained probe finds the side well above chance", no more. It is right 80.4 % of the '
    "time on left vs right, where raw pixels are right 100 %.",
    "bias": 'Choosing between the "left" and "right" caption fails, and not like a coin flip: the answer is mostly, for two '
    'wordings nearly always, "right".',
    "not_shared": "We found no left/right that words and pictures clearly share.",
    "lean": "Full sentences lean the right way in the follow-up, but unrelated text directions often do as well, so the lean "
    "is not evidence. It is not proof that nothing is shared either.",
    "shared": 'They do share "top" and "bottom". For two pictures of one object, the text direction puts the top one further '
    "along in 90.9 % of pairs, and this holds against unrelated directions.",
    "tiny": "The side is a tiny part of the picture vector. Left and right of one object have cosine 0.993, two pictures of "
    "the same card 0.995.",
    "status": "text matches published vectors, picture path partly verified",
    "limit": "White shapes on black, one object per picture, 20 objects in all. Nothing here says how the teacher does on "
    "photographs.",
    "seeds": "The 20 objects are the same in every seed, so five seeds are not five independent tests.",
}


def plain(text):
    return " ".join(text.replace("**", "").split())


def picture_url(picture):
    file = io.BytesIO()
    Image.fromarray(picture).save(file, "WEBP", lossless=True, quality=100, method=6)
    return "data:image/webp;base64," + base64.b64encode(file.getvalue()).decode()


def percent(share):
    """The number for the bar and the text to print, rounded as in the note."""
    return {"value": float(share), "text": f"{100 * share:.1f} %"}


def must_match(what, found, saved):
    if not np.allclose(found, saved, rtol=0, atol=1e-12):
        raise ValueError(f"{what}: {found} here, but {saved} in {RESULT.name}. Run `combine` again?")


def ask_captions(images, objects, sides, captions, saved, seed):
    """Closeness of each picture to its four captions, and the closest one of four and of the two opposites."""
    pictures = measure._unit(measure._as_vectors(images))  # 64-bit, as in measure.retrieve
    cosines = np.einsum("nd,nsd->ns", pictures, measure._unit(measure._as_vectors(captions)).reshape(20, 4, -1)[objects])
    four = cosines.argmax(axis=1)
    pair = np.where(sides < 2, cosines[:, :2].argmax(axis=1), 2 + cosines[:, 2:].argmax(axis=1))
    must_match("four captions", (four == sides).mean(), saved["four sides"]["score"][seed])
    for name, (a, b) in zip(PAIRS, OPPOSITES):
        rows = np.isin(sides, [a, b])
        must_match(name, (pair == sides)[rows].mean(), saved[name]["score"][seed])
    return cosines, four, pair


def ask_reader(images, objects, sides, saved, seed):
    """What the trained reader (measure 4) said about each picture, always as part of the unseen objects.

    `linear_probe` only returns totals, so this repeats its three runs with the same random numbers in the same order.
    """
    vectors, rng = measure._fewer_dimensions(measure._as_vectors(images)), np.random.default_rng(seed)
    correct, _, _ = measure._held_out_probe(vectors, objects, sides, 5, rng)
    must_match("reader, four sides", correct.mean(), saved["four sides"]["score"][seed])
    said = np.zeros(len(sides), dtype=int)
    for name, (a, b) in zip(PAIRS, OPPOSITES):
        rows = np.flatnonzero(np.isin(sides, [a, b]))
        correct, _, _ = measure._held_out_probe(vectors[rows], objects[rows], (sides[rows] == b).astype(int), 5, rng)
        must_match(f"reader, {name}", correct.mean(), saved[name]["score"][seed])
        said[rows] = np.where(correct, sides[rows], a + b - sides[rows])
    return said


def score(saved, choices):
    """One saved score over all seeds, with its chance level and its shuffled twins."""
    return {
        "mean": percent(np.mean(saved["score"])),
        "chance": percent(1 / choices),
        "seeds": [percent(one) for one in saved["score"]],
        "highest": [percent(one) for one in saved["shuffled_max"]],
        "above": sum(real > high for real, high in zip(saved["score"], saved["shuffled_max"])),
    }


def scores(saved):
    return {name: score(saved[name], 4 if name == "four sides" else 2) for name in ("four sides", *PAIRS)}


def counts(sides, picked):
    """[shown side][picked side] -> number of pictures."""
    table = np.zeros((4, 4), dtype=int)
    np.add.at(table, (sides, picked), 1)
    return table.tolist()


def digits(ids):
    return "".join(map(str, ids))


def follow_up_rows(result, words):
    rows = []
    planned = result["follow_up"]["gemma_768"]["planned_wordings"]
    for pair in PAIRS:
        for wording, caption in zip(result["config"]["wordings"], words):
            one = planned[wording][pair]
            rows.append({
                "captions": caption,
                "pair": pair,
                "second": percent(np.mean(one["answers_second_side"])),
                "choice": percent(np.mean(one["caption_choice"])),
                "centred": percent(np.mean(one["choice_object_average_removed"])),
                "direction": percent(np.mean(one["direction_same_object"])),
                "unrelated": percent(one["unrelated_as_high"]),
            })
    return rows


def build_data():
    result = json.loads(RESULT.read_text())
    saved = result["pictures"]["gemma_768"]
    wordings, seeds = result["config"]["wordings"], result["config"]["seeds"]
    with np.load(VECTORS / "text.npz") as words:
        texts = [words["gemma"][words["wording_ids"] == w] for w in range(len(wordings))]
        order = [4 * words["object_ids"][words["wording_ids"] == w] + words["side_ids"][words["wording_ids"] == w] for w in range(len(wordings))]
        spoken = words["captions"].reshape(80, len(wordings)).tolist()
    if any(not np.array_equal(ids, np.arange(80)) for ids in order):
        raise ValueError("the captions are not in recipe order")

    sets, all_sides, all_four, all_said = [], [], [[] for _ in wordings], []
    for seed in seeds:
        cards = make_cards(seed, sizes=(SHOWN_SIZE,), jitter=result["config"]["pictures_per_recipe"])
        with np.load(VECTORS / f"pictures_seed{seed}.npz") as file:
            images, objects, sides = file["gemma_768"], file["object_ids"], file["side_ids"]
        if not (np.array_equal(objects, cards["picture_object"]) and np.array_equal(sides, cards["picture_side"])):
            raise ValueError("the saved vectors do not belong to these cards")
        if cards["captions"] != spoken:
            raise ValueError("the saved captions are not the captions of these cards")
        said = ask_reader(images, objects, sides, saved["probe"], seed)
        one = {
            "seed": seed,
            "pictures": [picture_url(p) for p in cards["pictures"][SHOWN_SIZE]],
            "reader": digits(said),
            "cosines": [], "four": [], "pair": [],
        }
        for w, wording in enumerate(wordings):
            cosines, four, pair = ask_captions(images, objects, sides, texts[w], saved["retrieval"][wording], seed)
            one["cosines"].append(np.rint(cosines * COSINE_STEPS).astype(int).ravel().tolist())
            one["four"].append(digits(four))
            one["pair"].append(digits(pair))
            all_four[w].append(four)
        sets.append(one)
        all_sides.append(sides)
        all_said.append(said)
        print(f"seed {seed}: totals agree with {RESULT.name}", flush=True)

    all_sides, all_said = np.concatenate(all_sides), np.concatenate(all_said)
    objects = np.tile(cards["picture_object"], len(seeds))
    gaps = [np.ptp(np.array(c).reshape(-1, 4), axis=1).max() for one in sets for c in one["cosines"]]
    teacher = result["teachers"]["pictures"][0]["gemma"]
    if result["kill_rule"]["verdict"] != "teacher_usable_for_pictures" or teacher["verified"]:
        raise ValueError("the result changed, so the words on this page need another look")
    return {
        "objects": cards["objects"],
        "sides": cards["sides"],
        "captions": cards["captions"],  # picture id = 4 * recipe id + version, recipe id = 4 * object + side
        "versions": result["config"]["pictures_per_recipe"],
        "thumbs": [picture_url(draw_object(name, 64)) for name in cards["objects"]],
        "sets": sets,
        "steps": COSINE_STEPS,
        "largest_gap": int(max(gaps)),
        "teacher": {key: teacher[key] for key in ("model", "revision", "port", "port_version")},
        "shuffles": result["config"]["shuffled_runs"],
        "match": [
            {
                "counts": counts(all_sides, np.concatenate(all_four[w])),
                "scores": scores(saved["retrieval"][wording]),
            }
            for w, wording in enumerate(wordings)
        ],
        "reader": {
            "scores": scores(saved["probe"]),
            "pixels": scores(result["pictures"]["pixels_256"]["probe"]),
            "objects": {  # hits per object over all sets
                name: [int((all_said == all_sides)[(objects == o) & np.isin(all_sides, pair)].sum()) for o in range(20)]
                for name, pair in zip(PAIRS, OPPOSITES)
            },
        },
        "follow_up": follow_up_rows(result, cards["captions"][0]),
    }


def main():
    note = plain(NOTE.read_text())
    page = PAGE
    for name, quote in QUOTES.items():
        if quote not in note:
            raise ValueError(f"the result note no longer says: {quote}")
        quote = quote[0].upper() + quote[1:] if name == "main" else quote
        page = page.replace(f"__{name.upper()}__", quote)
    data = build_data()
    text = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    OUT.write_text(page.replace("__DATA__", text), encoding="utf-8")
    print(OUT.name, OUT.stat().st_size, "bytes")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Ask the teacher</title>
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
a { color: var(--accent); }
.soft { color: var(--soft); }
.small { font-size: .875rem; }
button { font: inherit; color: var(--ink); background: var(--panel); border: 1px solid var(--edge);
  border-radius: 6px; padding: 8px 12px; min-height: 44px; cursor: pointer; }
button:hover { border-color: var(--accent); }
button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
[tabindex="-1"]:focus { outline: none; }
.row { display: flex; flex-wrap: wrap; gap: 8px; }
.two { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 32px; margin-top: 20px; }
.gap { margin-top: 20px; }

/* one card */
#card { display: block; width: 100%; max-width: 300px; aspect-ratio: 1; border: 1px solid var(--edge); }
.flip { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; margin: 12px 0 20px; }
#objects { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-bottom: 20px; }
#objects button { padding: 4px 0; font-size: .78rem; min-width: 0; line-height: 1.3; }
#objects img { display: block; width: 36px; height: 36px; margin: 2px auto 3px; }
#guesses { display: grid; gap: 8px; }
#guesses button { text-align: left; }
.caption { padding: 8px 10px; border: 1px solid var(--line); border-radius: 6px; }
.caption.pick { background: var(--tint); border: 2px solid var(--accent); }
.top { display: flex; justify-content: space-between; gap: 12px; align-items: baseline; }
.value { font-weight: 650; font-variant-numeric: tabular-nums; white-space: nowrap; }
.tag { font-size: .8rem; font-weight: 650; }
.track { position: relative; height: 12px; background: var(--track); margin: 6px 0 8px; border-radius: 0 4px 4px 0; }
.fill { height: 100%; background: var(--accent); border-radius: 0 4px 4px 0; }
.behind { height: 6px; margin: 4px 0; }
.behind .fill { background: var(--soft); }
.chance { position: absolute; top: -4px; bottom: -4px; width: 2px; background: var(--ink); box-shadow: 0 0 0 1px var(--panel); }
.score { padding: 8px 0 10px; }

/* all cards of the trained reader */
.reader { display: grid; grid-template-columns: minmax(0, 480px) minmax(0, 1fr); gap: 32px; margin-top: 20px; align-items: start; }
#detail { grid-column: 2; grid-row: 1; position: sticky; top: 16px; display: grid; grid-template-columns: 120px 1fr; gap: 14px;
  background: var(--panel); border: 1px solid var(--edge); border-radius: 6px; padding: 12px; }
#detail img { width: 100%; display: block; }
#detail p { margin: 0 0 6px; }
#wall { grid-column: 1; grid-row: 1; }
.line { display: grid; grid-template-columns: 82px repeat(4, minmax(0, 1fr)) 4px repeat(4, minmax(0, 1fr)) 48px; gap: 4px; align-items: center; margin-bottom: 4px;
  font-size: .82rem; }
.line .count { text-align: right; font-variant-numeric: tabular-nums; }
.line .span { grid-column: span 4; }
.tile { position: relative; padding: 0; min-height: 0; aspect-ratio: 1; border: 1px solid var(--edge); border-radius: 0; overflow: hidden; }
.tile img { display: block; width: 100%; height: 100%; }
.tile.miss { border: 3px solid var(--miss); }
.tile.miss::after { content: "\00d7"; position: absolute; right: 0; top: 0; width: 10px; height: 10px; font: 700 11px/9px system-ui, sans-serif;
  background: var(--miss); color: var(--on-miss); }
.tile[aria-pressed="true"] { outline: 3px solid var(--ink); outline-offset: 0; z-index: 1; background: none; }
.tile:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; z-index: 2; }
.wrong { color: var(--miss); font-weight: 650; }

.scroll { overflow-x: auto; margin: 16px 0; }
table { border-collapse: collapse; font-size: .875rem; width: 100%; }
caption { text-align: left; font-weight: 650; padding-bottom: 6px; }
th, td { padding: 7px 8px; border-bottom: 1px solid var(--line); text-align: right; vertical-align: bottom; font-variant-numeric: tabular-nums; }
th:first-child { text-align: left; }
tbody th { font-weight: 400; }
td.hit { background: var(--tint); font-weight: 650; }
#seeds { max-width: 620px; }
#follow { min-width: 800px; }
#follow th:first-child { position: sticky; left: 0; background: var(--page); min-width: 130px; }
#follow td:nth-child(2) { white-space: nowrap; }
blockquote { margin: 0 0 12px; padding: 2px 0 2px 14px; border-left: 3px solid var(--accent); max-width: 68ch; }
li { max-width: 66ch; margin-bottom: 6px; }
ul { padding-left: 22px; margin: 0 0 12px; }
@media (min-width: 850px) { .narrow { display: none; } }
@media (max-width: 760px) {
  .two { grid-template-columns: minmax(0, 1fr); gap: 24px; }
  h2 { margin-top: 44px; }
  #card { max-width: 220px; }
  #objects { gap: 4px; }
  #objects button { font-size: .7rem; }
  .reader { grid-template-columns: minmax(0, 1fr); gap: 16px; }
  #detail { grid-column: 1; grid-row: 1; top: 0; z-index: 3; grid-template-columns: 72px 1fr; padding: 8px; font-size: .875rem; }
  #wall { grid-row: 2; }
  .line { grid-template-columns: 62px repeat(4, minmax(0, 1fr)) 1px repeat(4, minmax(0, 1fr)) 34px; gap: 3px; font-size: .72rem; }
  .tile.miss { border-width: 2px; }
  th, td { padding: 7px 5px; }
}
</style>
</head>
<body>
<main>
<h1>Ask the teacher</h1>
<p>Pick a card, then guess which of its four captions the teacher puts closest to the picture.</p>

<section class="two" aria-label="Ask about one card">
  <div>
    <img id="card" alt="">
    <div class="flip">
      <button id="back" aria-label="Previous version">Back</button>
      <span id="version" aria-live="polite"></span>
      <button id="next" aria-label="Next version">Next</button>
      <button id="random">Random card</button>
    </div>
    <h3 id="question">Which caption will it put closest?</h3>
    <div id="guesses" role="group" aria-labelledby="question"></div>
    <div id="answer" tabindex="-1" class="gap"></div>
  </div>
  <div>
    <h3>Object</h3>
    <div id="objects" role="group" aria-label="Object"></div>
    <h3>Side</h3>
    <div id="sides" class="row" role="group" aria-label="Side"></div>
    <h3 class="gap">Wording of the captions</h3>
    <div class="row wordings" role="group" aria-label="Wording of the captions"></div>
    <h3 class="gap">Card set</h3>
    <div class="row sets" role="group" aria-label="Card set"></div>
    <p class="small soft gap">Each set has the same 20 objects at slightly different places and sizes, four versions per side.
      All 1600 cards of the experiment are here, none left out.</p>
  </div>
</section>
<p class="gap">The teacher is <strong>EmbeddingGemma 2</strong>, a finished model that turns a picture or a caption into a list of 768
  numbers. "Closest" means the two lists point in the most similar direction (their cosine is highest). These are its real, saved answers.
  The way it gets its pictures here is only <a href="#trust">partly verified</a>.</p>

<h2>Not only your card: all of them</h2>
<p>How often is the closest caption the right one? Change the wording and see what the teacher picks.</p>
<div class="row wordings" role="group" aria-label="Wording of the captions"></div>
<div class="two">
  <div>
    <table id="confusion"></table>
    <p class="small soft">Number of cards, all five sets together. Shaded cells are hits, all others are misses.</p>
  </div>
  <div id="match"></div>
</div>

<h2>What a trained reader finds in the same numbers</h2>
<p>Now the captions are out. A small reader learns the side from the teacher's picture numbers of 16 objects and is then asked about
  4 objects it never saw. This is repeated until every object has been one of the unseen ones. Pick a card to see what the reader said.</p>
<div class="row" id="pairs" role="group" aria-label="Which two sides"></div>
<div class="row sets gap" role="group" aria-label="Card set"></div>
<div id="reader-score" class="gap"></div>
<div class="reader">
  <div id="detail" aria-live="polite"></div>
  <div id="wall" role="group" aria-label="All cards of this set. Arrow keys move between cards."></div>
</div>
<p id="weakest" class="gap"></p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of the reader's scores in all five sets"><table id="seeds"></table></div>
<p class="small soft" id="seeds-note"></p>

<h2>What the result note concludes</h2>
<p>These sentences are quoted from <code>notes/results/07-left-or-right.md</code>. A "probe" is the trained reader above, the "kill rule" is
  the rule under its table. A "head" is a small trained layer that does the same job for a student model.</p>
<blockquote><strong>__MAIN__</strong></blockquote>
<blockquote>__PASSED__ [...] __USABLE__</blockquote>
<blockquote>__BIAS__</blockquote>
<blockquote>__NOT_SHARED__ [...] __LEAN__</blockquote>
<blockquote>__SHARED__</blockquote>
<blockquote>__TINY__</blockquote>

<h2 id="trust">How far to trust this</h2>
<p id="model"></p>
<p>Status in the note: "__STATUS__". In detail:</p>
<ul>
  <li><strong>Checked:</strong> caption vectors with the search and document prefixes, and one picture together with a caption, match vectors
    published by the authors of the port. They made those with the official model. Nobody independent has checked it.</li>
  <li><strong>Not checked:</strong> a picture without a caption, which is what this page uses, and the picture budget used here (280
    tokens) against the official model.</li>
  <li><strong>Not checked:</strong> the preparation of pictures against the official code. In the one picture that was compared, the
    port itself had cut the picture into pieces. The way around the resizing step: the teacher got every card drawn at 768 × 768 pixels, a size that needs
    no resizing. The page shows the same scenes drawn at 256.</li>
  <li><strong>Not checked:</strong> the "sentence similarity" prefix put before every caption here, against the official model.</li>
</ul>
<p>__LIMIT__ __SEEDS__</p>

<h2>Do words and pictures share the side?</h2>
<p>This table was added after the results were known, so it decides nothing. All rows: the pictures drawn at 768 × 768, all five sets
  together, 800 cards for each pair of sides.</p>
<p class="small soft narrow">Swipe the table sideways to see all columns.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of the follow-up"><table id="follow"></table></div>
<ul class="small soft">
  <li><strong>Average removed:</strong> each object's own mean lead of one caption over the other is taken away. This needs pictures of both
    sides, so it explains a failure but is not a way to use the teacher.</li>
  <li><strong>Text direction:</strong> of two pictures of one object, is the left (or top) one further along the direction that the captions
    of the other objects give?</li>
  <li><strong>Unrelated as high:</strong> the share of 380 text directions from one object name to another, so not about the side, that sort the pictures at least as
    well. A high number means the score next to it is not evidence.</li>
</ul>
<p class="small soft">Built by <code>demos/build_03_ask_the_teacher.py</code> from the saved teacher vectors,
  <code>jepa_play/measure.py</code> and <code>notes/results/07-left-or-right.json</code>. The build stops if the answers shown per card
  do not add up to the saved scores.</p>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const SIDES = data.sides.length;
const pairNames = ["left vs right", "top vs bottom"];

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const card = { object: 0, side: 0, version: 0, set: 0, wording: 0 };
const asked = new Map(); // card and wording -> the visitor's guess
const pictureId = () => (card.object * SIDES + card.side) * data.versions + card.version;
const captionOf = side => data.captions[card.object * SIDES + side][card.wording];

/* ---------- buttons ---------- */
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
    button.onclick = () => { card[key] = i; show(key); };
    box.append(button);
  });
}

function press(box, chosen) {
  [...box.children].forEach((button, i) => button.setAttribute("aria-pressed", i === chosen));
}

/* ---------- one card ---------- */
function captionRow(side, guess) {
  const start = pictureId() * SIDES;
  const near = data.sets[card.set].cosines[card.wording].slice(start, start + SIDES);
  const pick = Number(data.sets[card.set].four[card.wording][pictureId()]);
  const behind = near[pick] - near[side];
  const row = make("div", undefined, "caption" + (side === pick ? " pick" : ""));
  const tags = [side === pick && "closest: the teacher's pick", side === card.side && "what the picture shows", side === guess && "your guess"];
  const top = make("div", undefined, "top");
  top.append(make("span", captionOf(side)), make("span", (near[side] / data.steps).toFixed(4), "value"));
  const track = make("div", undefined, "track behind"), fill = make("div", undefined, "fill");
  fill.style.width = 100 * behind / data.largest_gap + "%";
  track.append(fill);
  const gap = behind / data.steps;
  const words = side === pick ? "" : gap < 0.00005 ? "less than 0.0001 behind" : gap.toFixed(4) + " behind";
  row.append(top);
  if (side !== pick) row.append(track, make("div", words, "small soft"));
  if (tags.some(Boolean)) {
    const text = tags.filter(Boolean).join(", ");
    row.append(make("div", text[0].toUpperCase() + text.slice(1), "tag"));
  }
  return row;
}

function tally() {
  let hits = 0, guessed = 0;
  for (const [key, guess] of asked) {
    const [set, wording, picture] = key.split(" ").map(Number);
    const pick = Number(data.sets[set].four[wording][picture]);
    hits += pick === Math.floor(picture / data.versions) % SIDES;
    guessed += pick === guess;
  }
  return `So far, over ${asked.size} question${asked.size > 1 ? "s" : ""}: the teacher's pick was right ${hits} time${hits === 1 ? "" : "s"}
    and you foresaw its pick ${guessed} time${guessed === 1 ? "" : "s"}. Blind guessing gets 1 in 4, for the teacher and for you.`;
}

function showAnswer() {
  const key = [card.set, card.wording, pictureId()].join(" ");
  const guess = asked.get(key);
  $("answer").replaceChildren();
  $("question").textContent = guess === undefined ? "Which caption will it put closest?" : "How close each caption is";
  if (guess === undefined) {
    $("guesses").replaceChildren(...data.sides.map((_, side) => {
      const button = make("button", captionOf(side));
      button.onclick = () => { asked.set(key, side); showAnswer(); $("answer").focus({ preventScroll: true }); };
      return button;
    }));
    return;
  }
  $("guesses").replaceChildren(...data.sides.map((_, side) => captionRow(side, guess)));
  const set = data.sets[card.set];
  const pick = Number(set.four[card.wording][pictureId()]), pair = Number(set.pair[card.wording][pictureId()]);
  const two = card.side < 2 ? "left or right" : "top or bottom";
  $("answer").append(
    make("h3", (pick === card.side ? "The teacher is right. " : "The teacher is wrong. ") + (pick === guess ? "You foresaw its pick." : "You expected another pick.")),
    make("p", `The picture shows ${data.sides[card.side]}, its closest caption says ${data.sides[pick]}. With only "${two}" to choose from
      it says ${data.sides[pair]}, which is ${pair === card.side ? "right" : "wrong"} (chance there: 1 in 2).`),
    make("p", tally()),
    make("p", `1 would be the same direction. The grey bars show how far a caption is behind the closest one; a full bar is
      ${(data.largest_gap / data.steps).toFixed(4)}, the largest gap on any card. All numbers are rounded.`, "small soft"));
}

function showCard() {
  const words = data.objects[card.object] + ", " + data.sides[card.side];
  $("card").src = data.sets[card.set].pictures[pictureId()];
  $("card").alt = `${words}, version ${card.version + 1}`;
  $("version").textContent = `Version ${card.version + 1} of ${data.versions}`;
  press($("objects"), card.object);
  press($("sides"), card.side);
  showAnswer();
}

/* ---------- scores ---------- */
function scoreRow(title, value, chance, notes) {
  const row = make("div", undefined, "score"), top = make("div", undefined, "top");
  top.append(make("span", title), make("span", value.text, "value"));
  const track = make("div", undefined, "track"), fill = make("div", undefined, "fill"), line = make("div", undefined, "chance");
  fill.style.width = 100 * value.value + "%";
  line.style.left = `calc(${100 * chance.value}% - 1px)`;
  track.append(fill, line);
  row.append(top, track, ...notes.map((note, i) => make("div", note, i ? "small soft" : "small")));
  return row;
}

function table(box, title, head, rows) {
  const line = make("tr"), thead = make("thead"), tbody = make("tbody");
  line.append(...head.map(text => { const cell = make("th", text); cell.scope = "col"; return cell; }));
  thead.append(line);
  for (const [first, ...cells] of rows) {
    const row = make("tr"), name = make("th", first);
    name.scope = "row";
    row.append(name, ...cells.map(cell => cell instanceof Node ? cell : make("td", cell)));
    tbody.append(row);
  }
  box.replaceChildren(make("caption", title), thead, tbody);
}

function showMatch() {
  const { counts, scores } = data.match[card.wording];
  const example = data.captions[0][card.wording];
  table($("confusion"), `What it picks, captions like "${example}"`, ["Shown", ...data.sides.map(side => '"' + side + '"')],
    counts.map((row, shown) => [data.sides[shown], ...row.map((n, picked) => make("td", n, shown === picked ? "hit" : ""))]));
  const line = (name, title, extra) => scoreRow(title, scores[name].mean, scores[name].chance,
    [`Chance ${scores[name].chance.text}. Above all ${data.shuffles} shuffled runs in ${scores[name].above} of ${data.sets.length} sets.`, extra]);
  const second = pair => data.follow_up.find(one => one.captions === example && one.pair === pair).second.text;
  $("match").replaceChildren(
    line("left vs right", 'Only "left" or "right" to choose from', `It answers "right" for ${second("left vs right")} of these cards. Half of them are on the right.`),
    line("top vs bottom", 'Only "top" or "bottom" to choose from', `It answers "bottom" for ${second("top vs bottom")} of these cards. Half of them are at the bottom.`),
    line("four sides", "All four captions", "Do not read this score alone: it can be above chance while left and right are not told apart."),
    make("p", "The upright line on each bar marks chance. A shuffled run is the same test with the side names mixed up per object.", "small soft"));
}

/* ---------- the trained reader ---------- */
let pair = 0, chosen = 0; // chosen: position in the wall
const across = 2 * data.versions;

function wallPicture(position) {
  const object = Math.floor(position / across), rest = position % across;
  const side = 2 * pair + Math.floor(rest / data.versions);
  return { object, side, version: rest % data.versions, id: (object * SIDES + side) * data.versions + rest % data.versions };
}

function showDetail() {
  const { object, side, version, id } = wallPicture(chosen);
  const set = data.sets[card.set], said = Number(set.reader[id]), caption = Number(set.pair[card.wording][id]);
  const image = make("img");
  image.src = set.pictures[id];
  image.alt = "";
  const text = make("div"), verdict = make("p", `The reader says "${data.sides[said]}". `);
  verdict.append(make("span", said === side ? "Hit." : "Miss.", said === side ? "" : "wrong"));
  text.append(make("p", `${data.objects[object]}, ${data.sides[side]}, version ${version + 1}`), verdict,
    make("p", `Closest caption of the two: "${data.captions[object * SIDES + caption][card.wording]}". ${caption === side ? "Hit." : "Miss."}`, "small soft"));
  $("detail").replaceChildren(image, text);
}

function choose(position, focus) {
  const tiles = $("wall").querySelectorAll(".tile");
  tiles[chosen].tabIndex = -1;
  tiles[chosen].setAttribute("aria-pressed", false);
  chosen = position;
  tiles[chosen].tabIndex = 0;
  tiles[chosen].setAttribute("aria-pressed", true);
  if (focus) tiles[chosen].focus();
  showDetail();
}

function showReader() {
  const name = pairNames[pair], set = data.sets[card.set], score = data.reader.scores[name];
  press($("pairs"), pair);
  const head = make("div", undefined, "line soft");
  head.append(make("span"), make("span", data.sides[2 * pair], "span"), make("span"), make("span", data.sides[2 * pair + 1], "span"), make("span", "hits", "count"));
  const lines = [head];
  let total = 0;
  data.objects.forEach((object, o) => {
    const line = make("div", undefined, "line");
    line.append(make("span", object));
    let hits = 0;
    for (let i = 0; i < across; i++) {
      const position = o * across + i, one = wallPicture(position), said = Number(set.reader[one.id]);
      const right = said === one.side;
      hits += right;
      const tile = make("button", undefined, "tile" + (right ? "" : " miss")), image = make("img");
      image.src = set.pictures[one.id];
      image.alt = "";
      tile.append(image);
      tile.setAttribute("aria-label", `${object}, ${data.sides[one.side]}, version ${one.version + 1}: ${right ? "hit" : "miss"}, the reader says "${data.sides[said]}"`);
      tile.setAttribute("aria-pressed", position === chosen);
      tile.tabIndex = position === chosen ? 0 : -1;
      tile.onclick = () => choose(position);
      if (i === data.versions) line.append(make("span")); // the gap between the two sides
      line.append(tile);
    }
    total += hits;
    line.append(make("span", `${hits} of ${across}`, "count"));
    lines.push(line);
  });
  $("wall").replaceChildren(...lines);
  const cards = data.objects.length * across;
  $("reader-score").replaceChildren(scoreRow(`Trained reader, ${name}, set ${card.set + 1}`, score.seeds[card.set], score.chance, [
    `Right on ${total} of ${cards} cards, wrong on ${cards - total}. Chance ${score.chance.text}. Highest of ${data.shuffles} runs with shuffled side names: ${score.highest[card.set].text}.`,
    `Misses have a thick border and a cross. The same reader on plain pixels instead of the teacher's numbers: ${data.reader.pixels[name].seeds[card.set].text}.`]));
  const perObject = data.reader.objects[name], of = across * data.sets.length;
  const order = perObject.map((_, o) => o).sort((a, b) => perObject[a] - perObject[b]);
  const say = o => `${data.objects[o]} ${perObject[o]}`;
  $("weakest").textContent = `Over all five sets, ${name}, right answers out of ${of} per object (chance ${of / 2}). Weakest: ${order.slice(0, 3).map(say).join(", ")}.
    Strongest: ${order.slice(-3).reverse().map(say).join(", ")}.`;
  showDetail();
}

$("wall").onkeydown = event => {
  const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -across, ArrowDown: across }[event.key];
  if (!step) return;
  event.preventDefault();
  const next = chosen + step;
  if (next >= 0 && next < data.objects.length * across) choose(next, true);
};

/* ---------- start ---------- */
function show(changed) {
  showCard();
  document.querySelectorAll(".wordings").forEach(box => press(box, card.wording));
  document.querySelectorAll(".sets").forEach(box => press(box, card.set));
  if (!changed || changed === "wording") { showMatch(); showDetail(); }
  if (!changed || changed === "set") showReader();
}

function flip(step) {
  card.version = (card.version + step + data.versions) % data.versions;
  showCard();
}

choices($("objects"), data.objects, "object", data.thumbs);
choices($("sides"), data.sides, "side");
document.querySelectorAll(".wordings").forEach(box => choices(box, data.captions[0], "wording"));
document.querySelectorAll(".sets").forEach(box => choices(box, data.sets.map((_, i) => "Set " + (i + 1)), "set"));
pairNames.forEach((name, i) => {
  const button = make("button", name);
  button.onclick = () => { pair = i; showReader(); };
  $("pairs").append(button);
});
$("back").onclick = () => flip(-1);
$("next").onclick = () => flip(1);
$("random").onclick = () => {
  const any = n => Math.floor(Math.random() * n);
  Object.assign(card, { object: any(data.objects.length), side: any(SIDES), version: any(data.versions), set: any(data.sets.length) });
  show("set");
};
show();

/* ---------- tables and the model ---------- */
const [sideways, upright] = pairNames.map(name => data.reader.scores[name]);
table($("seeds"), "The reader in all five sets (chance 50.0 % everywhere)", ["Set", "left vs right", "highest shuffle", "top vs bottom", "highest shuffle"], [
  ...data.sets.map((_, i) => [String(i + 1), sideways.seeds[i].text, sideways.highest[i].text, upright.seeds[i].text, upright.highest[i].text]),
  ["Mean", sideways.mean.text, "", upright.mean.text, ""]]);
$("seeds-note").textContent = `The rule fixed before the run: the reader must beat all ${data.shuffles} of its own shuffled runs in at least 4 of 5 sets, for both
  pairs. It did so in ${sideways.above} of ${data.sets.length} for left vs right and in ${upright.above} of ${data.sets.length} for top vs bottom.
  Sets 1 to 5 are the seeds ${data.sets[0].seed} to ${data.sets[data.sets.length - 1].seed} of the note.`;
$("model").textContent = `The model is ${data.teacher.model}, revision ${data.teacher.revision.slice(0, 12)}, run through the port ${data.teacher.port}
  ${data.teacher.port_version}. A port is a rewrite of the official program, so it needs checking.`;
table($("follow"), "Captions compared two at a time", ["Captions", "Sides", 'Answers "right" or "bottom"', "Caption choice (chance 50 %)",
  "Choice, average removed (chance 50 %)", "Text direction (chance 50 %)", "Unrelated as high"],
  data.follow_up.map(one => ['"' + one.captions + '"', one.pair, one.second.text, one.choice.text, one.centred.text, one.direction.text, one.unrelated.text]));
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
