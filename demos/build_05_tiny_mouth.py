"""Build demos/05-tiny-mouth.html: say it and draw it from one vector, with the vector of another card if you like.

    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python demos/build_05_tiny_mouth.py

Needs the saved outputs of the trained mouths in .data/tiny_mouth (made by experiments/tiny_mouth.py), the vectors' card ids in
.data/left_or_right and the saved result notes/results/tiny-mouth.json. Every sentence and drawing is read again here with the
experiment's own readers, and the build stops if the scores differ from the saved result. Sentences quoted from the result note
must still stand in that note.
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

from experiments import tiny_mouth  # noqa: E402
from jepa_play.cards.shapes import draw_object  # noqa: E402
from jepa_play.cards.sides import make_cards  # noqa: E402
from jepa_play.mouth import SIZE, WORDS, PictureChecker, draw_scene, read_words  # noqa: E402

OUT = Path(__file__).with_name("05-tiny-mouth.html")
RESULT = tiny_mouth.RESULT
NOTE = RESULT.with_suffix(".md")
VERSIONS = {"text": 3, "picture": 4}  # wordings or pictures per combination
SHOWN_SIZE = 128  # the teacher got the same scenes drawn at 768
OUTPUTS, PARTS = ("words", "drawing"), ("object", "side", "both")
LAZY = {
    "nearest_vector": "nearest training vector",
    "nearest_centred": "nearest vector, training mean taken off",
    "average_vector": "average vector for every card",
    "zero_vector": "zero vector for every card",
    "shuffled_twin": "twin trained on shuffled cards",
}
FIXED = {"object": 1 / 20, "side": 1 / 4, "both": 1 / 80}  # the best one fixed answer can do over all 80 combinations

# Word for word from the result note, so the page cannot claim more than the note does.
QUOTES = {
    "main_text": "From frozen text vectors, a small mouth names and draws object + side combinations it never saw: words right "
    "99.3 %, drawing right 95.3 %.",
    "main_picture": "From 768 picture vectors the same mouth and training fail: the words get the object (99.8 %) but rarely the "
    "side (19.0 %), and most drawings are unreadable.",
    "main_side": "The side is in those vectors, though: a plain linear reader gets it right in 98.8 % of the same unseen cards.",
    "weak": "The kill rule alone is weak evidence. The vector is the mouth's only input, so \"follows the swapped vector\" is the "
    'same as "reads that card correctly".',
    "text_only": "The good result is about text vectors, where the side word is in the caption.",
    "no_more": "So it shows that object and side add up in these vectors and that the mouth uses it, no more. It says nothing about "
    "what a trained core will put into its vector.",
    "about_mouth": "The picture result is about this mouth and its training, not about the vectors. Its settings were chosen on text "
    "vectors.",
    "opposite": 'From picture vectors the mouth usually says the opposite side. On unseen combinations it says "right" for 73 % of '
    'the left ones and "left" for 71 % of the right ones. So its left/right is below chance, not at chance.',
    "poor": "The picture-vector drawings are poor altogether. Only 48.8 % of the training drawings are right, and unseen drawings "
    "show the right object in 15.8 %. So their 0 % does not measure a loss of the side.",
    "built_in": "Part of the picture skill is built in. The mouth puts one 12 x 12 stamp on a 5 x 5 grid of places. The split into "
    "what and where, the object size and the grid are given; it learns which vector means which stamp and place.",
    "lookup": 'The nearest-vector lookup cannot get "both" right: the right answer is never in its training part. It finds the object '
    "and then a wrong side.",
    "control": "when each object gets its own renaming of the sides, the same reader finds the side in 6.9 % (highest of 100 runs: "
    "18.8 %). So it needs a side direction shared by the objects, and the picture vectors have one.",
    "sizes": "All sizes tried are shown, and none was picked on a separate split, so this names no best mouth. It changes the number "
    "of directions and their scale together, so it does not say which matters.",
    "design": 'The 80 combinations are the same ones, though, so "unseen" means unseen by the trained weights, not by the design.',
    "limit": "20 objects, 4 sides, white on black, one fixed size. Seeds share all of them, so five seeds are not five independent "
    "tests.",
    "target": "Every picture target is the standard drawing, also for the picture vectors, whose cards vary a little in place and size.",
    "three_sides": "Here every object was trained with its three other sides.",
}


def plain(text):
    return " ".join(text.replace("**", "").split())


def picture_url(picture):
    file = io.BytesIO()
    Image.fromarray(picture).save(file, "WEBP", lossless=True, quality=100, method=6)
    return "data:image/webp;base64," + base64.b64encode(file.getvalue()).decode()


def packed(drawings):
    """Black-and-white pictures as one bit per pixel."""
    return base64.b64encode(np.packbits(np.asarray(drawings) > 0.5).tobytes()).decode()


def percent(share):
    return {"value": float(share), "text": f"{100 * share:.1f}\u00a0%"}


def spread(shares):
    """Mean and standard deviation over the five runs, as in the note."""
    return f"{100 * np.mean(shares):.1f} ± {100 * np.std(shares, ddof=1):.1f}"


def reach(shares):
    return f"{100 * np.mean(shares):.1f} ({100 * min(shares):.1f} to {100 * max(shares):.1f})"


def must_match(what, found, saved):
    if json.loads(json.dumps(found, default=float)) != saved:
        raise ValueError(f"{what}: {found} here, but {saved} in {RESULT.name}")


def read_run(kind, seed, saved, checker, sentences):
    """The saved outputs of one trained mouth, read again and compared with the saved scores."""
    with np.load(tiny_mouth.RUNS / f"{kind}_seed{seed}.npz") as file:
        raw = {name: file[name] for name in file.files}
    truth, unseen, drawings = raw["truth"], raw["unseen"], raw["drawings"]
    held = tiny_mouth.held_out_side(seed)
    if not np.array_equal(truth, tiny_mouth.PAIRS.repeat(VERSIONS[kind], 0)):
        raise ValueError("the saved outputs are not in card order")
    if not np.array_equal(unseen, held[truth[:, 0]] == truth[:, 1]):
        raise ValueError("the saved split is not the split of this seed")
    said = np.array([read_words(ids) for ids in raw["word_ids"]])
    drawn = checker(drawings)[0]
    for name, rows in (("train", ~unseen), ("unseen", unseen)):
        found = tiny_mouth.score_mouth(said[rows], drawn[rows], truth[rows], raw["word_ids"][rows], drawings[rows])
        must_match(f"{kind}, seed {seed}, {name}", found, saved[name])
        found = tiny_mouth.swap(said[rows], drawn[rows], truth[rows], np.random.default_rng(seed))
        must_match(f"{kind}, seed {seed}, swap {name}", found, saved[f"swap_{name}"])
    words = [" ".join(WORDS[i] for i in ids) for ids in raw["word_ids"]]
    for sentence in words:
        sentences.setdefault(sentence, len(sentences))
    return {
        "held": held.tolist(),
        "words": [sentences[sentence] for sentence in words],
        "said": said.tolist(),  # [object, side] as read from the words, -1 = nothing readable
        "drawn": drawn.tolist(),  # the same, read from the drawing
        "drawings": packed(drawings),
    }


def cards_the_twin_kept(seed):
    """How many trained combinations got their own card back in the shuffle for the twin. Same shuffle as in tiny_mouth.measure."""
    combinations = np.array([pair for pair in tiny_mouth.PAIRS if tiny_mouth.held_out_side(seed)[pair[0]] != pair[1]])
    other = combinations[np.random.default_rng(1000 + seed).permutation(len(combinations))]
    return int((other == combinations).all(1).sum())


def fixed_row(*parts):
    return ["best fixed answer, all 80 combinations", *(f"{100 * FIXED[part]:g}" for part in parts)]


def bars(runs):
    """Mean score on unseen combinations, with the fixed answer and the best lazy player beside it."""
    result = {}
    for part in PARTS:
        for output in OUTPUTS:
            mean = {name: np.mean([one[name][output][part] for one in runs]) for name in ("unseen", "train", *LAZY)}
            best = max(LAZY, key=mean.get)
            result[f"{output} {part}"] = {
                "score": percent(mean["unseen"]), "train": percent(mean["train"]), "lazy": percent(mean[best]),
                "who": LAZY[best] if mean[best] > 0 else "all of them",
                "fixed": {"value": FIXED[part], "text": f"{100 * FIXED[part]:g}\u00a0%"},
            }
    return result


def score_table(runs):
    names = {"train": "mouth, trained combinations", "unseen": "mouth, unseen combinations", **LAZY}
    return [[title, *(spread([one[name][output][part] for one in runs]) for output in OUTPUTS for part in PARTS)]
            for name, title in names.items()] + [fixed_row(*PARTS, *PARTS)]


def afterwards_tables(result):
    looks, runs = result["looked_at_afterwards"], result["seeds"]
    get = lambda kind, name, part: [one[kind][name][part] for one in looks]
    mouth = lambda kind, part: [one["unseen"]["words"][part] for one in runs[kind]]
    readers = [["the mouth's words", spread(mouth("text", "both")), *(reach(mouth("picture", part)) for part in PARTS)]]
    for name, title in (("ridge", "linear reader (ridge)"), ("object_side_sum", "object part + side part")):
        readers.append([title, spread(get("text", name, "both")), *(reach(get("picture", name, part)) for part in PARTS)])
    cells = [("unseen", "words", "object"), ("unseen", "words", "side"), ("train", "drawing", "both"),
             ("unseen", "drawing", "object"), ("unseen", "drawing", "both")]
    sizes = [["as above, 768 numbers", *(reach([one[a][b][c] for one in runs["picture"]]) for a, b, c in cells)]]
    for count in tiny_mouth.DIRECTIONS:
        ones = [one["picture"][f"mouth_{count}_directions"] for one in looks]
        sizes.append([f"{count} directions", *(reach([one[a][b][c] for one in ones]) for a, b, c in cells)])
    readers.append(fixed_row("both", *PARTS))
    sizes.append(fixed_row(*(part for _, _, part in cells)))
    return {"readers": readers, "sizes": sizes}


def build_data(result):
    if result["code"] != tiny_mouth.code_hashes():
        raise ValueError("the experiment or the mouth changed after the saved result")
    if not result["kill_rule"]["passed"] or result["reads_new_combinations"] != {"text": True, "picture": False}:
        raise ValueError("the result changed, so the words on this page need another look")
    if max(result["kill_rule"]["follow_per_seed"]["picture"]) >= tiny_mouth.FOLLOW:
        raise ValueError("the picture vectors would now pass the rule, so the words on this page need another look")
    checker, sentences, seeds = PictureChecker(), {}, tiny_mouth.SEEDS
    kinds, all_unseen = {}, np.zeros(80, bool)
    for kind, count in VERSIONS.items():
        saved = result["seeds"][kind]
        runs = [read_run(kind, seed, saved[seed], checker, sentences) for seed in seeds]
        kinds[kind] = {
            "versions": count, "runs": runs, "bars": bars(saved), "table": score_table(saved),
            "answers": [np.sum([one["unseen"][o]["sides"] for one in saved], 0).tolist() for o in OUTPUTS],
        }
        print(f"{kind}: all {len(seeds)} runs agree with {RESULT.name}", flush=True)
    for run in kinds["text"]["runs"]:
        all_unseen[4 * np.arange(20) + run["held"]] = True

    cards = [make_cards(seed, sizes=(SHOWN_SIZE,), jitter=VERSIONS["picture"]) for seed in seeds]
    with np.load(tiny_mouth.VECTORS / "text.npz") as text:
        if [one for row in cards[0]["captions"] for one in row] != text["captions"].tolist():
            raise ValueError("the saved captions are not the captions of these cards")
    for seed, one in zip(seeds, cards):
        with np.load(tiny_mouth.VECTORS / f"pictures_seed{seed}.npz") as file:
            if not (np.array_equal(file["object_ids"], one["picture_object"]) and np.array_equal(file["side_ids"], one["picture_side"])):
                raise ValueError("the saved vectors do not belong to these cards")
    follow, twins = result["kill_rule"]["follow_per_seed"], result["seeds"]["text"]
    twin_swaps = [one["shuffled_twin"]["swap_train_on_its_own_cards"] for one in twins]
    share = lambda value: f"{100 * value:.1f} %"
    return {
        "objects": cards[0]["objects"], "sides": cards[0]["sides"], "size": SIZE,
        "captions": cards[0]["captions"],  # vector id = versions * (4 * object + side) + version
        "pictures": [[picture_url(p) for p in one["pictures"][SHOWN_SIZE]] for one in cards],
        "thumbs": [picture_url(draw_object(name, 64)) for name in cards[0]["objects"]],
        "targets": packed([draw_scene(o, s) for o, s in tiny_mouth.PAIRS]),
        "sentences": list(sentences),
        "kinds": [kinds["text"], kinds["picture"]],
        "ever_unseen": int(all_unseen.sum()),
        "parameters": twins[0]["parameters"],
        "needed": share(result["kill_rule"]["needed_in_every_seed"]),
        "follow": [[str(i + 1), share(follow["text"][i]), share(follow["picture"][i]), share(twin_swaps[i]["words"]),
                    share(twin_swaps[i]["both_outputs"])] for i in range(len(seeds))],
        "twin_kept": sum(cards_the_twin_kept(seed) for seed in seeds), "twin_cards": 60 * len(seeds),
        "afterwards": afterwards_tables(result),
    }


def main():
    note = plain(NOTE.read_text())
    page = PAGE.replace('__RESPONSE__', (ROOT / 'demos/response.js').read_text())
    for name, quote in QUOTES.items():
        if quote not in note:
            raise ValueError(f"the result note no longer says: {quote}")
        page = page.replace(f"__{name.upper()}__", quote[0].upper() + quote[1:])
    text = json.dumps(build_data(json.loads(RESULT.read_text())), separators=(",", ":")).replace("</", "<\\/")
    OUT.write_text(page.replace("__DATA__", text), encoding="utf-8")
    print(OUT.name, OUT.stat().st_size, "bytes")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Say it and draw it</title>
<link rel="icon" href="data:,">
<style>
:root {
  --page: #f7f7f4; --panel: #ffffff; --ink: #1d2023; --soft: #565c63; --line: #d5d7d6; --edge: #858b90;
  --track: #e6e8e7; --accent: #17697a; --on-accent: #ffffff; --tint: #e3eff1; --miss: #a8391a;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #15181a; --panel: #1e2224; --ink: #e9e9e5; --soft: #a9b0b5; --line: #353b3f; --edge: #7b848a;
    --track: #32383b; --accent: #6fc0cf; --on-accent: #0e2429; --tint: #20383e; --miss: #f29b7c;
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
button, select { font: inherit; color: var(--ink); background: var(--panel); border: 1px solid var(--edge);
  border-radius: 6px; padding: 8px 12px; min-height: 44px; cursor: pointer; }
button:hover, select:hover { border-color: var(--accent); }
button:disabled { color: var(--soft); border-color: var(--line); cursor: default; }
button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
[tabindex="-1"]:focus { outline: none; }
.row { display: flex; flex-wrap: wrap; gap: 8px; }
.two { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 32px; margin-top: 20px; }
.gap { margin-top: 20px; }
.wrong { color: var(--miss); font-weight: 650; }

/* the card, the vector and the two outputs */
#frames { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
figure { margin: 0; min-width: 0; }
figure > :first-child { font-size: .875rem; font-weight: 650; margin-bottom: 4px; }
.face { display: block; width: 100%; aspect-ratio: 1; border: 1px solid var(--edge); }
canvas { image-rendering: pixelated; }
.face.words { display: flex; align-items: center; justify-content: center; text-align: center; padding: 10px; background: var(--panel);
  font-size: 1.15rem; line-height: 1.3; }
.mark { display: inline-block; font-size: .8rem; line-height: 1.3; margin-top: 6px; padding: 2px 8px; border: 1px solid var(--edge); border-radius: 4px; }
.mark.new { background: var(--accent); border-color: var(--accent); color: var(--on-accent); font-weight: 650; }
#says { font-size: 1.35rem; line-height: 1.3; margin: 18px 0 8px; }
#verdict p { margin-bottom: 4px; }
#objects { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-bottom: 20px; }
#objects button { padding: 4px 0; font-size: .78rem; min-width: 0; line-height: 1.3; }
#objects img { display: block; width: 36px; height: 36px; margin: 2px auto 3px; }
#sides button { line-height: 1.2; }
#sides small { display: block; font-size: .75rem; }
.picker label { font-size: .875rem; }
.picker select { display: block; }

/* all combinations of one run */
#wall { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; margin-top: 16px; }
#wall button { text-align: left; padding: 8px; font-size: .82rem; line-height: 1.3; display: flex; flex-direction: column; overflow-wrap: anywhere; }
#wall canvas { display: block; width: 100%; aspect-ratio: 1; margin-bottom: 6px; }
#wall button.miss { border: 3px solid var(--miss); padding: 6px; }

.top { display: flex; justify-content: space-between; gap: 12px; align-items: baseline; }
.value { font-weight: 650; font-variant-numeric: tabular-nums; white-space: nowrap; }
.track { position: relative; height: 12px; background: var(--track); margin: 6px 0 8px; border-radius: 0 4px 4px 0; }
.fill { height: 100%; background: var(--accent); border-radius: 0 4px 4px 0; }
.chance { position: absolute; top: -4px; bottom: -4px; width: 2px; background: var(--ink); box-shadow: 0 0 0 1px var(--panel); }
.lazy { height: 6px; margin: 4px 0; }
.lazy .fill { background: var(--soft); }
.score { padding: 8px 0 10px; }

.scroll { overflow-x: auto; margin: 16px 0; }
table { border-collapse: collapse; font-size: .875rem; width: 100%; }
caption { text-align: left; font-weight: 650; padding-bottom: 6px; }
caption span { position: sticky; left: 0; display: inline-block; max-width: calc(100vw - 32px); }
.wide td { white-space: nowrap; }
th, td { padding: 7px 8px; border-bottom: 1px solid var(--line); text-align: right; vertical-align: bottom; font-variant-numeric: tabular-nums; }
th:first-child { text-align: left; }
tbody th { font-weight: 400; }
td.hit, tr.main th, tr.main td { background: var(--tint); font-weight: 650; }
.scroll th:first-child { position: sticky; left: 0; background: var(--page); }
.scroll tr.main th:first-child { background: var(--tint); }
.wide { min-width: 720px; }
.wide th:first-child { min-width: 150px; }
#answers { max-width: 620px; }
blockquote { margin: 0 0 12px; padding: 2px 0 2px 14px; border-left: 3px solid var(--accent); max-width: 68ch; }
@media (min-width: 850px) { .narrow { display: none; } }
@media (max-width: 760px) {
  .two { grid-template-columns: minmax(0, 1fr); gap: 24px; }
  h2 { margin-top: 44px; }
  #objects { gap: 4px; }
  #objects button { font-size: .7rem; }
  #wall { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }
  #wall button { font-size: .75rem; padding: 5px; }
  #wall button.miss { padding: 3px; }
  .face.words { font-size: 1rem; }
  th, td { padding: 7px 5px; }
  .wide th:first-child { min-width: 110px; }
}
</style>
</head>
<body>
<main>
<h1>Say it and draw it</h1>
<p>Pick a card and see what a tiny mouth says and draws from that card's vector. Then hand it the vector of another card. Try both kinds:
  on unseen cards it mostly works with text vectors and mostly fails with picture vectors.</p>
<div class="row kinds" role="group" aria-label="What the vectors were made from"></div>

<section class="two" aria-label="Try one card">
  <div>
    <div id="frames" tabindex="-1"></div>
    <p id="says"></p>
    <div id="verdict" aria-live="polite"></div>
    <h3 class="gap">Swap in the vector of another card</h3>
    <div class="row picker">
      <label>Object <select id="from-object"></select></label>
      <label>Side <select id="from-side"></select></label>
    </div>
    <div class="row" style="margin-top:8px">
      <button id="other">Random other card</button>
      <button id="own">Its own vector again</button>
    </div>
  </div>
  <div>
    <h3>Card: object</h3>
    <div id="objects" role="group" aria-label="Object of the card"></div>
    <h3>Card: side</h3>
    <div id="sides" class="row" role="group" aria-label="Side of the card"></div>
    <h3 class="gap" id="version-title"></h3>
    <div class="row versions" role="group" aria-labelledby="version-title"></div>
    <h3 class="gap">Training run</h3>
    <div class="row runs" role="group" aria-label="Training run"></div>
    <p class="small soft gap" id="held"></p>
    <div class="row">
      <button id="unseen">Random unseen card</button>
      <button id="failure">Next failure</button>
    </div>
    <p class="small soft gap" id="failures"></p>
  </div>
</section>
<p class="gap">A <strong>vector</strong> is the list of 768 numbers that a finished model, EmbeddingGemma 2, makes from a caption or from a
  picture. The <strong>mouth</strong> is small (<span id="parameters"></span> trained numbers) and gets nothing but that list. One part of it chooses
  words, another part draws, and neither sees the other. "Unseen" means that this mouth never trained on this object with this side. It did
  train on the object with its three other sides, and on the side with other objects. All outputs here are saved outputs of the real mouths.</p>
<p>What a swap can show is limited: the mouth has no other input, so it gives exactly what the other card gives on its own.</p>

<h2>All combinations of one run</h2>
<p>Look at the unseen ones first: only they show whether object and side can be put together anew. Pick one to open it above.</p>
<div class="row kinds" role="group" aria-label="What the vectors were made from"></div>
<div class="row runs" style="margin-top:8px" role="group" aria-label="Training run"></div>
<div class="row versions" style="margin-top:8px" role="group" aria-label="Wording or picture"></div>
<div class="row" id="parts" style="margin-top:8px" role="group" aria-label="Which combinations"></div>
<p id="wall-score" class="gap"></p>
<div id="wall"></div>

<h2>The scores, with the lazy players beside them</h2>
<p>Unseen combinations only, mean of five runs. Choose what has to be right.</p>
<div class="row" id="asked" role="group" aria-label="What has to be right"></div>
<div class="two" id="bars"></div>
<p class="small soft">Upright line: the best that one fixed answer can do over all 80 combinations. On the 20 unseen ones of a single run,
  a fixed answer that happens to be one of them gets 1 of 20 (5 %) for object and side. Grey bar: the best lazy player.
  Lazy players: give every card the average vector or a zero vector, answer with the card of the most similar training vector (with and without
  the training mean taken off), or be a twin of the mouth that was trained on shuffled cards.</p>
<blockquote>__LOOKUP__</blockquote>
<p class="small soft narrow">Swipe the tables sideways to see all columns.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of scores, text vectors"><table class="wide" id="table-0"></table></div>
<div class="scroll" tabindex="0" role="region" aria-label="Table of scores, picture vectors"><table class="wide" id="table-1"></table></div>
<p class="small soft">Percent, mean ± standard deviation over five runs. All rows except the first and the last are scored on the unseen combinations.</p>

<h2>What it answers when the combination is new</h2>
<p>A score does not say how it fails. This table does, for all five runs together.</p>
<div class="row kinds" role="group" aria-label="What the vectors were made from"></div>
<div class="row" id="outputs" style="margin-top:8px" role="group" aria-label="Words or drawing"></div>
<div class="scroll" tabindex="0" role="region" aria-label="Table of answered sides"><table id="answers"></table></div>
<p class="small soft">Number of vectors. Shaded cells have the right side. "Nothing" means that no single side could be read from the output.</p>

<h2>What the result note concludes</h2>
<p>These sentences are quoted from <code>notes/results/tiny-mouth.md</code>. "768 picture vectors" are vectors of pictures drawn at 768 × 768 pixels.</p>
<blockquote><strong>__MAIN_TEXT__</strong></blockquote>
<blockquote><strong>__MAIN_PICTURE__</strong></blockquote>
<blockquote><strong>__MAIN_SIDE__</strong></blockquote>
<blockquote>__TEXT_ONLY__ [...] __NO_MORE__</blockquote>
<blockquote>__ABOUT_MOUTH__</blockquote>
<blockquote>__OPPOSITE__</blockquote>
<blockquote>__POOR__</blockquote>

<h2>The rule that could have stopped this</h2>
<p id="rule"></p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of the kill rule"><table class="wide" id="follow"></table></div>
<blockquote>__WEAK__</blockquote>
<p class="small soft">The last two columns show why. The twin learned shuffled cards: all but <span id="kept"></span> trained combinations
  (all runs together) got the card of another one. On those shuffled cards it still gets the words right, purely by heart; its drawings are weaker. So a good score on trained combinations says little, and the unseen ones are the real test.</p>

<h2>Is the side in the picture vectors?</h2>
<p><strong>Looked at afterwards.</strong> These two tables were added after a review, when the results were known. They decide nothing.
  Unseen combinations unless a column says otherwise, percent, mean of five runs with the lowest and highest run in brackets
  (± in the text column: standard deviation).</p>
<p class="small soft narrow">Swipe the tables sideways to see all columns.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Table of simple readers"><table class="wide" id="readers"></table></div>
<p>The simple readers only name object and side; they do not draw. On text vectors they do as well as the mouth's words.</p>
<blockquote>Control: __CONTROL__</blockquote>
<div class="scroll" tabindex="0" role="region" aria-label="Table of the mouth with rescaled input"><table class="wide" id="sizes"></table></div>
<p class="small soft">"Directions": the picture vectors are first turned to the main directions of the training vectors, each brought to the same spread.</p>
<blockquote>__SIZES__</blockquote>

<h2>How far to trust this</h2>
<blockquote>__BUILT_IN__</blockquote>
<blockquote>__LIMIT__</blockquote>
<blockquote>__THREE_SIDES__</blockquote>
<blockquote>__DESIGN__</blockquote>
<blockquote>__TARGET__</blockquote>
<p>A drawing counts as right when a checker reads the right object and side from it. The checker compares it with many true drawings and
  never sees the vector or the words. The path from picture to vector is only partly verified; <a href="03-ask-the-teacher.html#trust">demo 03</a>
  lists what was checked.</p>
<p class="small soft">Built by <code>demos/build_05_tiny_mouth.py</code> from the saved outputs of <code>experiments/tiny_mouth.py</code> and
  <code>notes/results/tiny-mouth.json</code>. The build reads every sentence and drawing again and stops if the scores do not equal the saved ones.</p>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
__RESPONSE__
const data = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const SIDES = data.sides.length, PIXELS = data.size * data.size;
const kindNames = ["Text vectors", "Picture vectors"];

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const state = { kind: 0, run: 0, object: 0, side: data.kinds[0].runs[0].held[0], version: 1, from: null, trained: 0, output: 0, asked: "both" };
const kind = () => data.kinds[state.kind];
const run = () => kind().runs[state.run];
const isUnseen = card => run().held[card.object] === card.side;
const vectorId = card => (card.object * SIDES + card.side) * kind().versions + state.version;
const name = card => `${data.objects[card.object]}, ${data.sides[card.side]}`;
const any = n => Math.floor(Math.random() * n);

/* ---------- drawings: one bit per pixel ---------- */
const unpack = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));
const targets = unpack(data.targets);
data.kinds.forEach(one => one.runs.forEach(r => { r.bits = unpack(r.drawings); }));

function drawing(bits, index, label) {
  const canvas = make("canvas");
  canvas.width = canvas.height = data.size;
  const pen = canvas.getContext("2d"), image = pen.createImageData(data.size, data.size);
  for (let i = 0; i < PIXELS; i++) {
    const at = index * PIXELS + i, white = bits[at >> 3] >> (7 - at % 8) & 1;
    image.data.set([255 * white, 255 * white, 255 * white, 255], 4 * i);
  }
  pen.putImageData(image, 0, 0);
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", label);
  return canvas;
}

/* ---------- what an output names; ids were read in Python, -1 is unreadable ---------- */
const same = (ids, card) => ids[0] === card.object && ids[1] === card.side;
function named([object, side]) {
  if (object < 0 && side < 0) return "nothing readable";
  return `${object < 0 ? "no single object" : data.objects[object]}, ${side < 0 ? "no single side" : data.sides[side]}`;
}

const readAs = ids => ids[0] < 0 && ids[1] < 0 ? "nothing can be read from it" : `it reads as ${named(ids)}`;

function verdict(title, ids, card, source) {
  const line = make("p", title + ": ");
  const right = same(ids, source);
  let text = right ? "right." : `wrong, ${readAs(ids)}.`;
  if (state.from) {
    text = right ? "follows the new vector." : same(ids, card) ? `wrong, ${readAs(ids)}. That is the card on the table only by chance: the mouth never gets that card.` : `wrong, ${readAs(ids)}.`;
  }
  line.append(make("span", text, right ? "" : "wrong"));
  return line;
}

/* ---------- one card ---------- */
function mark(card) {
  return make("span", isUnseen(card) ? "Unseen in training" : "Trained", "mark" + (isUnseen(card) ? " new" : ""));
}

function face(card) {
  if (state.kind === 0) return make("div", data.captions[card.object * SIDES + card.side][state.version], "face words");
  const image = make("img", undefined, "face");
  image.src = data.pictures[state.run][vectorId(card)];
  image.alt = `Picture: ${name(card)}`;
  return image;
}

function frame(title, content, tag) {
  const figure = make("figure");
  content.classList.add("face");
  figure.append(make("div", title), content);
  if (tag) figure.append(tag);
  return figure;
}

// Replay only. The visual projection of the original conditioning vector
// retained here is its drawing head, not the teacher vector or a target.
const beginReplay = responseEmitter(function paint() {
  self.onmessage = ({data: {target, z}}) => {
    const ctx = target.getContext('2d'), n = target.width;
    const image = ctx.createImageData(n, n);
    for (let i = 0; i < n * n; i++) {
      const v = 255 * ((z[i >> 3] >> (7 - i % 8)) & 1);
      image.data.set([v, v, v, 255], 4 * i);
    }
    ctx.putImageData(image, 0, 0);
  };
});

function replay(emit, node, id, deliver) {
  const canvas = make('canvas'), row = run(), start = id * PIXELS / 8;
  canvas.width = canvas.height = data.size;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', `Drawing, read as: ${named(row.drawn[id])}`);
  const projection = row.bits.slice(start, start + PIXELS / 8);
  emit(node, canvas, projection, () => deliver(canvas, `"${data.sentences[row.words[id]]}"`));
  return canvas;
}

function showCard() {
  const card = { object: state.object, side: state.side }, source = state.from || card, id = vectorId(source);
  $("frames").replaceChildren(
    frame("Card on the table", face(card), mark(card)),
    frame(state.from ? "Vector comes from" : "Vector: its own", face(source), mark(source)),
    frame("It should draw", drawing(targets, source.object * SIDES + source.side, `Target drawing: ${name(source)}`)),
    frame("It draws", replay(beginReplay(), $("says"), id, (_, text) =>
      $("says").replaceChildren("It says: ", make("strong", text)))));
  $("verdict").replaceChildren(verdict("Words", run().said[id], card, source), verdict("Drawing", run().drawn[id], card, source));
  if (isUnseen(source)) $("verdict").append(make("p", `This mouth never trained on "${name(source)}".`, "small soft"));

  $("from-object").value = source.object;
  [...$("from-side").options].forEach((option, side) => {
    option.textContent = data.sides[side] + (run().held[source.object] === side ? " (unseen)" : "");
  });
  $("from-side").value = source.side;
  $("own").disabled = !state.from;

  press($("objects"), state.object);
  press($("sides"), state.side);
  [...$("sides").children].forEach((button, side) => button.replaceChildren(data.sides[side],
    make("small", isUnseen({ object: state.object, side }) ? "unseen" : "trained")));
  const held = kind().runs.flatMap((one, i) => one.held[state.object] === state.side ? [i + 1] : []);
  $("held").textContent = `Each run trains a new mouth and holds back one side of each object, shuffled anew. "${name(card)}" is unseen in ` +
    (held.length ? `run${held.length > 1 ? "s" : ""} ${held.join(", ")}.` : "none of the five runs.") + ` ${data.ever_unseen} of the 80 combinations are unseen in at least one run.`;
}

/* ---------- failures on unseen cards, all runs and versions ---------- */
const failures = data.kinds.map(one => one.runs.flatMap((r, i) => r.held.flatMap((side, object) =>
  Array.from({ length: one.versions }, (_, version) => ({ run: i, object, side, version })).filter(card => {
    const id = (object * SIDES + side) * one.versions + card.version;
    card.words = !same(r.said[id], card);
    card.drawing = !same(r.drawn[id], card);
    return card.words || card.drawing;
  }))));
const nextFailure = [0, 0];

function showFailures() {
  const total = kind().runs.length * data.objects.length * kind().versions;
  const list = failures[state.kind], count = output => list.filter(card => card[output]).length;
  $("failures").textContent = `${kindNames[state.kind]}, all runs: ${list.length} of ${total} unseen cards fail. The words are wrong on ${count("words")}, the drawing on ${count("drawing")}.`;
}

/* ---------- all combinations ---------- */
function showWall() {
  const emit = beginReplay();
  let words = 0, drawings = 0;
  const cards = data.objects.flatMap((_, object) => data.sides.map((_, side) => ({ object, side }))).filter(card => isUnseen(card) !== Boolean(state.trained));
  $("wall").replaceChildren(...cards.map(card => {
    const id = vectorId(card), said = same(run().said[id], card), drawn = same(run().drawn[id], card);
    words += said;
    drawings += drawn;
    const tile = make("button", undefined, said && drawn ? "" : "miss");
    replay(emit, tile, id, (canvas, text) => tile.append(canvas, make("b", name(card)), make("span", text)));
    if (!said) tile.append(make("span", "Words wrong", "wrong"));
    if (!drawn) tile.append(make("span", "Drawing wrong", "wrong"));
    tile.onclick = () => {
      Object.assign(state, card, { from: null });
      showCard();
      $("frames").scrollIntoView({ block: "center" });
      $("frames").focus({ preventScroll: true });
    };
    return tile;
  }));
  const version = state.kind === 0 ? "this wording" : `picture ${state.version + 1}`;
  $("wall-score").textContent = `Run ${state.run + 1}, ${version}, ${cards.length} ${state.trained ? "trained" : "unseen"} combinations. ` +
    `Object and side right: words ${words}, drawing ${drawings}. One fixed answer gets at most 1. Failures have a thick border.`;
}

/* ---------- scores ---------- */
function bar(value, className) {
  const track = make("div", undefined, "track " + className), fill = make("div", undefined, "fill");
  fill.style.width = 100 * value + "%";
  track.append(fill);
  return track;
}

function scoreRow(title, one) {
  const row = make("div", undefined, "score"), top = make("div", undefined, "top"), track = bar(one.score.value, "");
  const line = make("div", undefined, "chance"), lazy = make("div", undefined, "top small");
  line.style.left = `calc(${100 * one.fixed.value}% - 1px)`;
  track.append(line);
  top.append(make("span", title), make("span", one.score.text, "value"));
  lazy.append(make("span", `Best lazy player: ${one.who}`), make("span", one.lazy.text, "value"));
  row.append(top, track, lazy, bar(one.lazy.value, "lazy"),
    make("div", `One fixed answer: ${one.fixed.text}. The mouth on trained combinations: ${one.train.text}.`, "small soft"));
  return row;
}

function showBars() {
  press($("asked"), ["both", "object", "side"].indexOf(state.asked));
  $("bars").replaceChildren(...data.kinds.map((one, i) => {
    const box = make("div");
    box.append(make("h3", kindNames[i]), scoreRow("Words", one.bars["words " + state.asked]), scoreRow("Drawing", one.bars["drawing " + state.asked]));
    return box;
  }));
}

function table(box, title, head, rows, main) {
  const line = make("tr"), thead = make("thead"), tbody = make("tbody");
  line.append(...head.map(text => { const cell = make("th", text); cell.scope = "col"; return cell; }));
  thead.append(line);
  rows.forEach(([first, ...cells], i) => {
    const row = make("tr", undefined, i === main ? "main" : ""), title = make("th", first);
    title.scope = "row";
    row.append(title, ...cells.map(cell => cell instanceof Node ? cell : make("td", cell)));
    tbody.append(row);
  });
  const caption = make("caption");
  caption.append(make("span", title));
  box.replaceChildren(caption, thead, tbody);
}

function showAnswers() {
  press($("outputs"), state.output);
  table($("answers"), `${kindNames[state.kind]}, ${state.output ? "drawing shows" : "words say"}`, ["Card shows", ...data.sides, "nothing"],
    kind().answers[state.output].map((row, side) => [data.sides[side], ...row.map((n, said) => make("td", n, side === said ? "hit" : ""))]));
}

/* ---------- controls ---------- */
function buttons(box, names, act, pictures) {
  box.replaceChildren(...names.map((name, i) => {
    const button = make("button");
    if (pictures) {
      const image = make("img");
      image.src = pictures[i];
      image.alt = "";
      button.append(image);
    }
    button.append(name);
    button.onclick = () => act(i);
    return button;
  }));
}

function press(box, chosen) {
  [...box.children].forEach((button, i) => button.setAttribute("aria-pressed", i === chosen));
}

const versionNames = () => state.kind === 0 ? data.captions[0].map(text => `like "${text}"`) : Array.from({ length: kind().versions }, (_, i) => "Picture " + (i + 1));

function showAll() {
  document.querySelectorAll(".kinds").forEach(box => press(box, state.kind));
  document.querySelectorAll(".runs").forEach(box => press(box, state.run));
  document.querySelectorAll(".versions").forEach(box => press(box, state.version));
  press($("parts"), state.trained);
  $("version-title").textContent = state.kind === 0 ? "Wording of the caption" : "Which picture of it";
  showCard();
  showWall();
}

function setKind(next) {
  state.kind = next;
  state.version = Math.min(state.version, kind().versions - 1);
  document.querySelectorAll(".versions").forEach(box => buttons(box, versionNames(), i => { state.version = i; showAll(); }));
  showAll();
  showFailures();
  showAnswers();
}

document.querySelectorAll(".kinds").forEach(box => buttons(box, kindNames, setKind));
document.querySelectorAll(".runs").forEach(box => buttons(box, data.kinds[0].runs.map((_, i) => "Run " + (i + 1)), i => { state.run = i; showAll(); }));
buttons($("objects"), data.objects, i => { state.object = i; showCard(); }, data.thumbs);
buttons($("sides"), data.sides, i => { state.side = i; showCard(); });
buttons($("parts"), ["Unseen (20)", "Trained (60)"], i => { state.trained = i; press($("parts"), i); showWall(); });
buttons($("asked"), ["Object and side", "Object", "Side"], i => { state.asked = ["both", "object", "side"][i]; showBars(); });
buttons($("outputs"), ["Words", "Drawing"], i => { state.output = i; showAnswers(); });

for (const [box, names] of [[$("from-object"), data.objects], [$("from-side"), data.sides]]) {
  names.forEach((text, i) => { const option = make("option", text); option.value = i; box.append(option); });
  box.onchange = () => {
    state.from = { object: Number($("from-object").value), side: Number($("from-side").value) };
    if (state.from.object === state.object && state.from.side === state.side) state.from = null;
    showCard();
  };
}
$("other").onclick = () => { // another object and another side, as in the experiment
  state.from = { object: (state.object + 1 + any(data.objects.length - 1)) % data.objects.length, side: (state.side + 1 + any(SIDES - 1)) % SIDES };
  showCard();
};
$("own").onclick = () => { state.from = null; showCard(); $("other").focus(); };
$("unseen").onclick = () => {
  const object = any(data.objects.length);
  Object.assign(state, { object, side: run().held[object], from: null });
  showCard();
};
$("failure").onclick = () => {
  const list = failures[state.kind];
  const { run, object, side, version } = list[nextFailure[state.kind]++ % list.length];
  Object.assign(state, { run, object, side, version, from: null });
  showAll();
};

/* ---------- tables ---------- */
$("parameters").textContent = data.parameters.toLocaleString("en");
kindNames.forEach((title, i) => table($("table-" + i), title, ["", "Words: object", "Words: side", "Words: both", "Drawing: object", "Drawing: side", "Drawing: both"], data.kinds[i].table, 1));
$("kept").textContent = `${data.twin_kept} of ${data.twin_cards}`;
$("rule").textContent = `Fixed before the run, for the text vectors: swap in the vector of another trained card, and words and drawing must both name that card's
  object and side in at least ${data.needed} of swaps, in every run. It passed. The picture vectors were not part of the rule; they would fail it.`;
table($("follow"), "Both outputs follow the swapped vector, trained combinations", ["Run", "Text vectors", "Picture vectors", "Text, shuffled twin: words", "Text, shuffled twin: both outputs"], data.follow);
table($("readers"), "Simple readers", ["", "Text: object and side", "Pictures: object", "Pictures: side", "Pictures: both"], data.afterwards.readers);
table($("sizes"), "The same mouth and training on picture vectors, input rescaled", ["Input", "Words: object", "Words: side", "Drawing, trained: both", "Drawing: object", "Drawing: both"], data.afterwards.sizes);
showBars();
setKind(0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
