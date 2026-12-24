# A small navigator with Glimmer offline

[Open the atlas locally](../../demos/atlas.html) after generating its local parameters with the first reproduction command below. Choose a capital and request the nationality adjective. The planner
chooses two actions. The display shows the capital, country and adjective, with
a visual for each step. Disconnect the saved facts and the same plan stops at
its first missing link. The browser test disables networking.

## Which part did the work?

1. **One-time extraction.** On RO02 the [collector](../../tools/ro02_harvest/harvest.py)
   gave the cached Glimmer 1.5 Q4_K model 55 names, one per completion. The
   prompt demonstrated the table format with Spain, Finland and Japan. No
   test answers or candidate lists were sent. Greedy generation used seed 14
   and at most 32 tokens per completion. The server stopped before evaluation.
2. **Plan.** The [navigator](../../jepa_play/navigator.py) starts with a known
   entity type and a requested type. Four actions traverse facts in either
   direction. Forty training triples yield only 16 distinct one-step transitions
   among country, capital, adjective and missing. Each role has a fixed
   16-dimensional random code. Four learned linear maps predict the next role.
   Execution chooses the shortest sequence of at most two actions ending within
   Euclidean distance 0.1 of the goal code. No two-step plans are in training.
3. **Read.** An index supplies the actual names. Missing or conflicting keys
   cause abstention. Lookup folds accents and case. This is a programmed rule.
   A separate standalone control learns associative maps for the 40 familiar
   triples using 256-dimensional hashed name features and ridge regression.
   Its decoder has the familiar vocabulary. A unique score of at least 0.75
   gives an answer. Otherwise it can consult the external index if connected.
4. **Express.** Browser text uses templates. A worker turns the predicted role
   and a fixed projection of the retrieved name into a color image. There is
   no language model in the browser. The demo omits the familiar-name control.

## Results

[Experiment](../../experiments/harvest.py) · [Scores, seed and plans](harvest.json)

| Test | Exact match | Abstentions |
| --- | ---: | ---: |
| Familiar facts, standalone, all four queries per group | 160/160 | 0 |
| New facts, standalone | 0/220 | 220 |
| New facts, saved memory connected | 220/220 | 0 |
| Direct country to capital or adjective | 110/110 | 0 |
| Capital to adjective or reverse, via country | 110/110 | 0 |
| Same two-step questions, symbolic join | 110/110 | 0 |
| Same questions, one action allowed | 0/110 | 110 |
| Same questions, adjective links shifted by one | 0/110 | 0 |

Rows overlap. These are four ways to query each of **55 triples**, with only
two distinct two-step plans. Exact spelling and accent-folded scores agreed.
The direct and two-step criteria set in the experiment passed. The reported
numbers measure agreement with [our fixed labels](../../tools/ro02_probe/fresh.py).
A role is explicitly supplied and the query uses a canonical name. No free-text
understanding, broad reasoning or factual verification is established.

The [static table experiment](multitoken.md) scored 71/110 direct questions
without any teacher generation. Here the teacher has already answered the
specific facts offline. That different information budget matters. The result
shows that short plans can traverse a small saved graph, with no advantage
over a symbolic join on this task. A false edge produces a confident error.

## Reproduce

The [saved fact table](atlas-facts.json) contains the 55 parsed facts. Refit and evaluate locally without
loading the teacher, tokenizer, exported vectors or a remote connection.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.harvest --saved
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_navigator.py
node tools/check_atlas.cjs  # optional, with Playwright and Chromium already installed
```

To regenerate the teacher output, follow the RO02 scheduling and storage
rules in AGENTS.md. Use the verified 170HX UUID and the previously cached
GGUF. Only send the scripts and name list. A rerun regenerates demo data.

```bash
stage=$(mktemp -d)
cp tools/ro02_harvest/{run.sh,harvest.py} "$stage/"
.venv/bin/python -c 'from tools.ro02_probe.fresh import FRESH; import json; print(json.dumps(sorted(row.split()[0] for row in FRESH)))' > "$stage/countries.json"
orch-ro02 jepa-play "$stage" -o "$PWD/.data/glimmer-harvest" -- "bash run.sh ${GPU_UUID:?}"
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.harvest
```
