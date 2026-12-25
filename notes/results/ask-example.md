# J110 ask-example

Terminal demo for a live clarification exchange with asynchronous latent color tiles. No new accuracy claim is made.

## Usage

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.ask_example SOURCE EXEMPLAR [--connected] [--data-root .data] [--plain]
```

Default offline mode loads only J91 `navigator.npz`. Connected mode explicitly recomputes J100's 83 clean anonymous links as an opaque lookup (seeds 23/25/31, shuffle 96, 240 probes) without role, perm, or atlas access.

The first name supplies the subject. The second shows what kind of answer you want. For example, Berlin is a capital, so asking about France with Berlin as the example gives Paris.

Offline mode supports familiar names. Connected mode also accepts external names in either position. The clarification prompt runs when both names are external, the example has no hits and the source has at least one hit. Use another external example of the same kind.

Try this from a checkout with the local bundle and evidence caches. Enter `Luanda` when prompted.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.ask_example Albanian Algiers --connected
```

## Observed transcript (`--plain`)

Offline local request `France Berlin`

```text
ask-example (offline): source=France exemplar=Berlin
step 0: op 2 on France -> Paris
  [tile q=0 s=0 digest=b2a42e749cbb0ff3]
  |=++==++=|
  |==++=++=|
result: Paris
```

Offline unknown request `Albanian Algiers`

```text
ask-example (offline): source=Albanian exemplar=Algiers
unknown: no plan for Albanian toward Algiers
  [tile q=0 s=0 digest=e7daebb87fed12ff]
  |++=+==++|
  |=++=++=+|
result: unknown
```

Connected request `Albanian Algiers` with stdin `Luanda`

```text
ask-example (connected): source=Albanian exemplar=Algiers
unknown: no plan for Albanian toward Algiers
  [tile q=0 s=0 digest=e7daebb87fed12ff]
  |++=+==++|
  |=++=++=+|
source exists in external store, exemplar goal was not found.
Enter another external example (blank to decline): step 0: op 0 on Albanian -> Albania
step 1: op 2 on Albania -> Tirana
  [tile q=100000 s=0 digest=6b373262b97cb159]
  |++====+=|
  |=+++++=+|
  [tile q=100000 s=1 digest=df89cff14ce8b5d6]
  |=++==++=|
  |==++=++=|
result: Tirana
```

Connected request `Albanian Algiers` with blank stdin declined without retry, printing `clarification declined.` and `result: unknown` with 1 tile. EOF stdin declined without retry, printing `clarification declined (EOF).` and `result: unknown` with 1 tile.

## Limitations

The demo operates over a fixed prefiltered vocabulary and assumes a cooperative same-role external example on clarification. It performs no natural language parsing and makes no general correctness or open-domain guarantee.
