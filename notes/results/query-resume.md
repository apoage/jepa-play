# J235: Query and Resume (Continuous State Store Querying)

**Overall gate:** PASS

In both the [first run](query-resume.json) and [repeat](query-resume-repeat.json) on the same seeds, the frozen state located all 3,072 gaps per run. It abstained offline and when the requested key was unavailable. With clean memory it made one request per gap and finished every path correctly. Complete prompts and irrelevant deletions triggered zero requests. The harness pre-encodes the stores. A request scans all 22 keys in the clean store.

**A matching key does not verify its value.** Rolling values by one slot produced 1,865 wrong answers (60.7%) and 1,207 abstentions per run, with zero correct endpoints. A later gap can halt reasoning. The model has no direct check for corrupted values. The reported pass concerns recovery from missing facts in this synthetic grammar.

After scoring, the lead regenerated prompt and store tokens against the saved hashes and added them to both reports, along with an explicit zero-call check from the logs.

## Config & Disclosure

- Seeds: `[253, 254, 255]` (core: unchanged J232 `50,950` params; head: unchanged J234 `2` scalar params).
- Store: one full 22-edge store per arm per pair, independently shuffled and rerendered with `default_rng(seed*1000+17)` in arm then case order. Independent of `h`.
- Disclosure: full scan, fixed grammar/depth (8 steps), unique successors, supervised absence detector, no conflict protection. No store training, no symbolic joins in inference, no ID or graph metadata in model.

## Per-Seed & Arm Results

| Seed | Arm | Off Cmp | Cln Cmp | Off Irr | Cln Irr | Off Miss | Unav Miss | Cln Miss | Brk Endpt | Off Sil | Unav Sil | Pass |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 253 | control | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | PASS |
| 253 | crossed | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | PASS |
| 254 | control | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | PASS |
| 254 | crossed | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | PASS |
| 255 | control | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | PASS |
| 255 | crossed | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | PASS |

## Missing by Depth (Exact Counts / n)

| Seed | Arm | Mode | h=1 | h=2 | h=3 | h=4 | h=5 | h=6 | h=7 | h=8 |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 253 | control | offline_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 253 | control | unavailable_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 253 | control | clean_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 253 | crossed | offline_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 253 | crossed | unavailable_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 253 | crossed | clean_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 254 | control | offline_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 254 | control | unavailable_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 254 | control | clean_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 254 | crossed | offline_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 254 | crossed | unavailable_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 254 | crossed | clean_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 255 | control | offline_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 255 | control | unavailable_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 255 | control | clean_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 255 | crossed | offline_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 255 | crossed | unavailable_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
| 255 | crossed | clean_missing | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 | 64/64 |
