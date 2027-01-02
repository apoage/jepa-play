# Call B — RO02 operations (D3, G9)

B-STAGE | build | Can the same run continue only outstanding P diagnostics alongside two independently reviewed format smokes?

Owner: JEPA-play project owner. Purpose: D2T v2.3 smoke and P training-only diagnostics. Retain all evidence and checkpoints until retrieved and deletion authorized by owner. No launch by the builder. No production selection, evaluation, or capability claim.

## Local preparation by lead

From the reviewed checkout root with JEPA_PLAY_MAIN pointing at the main checkout (its .venv, orch runner and .data/j926/stage manifests). The dry run performs all local checks and prints the commands. Stamp the actual bundle close to release, before A exits. Use fresh paths; never alter a staged file. The two stages have different clocks. Submit the exact final SHA256SUMS digest, tasks.tsv, helpers, extras.json, plan.json, GATES.txt and git-head.txt for QMUXBR and independent review before dispatch. A restage requires review again.

    export JEPA_PLAY_MAIN="$PWD"
    staging_dir="$JEPA_PLAY_MAIN/.data/p-20270101/stage-B"
    local_results="$JEPA_PLAY_MAIN/.data/p-20270101/out-B"
    remote_command='bash remote.sh'
    bash tools/ro02_callb/stage.sh --dry-run
    bash tools/ro02_callb/stage.sh --out "$staging_dir"
    (cd "$staging_dir" && sha256sum --quiet -c SHA256SUMS && sha256sum SHA256SUMS)

The local transport builder regenerates D1C at seed 877002. QMUX verifies per-model tree hashes including the independent freeze-bound receipts, four prompt files, disjoint inventory, freeze and transport. All prompt files are mandatory for admit_generation; no eval.json, dev/held jobs, datasets, environments or donor weights travel. The schema manifest is relative to the temporary materialized input directory, not a standalone argument to ro02_stage_p.sh. Only the runner, used modules, control files and verified inputs enter the stage.

## Admission and dispatch (lead only)

Wait for A wrapper exit and verify its saved evidence, lease release and no active children. Read remote ~/HOUSE-RULES.md first. Verify the approved window, common clock, actual nvidia-smi -L mapping (0 CMP 170HX 64 GB, 1 and 2 RTX 3090), free cards, authorized /media/docker/models/hf/Qwen donors and exact manifests, env/env.sh interpreters, durable project .data/d3-registry.jsonl continuity and absence of prior smoke keys. Do not fork a registry. Verify /media/docker free bytes ≥424000000000 plus reservations including transient checkpoints, logs and returns. Leave VirtualBox, bitcoin-core and production services untouched. Stop on mismatch. Use the single approved wrapper on PATH from ~/bin; never run two wrappers.

    orch-ro02 jepa-play "$staging_dir" -o "$local_results" -- "$remote_command"

remote.sh rechecks checksums, devices, floor, weekend window and fresh B destinations. It preserves A's README and adds README.call-b in /media/docker/work/jepa-play/p-20270101. The runner sets CUDA_DEVICE_ORDER=PCI_BUS_ID and explicit CUDA_VISIBLE_DEVICES per row (empty for CPU). No seconds override: runner clock stop_at 2027-01-04T07:05:00+01:00 Prague, TERM at poll then up to 120 seconds grace before KILL, ahead of 07:20 eviction. Verify runner.log. Only ./out/ returns; scratch disappears. Save durable logs, registry, journals, replies, format results, ckpt/p and config/sidecars separately. Never infer completion from wrapper success alone.

## Rows and gates

- W64, GPU 1: p-w64-b first checks both actual A world lane logs against the planner's full chunk sequences and final configs/checkpoints. Ambiguous/resumed or incomplete evidence refuses P; investigate separately, never invent a completion. P-W64 T4 (0.0003) then T5 (0.0001), each 160000, BF16, keep one per fit. Frozen P requires all diagnostics before flat selection. W16 GPU 2 has zero remaining rows after A (all five W16 and W64 T3 assigned there); leave idle. No work stealing. The --par 2 --gated 1 planner partitions are verified then serialized with its solo emitter: the runner starts every row concurrently, and two simultaneous trainers would violate RO02-UTIL. QMUX counts both donor rows including the waiter, one serial P row and two CPU rows.
- L, GPU 0: d2t-4b → format-4b CPU → human review → d2t-8b → format-8b CPU. Only after out/.done-format-4b and independent CPU format review (no raw viewing), touch out/.go-0-1 in wrapper scratch if authorized. Never preopen or bulk drain. Gate cancels while closed at 240 minutes from staging; QMUX dependency deadlines are 21600 seconds from row start. Neither times out an admitted payload. Check .cancel-* as well as .done-*.
- Each format report requires ≥8 readable of 12 per domain. The frozen CLI also writes misses beside its temporary check copy; the returned out/D1C-<model>/freeze.json gets smoke.json only on pass, format-miss.json otherwise. A done marker means measured, not passed. A measured miss does not disqualify the other donor. Operational errors block dependents. No automatic follow-on splits.
- placeholders.txt is not staged. Instantiate after P1L / P1W separately with PY the project interpreter, CHOICE the complete readiness decision, TRACES its full input, EVIDENCE audited cohort fingerprints and review digests, GPU a verified free card, SECONDS_LIMIT a bounded admission wait, P_LADDER_CORPUS the seed0 directory, L_BUNDLE and W_BUNDLE fresh destinations. Review each new bundle separately; never append to B.
