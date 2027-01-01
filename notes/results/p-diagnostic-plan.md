# P diagnostic — frozen training-only protocol

P0-p-freeze | G9 | research | Can a fixed rate and horizon flatten ladder s64m and both world sizes at a shared world tuple? Diagnostic round 1 of at most 3. No flagship capability or decision moves into weights. Transfer is not tested. No trace was inspected for this protocol; any run inspected before this freeze is exploratory. Independent review is pending.

## OR1 interlock (verbatim)

P (one bounded diagnostic round): keep the three B default probes if already frozen; otherwise start these together. P-L = ladder s64m seed 0; P-W16 and P-W64 = world s16m and s64m seed 101. Each runs **infonce**, common settings above, each tuple fresh in this order (peak, warmup, steps): (0.001,8000,160000), (0.0003,4000,80000), (0.0001,4000,80000), (0.0003,8000,160000), (0.0001,8000,160000). Thus 640k updates per lane. The shorter runs are full cosines, not snapshots of the longer ones. This separates rate from horizon at both lower rates (L, What follows). Freeze selection before comparing traces; already inspected runs must be labelled exploratory. No dev, tune, battery, drift or held input in selection. P never contributes a scored checkpoint.

OR1 operational ‘flat’, not proof of an optimum: use the logged means of every complete 200-step chunk (T:277–288), de-duplicate by actual resumed step, reject gaps/nonfinite/nonfinal. Average by steps in each of the last three disjoint 5%-of-budget windows (20 or 40 chunks each). Require their range ≤ max(0.005, 0.03 × their mean) AND |mean at 70–80% − mean at 90–100%| ≤ max(0.02, 0.10 × earlier mean). This checks movement before the zero-rate tail, not just the last print. Require final 10% mean ≤0.10 ladder or ≤0.40 world for InfoNCE (OR1 conservative admission caps below failed L/W regimes, not empirical floors). Select separately for L and W: among eligible tuples, shortest first, then lowest worst final-window mean across required presets, then lower peak. Both world sizes must qualify at the SAME tuple. Record the numeric winner and hash its entire config before production. No eligible tuple → no cohort, no last-minute extension or changing cutoffs.

## Execution

All fits: batch 128, chunk 200, thinking 4, BF16 compute, FP32 masters and losses, dropout 0.1, temperature 0.1, weight decay 0.05, checkpoint every 10 minutes, keep one. AdamW clip 1, uniform step-keyed rows. The harness supplies rows, labels, schedule and K; this is not evidence of reasoning. Each tuple has its own checkpoint directory, full cosine and warmup steps // 20; skip finished final checkpoint, resume interrupted identical command, use --fresh only absent checkpoints. The fit's goal rule identifies this note and its SHA-256. No production, evaluation, or result selection is authorized here.

Call A: GPU 0 CMP 170HX ladder T1–T5; GPU 1 first 3090 world s64m T1–T2; GPU 2 second 3090 world s16m T1–T5 then world s64m T3. Call B: GPU 1 world s64m T4–T5. Same run name; one wrapper lease per call. Check physical mapping before use. Source freezes:

- experiments/train_core_scale.py SHA256 1870e491bfaa190b4c27d3e76b298d616da0052ed5335d4f2ab03ea21978bd1a
- jepa_play/core_scale.py SHA256 588d01f4c0b0fe93d99a9797ad5de10c9a58c88f4dfb9681a9f7585c4aff1963

## Clock sheet

Estimates only, excluding compilation, saves and reloads. Read a fit's speed from checkpoint mtimes, never printed chunk speed. Ladder s64m CMP 26 steps/s: 80k 0.855 h, 160k 1.709 h, lane 6.838 h. Ladder s64m 3090 18 steps/s: 80k 1.235 h, 160k 2.469 h. World s64m 3090 12 steps/s: 80k 1.852 h, 160k 3.704 h, lane 14.815 h. World s16m 3090 40 steps/s: 80k 0.556 h, 160k 1.111 h, lane 4.444 h. Call A queues: GPU 0 6.838 h, GPU 1 5.556 h, GPU 2 6.296 h; parallel wall about 6.838 h. Call B GPU 1 7.407 h. Reforecast from actual saves.

## Storage and evidence

Approximately 0.80 decimal GB per s64m checkpoint and 0.20 GB per s16m with keep 1; atomic writes transiently require a second copy. Call A retains 4.0 GB ladder + 1.6 GB world64 on GPU 1 + 1.8 GB GPU 2 = 7.4 GB, plus up to 1.8 GB simultaneous transient copies. Call B adds 1.6 GB retained, plus 0.8 GB transient. All P: 9.0 GB retained, excluding staging, logs and other jobs. Before each call and each fit check `df --output=avail -B1 /media/docker` against the 15% pool floor, 424 GB; include reservations and stop before crossing it. Never assume headroom or delete existing data.

Persistent evidence: `/media/docker/work/jepa-play/<run>/<task>.log`, `ckpt/p/<fit>/config.json`, checkpoint sidecars and checkpoints. Return `out/fit-configs/<fit>.json`. Selection needs complete logs across resumes, matching source/config and train-only corpus fingerprints; missing evidence disqualifies. The visual-stream requirement is a separate standing integration requirement, not assessed by this offline training diagnostic.
