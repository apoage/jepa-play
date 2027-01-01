# T-SREF launcher build

T-SREF-ladder-reference | G9 | build | Can a resumable single-lease launcher prepare the matched small L reference at every frozen P tuple, without evaluation or duplicate launches?

Scope: launcher and mocked tests, then one 200-step GPU smoke. No flagship change, no decision moves into weights, no transfer claim. The harness supplies corpus paths, losses, seeds, all schedules, chain order, concurrency and goal rule. Production stays with the orchestrator after review. Independent review pending; this node is not closed.

Local verification: 50 fits, 10 ordered five-tuple chains; default concurrency 2. Mocked tests cover exact commands, fresh/resume/skip, appended logs, disk-floor refusal, failure propagation, nonblocking chain replenishment and duplicate-root lock. The launcher stops a failed chain and continues other chains; an interrupted trainer returning zero without the final checkpoint also fails the chain. Bash 5.1+ is required for wait -n -p.

One real smoke ran under the local GPU lease: 200 updates, batch 8, chunk 100, seed 0, InfoNCE, 3,371,776 parameters, GPU BF16 compute and FP32 master/optimizer checkpoint leaves. Lease-inclusive wall 36.12 seconds; trainer wall 28.256 seconds. Final checkpoint, JSON sidecar and matching copied config verified. Only train was opened; no eval scoring occurred. The retained checkpoint is 40,507,534 bytes. No files were removed by the worker; the requested trainer keep-one policy pruned its intermediate smoke checkpoint.

Smoke evidence: local `tsref-smoke/` (not distributed). GPU samples (utilization, memory): (15%, 1030 MiB), (7%, 1821 MiB). Sparse startup/compile-dominated samples do not establish production utilization or peak memory. One retained checkpoint is insufficient for steady checkpoint-mtime throughput; printed chunk speeds are not used.

Estimate only, at 150 updates/s per concurrent chain: 640,000 updates and 1.185 hours per chain; 6,400,000 updates and 11.852 summed chain-hours; 5.926 wall-hours with two equally fast chains, before compilation, I/O and GPU contention. Reforecast from real checkpoint mtimes; increase TSREF_PAR on a later launch if sustained utilization remains under 80%.

This offline training diagnostic does not assess the separate standing latent visual-stream requirement. No capability gain or convergence claim is made. Full CPU batch suite and outside review belong to the lead before landing; production is not launched by this worker.
