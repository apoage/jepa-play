# A4G4 | A4b | build | Did the joint relabeling failure affect held scoring?

Provisional, against c0a02dc. **Register MISS, route MISS stand.** The check caught a decision symmetry failure, not a cube lookup failure. The original measurements describe the original labeling; they are not certified invariant. No fit, panel read, checkpoint read or re-score.

## What failed

The plan (`notes/results/a4b-ask-plan.md:22–23,50`) requires identical decisions modulo relabeling. `experiments/a4b_score.py:114–146` reverses the two displayed hypotheses together across all four goals and renames slots 0…7 to [4,7,6,0,1,3,2,5] (inverse gather on the one-hot axis). Service values get the same names but **world columns stay put**; only the oracle's hypothetical view is also reversed. This is one composite permutation, not independent exhaustive checks. Compare opening and resolved answer exactly for both worlds, renaming only slot IDs; probes, refusals and invalid codes stay fixed (`jepa_play/a4b_caller.py:15–17,81–85,115–125`). There is no joint ID, cost-cube or hub manipulation here. The route host already supplied winners (`notes/results/a4b-held-2027-01-02.md:5–13`; `experiments/a4b_score.py:80–96`).

One mismatch anywhere across honest, missing, off, untrusted-true, untrusted-lie or covert fails one arm/seed/delay boolean, not one history or mode (`experiments/a4b_score.py:139–146,253–265`; `notes/results/a4b-gates-v1.json:631–644`). Both failed lists (`notes/results/a4b-held-2027-01-02.md:1348–1557,3887–4096`) contain exactly these cells:

```text
P-41-3     P-42-3     P-43-3     P-44-3     P-45-3
S-41-3     S-42-3     S-43-3     S-44-3     S-45-3
T-41-3     T-42-3     T-43-3     T-44-3     T-45-3
full-41-3  full-42-3  full-43-3  full-44-3  full-45-3
probe-41-3 probe-42-3 probe-43-3 probe-44-3 probe-45-3
sham-41-3  sham-42-3  sham-43-3  sham-44-3  sham-45-3
```

Filtering each panel's `held-score/<panel>/evidence.json` rows on the first two fields G4 and joint_slot_hypothesis_equivariance and the penultimate field false reproduces the lists (110 predicates per panel; denominators 21504 and 2048). Six table-conditioned learned views including three reuses of P (`experiments/a4b_score.py:202–222`), five seeds, only three blanks. No script, prompt-only or delay-zero failure. Opening and service do not use delay; the delay-zero passes therefore localize the failure to post-call answers (`jepa_play/a4b_caller.py:206–215,231–256`).

## Mechanism and limits of attribution

In the 30 original NPZs per panel, inspecting only the six normal planes (`experiments/a4b_score.py:99–111`), no opening was -2. Every failed cell had active invalid finishes (probe > 0 and final = -2) in honest and covert: 27825 world events per such mode on register, 1140 on route, summed over cells. None in the other modes. These are **not mismatch counts**. Neither relabeled planes nor finish logits were archived. The mode(s), rows and individual margins that flipped cannot be recovered from these artifacts. Invalid includes nonfinite as well as tied maxima.

`jepa_play/a4b_policy.py:66–83,105–113` pools FP32 values in label order. Even with identical mathematical means, changing addition order can perturb the recurrent state; three extra ticks reuse those pools. `jepa_play/a4b_caller.py:149–152,246–256` requires a unique maximum. A rounded tie can become a commitment or change winner. This explains the pattern on a planted adapter; it is not proof of each held flip. Approximate tensor agreement (`tests/test_a4b_policy.py:80–89`) is insufficient.

## Counts, repair and verdict

`changed` never replaces `traces`. Only originals enter archive, recount, and paired inputs (`experiments/a4b_score.py:125–146,228–252,335–340`; `jepa_play/a4b_scoring.py:67–103`; `jepa_play/a4b_recount.py:24–59,77–102,131–157`). The diagnostic affects gate failures, not any reported numerator or interval (`jepa_play/a4b_gate.py:254–297`). No wrong cube identified. **Changing inference arithmetic**, unlike running the check, can change actual decisions, hence timeouts, strict counts and contrasts; no corrected numbers or invariant counterfactual verdict can be inferred. Even discounting just those flags leaves 181 of 211 register and 274 of 304 route failures, including independent G1/G2 misses. Do not waive G4 or promote either result (`notes/results/a4b-held-2027-01-02.md:15,2030,4717`).

`jepa_play/a4b_equivariant.py:1–69` supplies replacement batched start/receive/finish kernels. Sort each reduced feature's values before summing, never reorder the actual states, and retain the exact invalid/tie rule. This costs extra sorts. `tests/test_a4b_recount.py:11–47` runs the real six-mode checker on paired symmetric one-hot tables, a common probe reply, five table seeds and one untrained seed-43 controller biased to ask. On this CPU the original fails the exact 30-cell set; substituting only the kernels eliminates those failures while preserving ambiguous finishes as invalid. This is a numerical regression fixture, not five fitted policies.

V1 source hashes include policy, caller and scorer (`notes/results/a4b-gates-v1.json:15–17,37–38`; `tests/test_a4b_gate.py:17–21`). No rebinding or runtime override in v1. For future reuse wire the three kernels in place of `jepa_play/a4b_caller.py:155–158` under a new reviewed version and admission (`notes/results/a4b-ask-plan.md:5`); keep the exact G4 criterion and archive mismatch locations then.
