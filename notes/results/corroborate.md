# Round 159 · Choosing when to cross-check

A 12,808-value recurrent policy learned to request a second opinion for
provisional replies and refuse when it received conflicting or missing
evidence. Each fit used 23,040 secondary requests across 20,736 episodes.
Checking every inspected key cost 36,864. **Selective verification saved
37.5% of secondary requests with identical answer correctness.** A scripted
threshold policy matched every learned action. Skipping verification caused
18,432 unsupported answers.

## What moved into the weights

The [earlier adapter](live-inspect.md) queried both stores itself and
converted disagreement into a zero. Here the model gets the primary sign
and can issue a sixth action, VERIFY, immediately after INSPECT. It sees
the raw second sign or zero, then chooses whether to proceed or refuse.
The simulator sets provisional magnitudes to 0.5 and trusted magnitudes to
1. This explicit cue makes verification timing simple. No automatic reply
comparison is supplied to the model. The action budget, cue representation,
reply protocol and expert demonstrations are authored. A confident false
source is outside this gate. This is a simulator result.

All three fits scored 64/64 at each gap, requiring all 12 variants across
all nine modes with minimal reads. Reset and blind each scored zero, as did
always and never verifying on this efficiency-sensitive measure. Always
verifying solved every episode if excess calls are ignored. The preregistered
gate required 58/64, a 20-group lead over reset and blind, no unsupported
answers and no false abstentions per fit and gap. We checked equal action
prefixes through the first different reply. Neither a teacher nor an external
model runs at inference.

## Reproduction

FP32 highest precision, JAX 0.11.0 on RO02, 2,000 Adam updates at 0.001,
batch 64. One fit per GPU under the lease, seed 11 CMP 170HX and seeds
12 and 13 separate RTX 3090s. Each archive holds 18,540 parameters including
unused auxiliary and target arrays. Worlds 797000–797127 used gaps 1 and 2
with clean and six single-provisional modes. Primary worlds 797500–797563
added gap 4 and two unseen double-provisional combinations.

Before training we checked the public script against expert trajectories in
all nine modes on world 11. The first trained evaluation omitted the DEV flag
and ran the locked primary first. We preserved it unchanged, then ran the
trained DEV check. No selection or tuning followed.

```bash
.venv/bin/python -m experiments.corroborate_run "$FITS" --seed "$SEED"
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.corroborate_eval "$FITS" "$DEV" --dev
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.corroborate_eval "$FITS" "$PRIMARY"
```

## Cross-device repeat

We retrained 11 on RTX 3090 and 12 on CMP 170HX without replacing either
original. Maximum absolute active-weight differences were 7.15e-7 and
1.91e-6 respectively. Every learned action matched the originals on all
41,472 paired episodes. This repeat covers the ordinary policy, with reset
and blind controls reported only for the original runs.

## Provenance and exposure

One primary world, 797500, appeared in pre-fit engineering fixtures for
all modes and gaps. It was never in the training split. We retain all 64
worlds in the declared denominator. The other 63 also passed. All fits,
modes and delays reuse the same 64 underlying worlds. The independent audit
reconstructed scores and complete observation prefixes from saved transcripts.
It did not rerun training or certify checkpoint history. The lead retained
the original fit archives, hashes and separate DEV and primary outputs.
Round 160 used a fresh world range with the same frozen weights.

| Fit | Original training archive SHA-256 |
| --- | --- |
| 11 | `a52898011f44e560fde4a05f8ca58b8ec5f78ffe95793a53fd49fed3f4eccda2` |
| 12 | `77294508eb63a51fe2fa85454d4e9784e15bd763fba107b8e04390ca783173e4` |
| 13 | `dc32e7256563475870b02d7f5c08a167098cc2c4e8af486fb9d6aa4c5f4005da` |
