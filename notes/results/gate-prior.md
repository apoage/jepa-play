# J319–321 · Slower updates helped one fit master the training rule

**Park this initialization.** The closed condition gained 17 complete
quartets over the aligned baseline, short of the required 77. Fifteen
of those gains came from the fit that already solved 241/256. The other
two closed fits solved 0 and 2, both well below 231. The acquisition
gate failed, so we left the reserved fresh worlds unused.

| Initial gates | Fit 2501 | Fit 2502 | Fit 2503 | Total out of 768 |
| --- | ---: | ---: | ---: | ---: |
| Aligned | 0 | 0 | 241 | 241 |
| Neutral | 0 | 0 | 140 | 140 |
| Closed | 0 | 2 | 256 | 258 |
| Open | 0 | 1 | 0 | 1 |

Every fit faced 256 training quartets. Closed gained 118 over neutral
and 257 over open. It lost no previously correct quartet in any of
the three paired comparisons. The perfect closed fit demonstrates
acquisition with supplied histories for one initialization. It says
nothing about performance on new worlds or autonomous retrieval.

The three aligned checkpoint files reproduced the original J314 files
byte for byte. An [independent checker](../../experiments/gate_replay.py)
on RO02 reconstructed targets from the world factors and checked all
12,288 recorded choices. All fit counts and paired gains agreed. In
that check the full scripted rule passed 256/256 quartets. Initial
side alone and reply alone each got 512/1,024 choices and zero complete
quartets. Replay checks scoring of the recorded choices, without rerunning
neural inference.

## Controlled comparison

The [previous audit](fork-audit.md) found that two of three fits could
follow every training prefix and still fail every complete set of branch
choices. Here we change how quickly four of 32 state coordinates initially
update. A small update fraction preserves more of the prior state and
also makes new evidence harder to write. The cell still learns its own
gate weights and biases.

| Initialization | First four gate input rows | Bias | Initial update fraction |
| --- | --- | ---: | ---: |
| Aligned | Original | 0 | Input dependent |
| Neutral | Zero | 0 | 0.500 |
| Closed | Zero | −3 | 0.047 |
| Open | Zero | +3 | 0.953 |

The [initializer](../../experiments/gate_prior.py) leaves all other entries
unchanged within each seed. Neutral controls for zeroing the input rows.
Open matches the magnitude of the bias and the initial sigmoid derivative.
These alternatives change optimization as well as state dynamics. The
comparison cannot establish how a trained network stores an intention.

The [trainer](../../experiments/gate_fit.py) reuses the [revision task](revision-choice.md).
Each of the four conditions starts from scratch at seeds 2501, 2502 and
2503 with 15,727 FP32 entries including 7,104 frozen comparison entries.
All use the same 3,072 demonstrations, shuffle schedule per seed, masked
action cross-entropy, Adam at 0.003, batch 64 and 16 epochs of 48 updates.
The gate arithmetic is authored. No cues are assigned to those four slots.

## What counts as learning the decision

The [audit](../../experiments/gate_audit.py) supplies the demonstrated
history through the fork, including a successful lookup. The network
chooses among all seven actions. This tests a conditional choice on training
examples. It gives no credit for deciding to look something up, recognizing
a gap or executing an entire plan.

Use seeds 313000–313031, both delays independently 1 or 2, both goals.
For each combination require all four choices across both preview orders
and both replies. The preregistered closed condition must solve at least
231 of 256 quartets in every fit and beat **each** control by at least 77
of 768 pooled quartets. The three fits share worlds. We do not select
the best seed or promote a different arm after scoring.

## Reproduction

Use the existing CUDA environment and new output paths. The audit returns
exit code 1 on a failed acquisition gate. The independent checker returns
zero for a valid trace and reports the decision in its JSON output.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.gate_fit --output .data/j319/first
orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.gate_audit --data-dir .data/j319/first --output .data/j319/audit
python3 experiments/gate_replay.py .data/j319/audit/traces.jsonl
```
