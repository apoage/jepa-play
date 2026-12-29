# Round 164 · Earlier reports change the next action

The same 12,808-parameter controller learned to challenge the first reading when two earlier signs disagreed. It still handled all twelve [previous modes](joint-retention.md) without that history. Each of three policy fits solved 64/64 strict joint worlds at delays 1, 2 and 4.

| Frozen replay | Complete history worlds at each delay, all three fits |
|---|---:|
| Learned policy | 64/64 |
| Flip the second history sign | 0/64 |
| Erase both signs | 0/64 |
| Clear the recurrent state after the signs | 0/64 |
| Round 161 reference | 0/64 |

In 4,608 paired cases the current observations and preceding actions were identical through the first reply. The earlier signs changed whether the model advanced or requested a second source. Each policy made zero secondary reads on clean cases and exactly one on provisional cases. All checks used live vector stores.

**The task supplies a reliable warning.** The harness shows equal signs for clean sources and opposite signs for provisional ones. Comparing the signs in a script suffices. The GRU must remember their relationship, with no magnitude cue in these cases. This does not establish trust estimation from naturally occurring history. In a separate stress test a silently flipped second reading with no warning still caused 2,304 wrong answers per fit.

The auxiliary predictive loss failed. Its three strict joint counts at delay 4 were 32, 61 and 37. Shuffled actions produced 55, 64 and 53. Every predictive fit violated a safety condition. Keep the supervised checkpoint as a private challenger.

## Reproduce

Run the following as Python modules in the project environment. Create FITS first and run each training job under its GPU lease. Use a fresh output directory for each evaluation.

- `experiments.audit_history_fit FITS --seed 11` and repeat for 12 and 13.
- `experiments.audit_history_eval FITS ROUND161_FITS DEV --dev` then `experiments.audit_history_eval FITS ROUND161_FITS PRIMARY`.
- `experiments.audit_stream FITS --seed 11 --mode first_flip --sign 1` prints the first development trajectory and latent tiles. With rendering blocked until terminal text, 24 replays produced 186 ordered tiles for 186 segments.

The 38-state GRU used FP32 highest, Adam 0.001, batch 64, 2,000 updates and 18,540 stored values including training heads and targets. Training worlds 843000–843127 use delays 1 and 2. Each has nine legacy conditions and six prefixed conditions. The first-source contradiction was held out of prefixed training but familiar without the prefix. Development world 11 preceded 843500–843563. Each joint group requires twelve lead/sign combinations across twelve original and eight prefixed conditions. Both prefix actions must be ADVANCE. Replay continues after an incorrect prefix only for diagnosis. Incorrect prefix actions invalidate the group.

The gate required 58 groups per delay and seed, no premature answers, false refusals, prefix errors or illegal verification, correct verification counts, and a 20-group lead over each history control plus the original reset and blind checks. An auxiliary win also required strictly beating both alternatives in every fit and delay. The historical controller remains available.
