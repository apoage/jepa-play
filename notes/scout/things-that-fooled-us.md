# Things that fooled us

Scout report, 2026-12-22 (Claude, read-only). Source: the written history of the old project, December 2025 to November 2026.
Source paths are relative to the old project, Trader, published as [Poppy](https://github.com/apoage/Poppy). `LEDGER` means `experiments/LEDGER.md`.

These are failures of measurements, wiring and reasoning, written down so they cost less the second time.
Many were found by the project's own checks. Section 4 lists the checks that worked.

---

## 1. Checklist: before believing a good result

Ordered by how many cases below stand behind each question. A case can stand behind more than one.

| # | Ask | Cases |
|---|---|---|
| 1 | **Is the new part really running?** Show that its output, gradient or weights change when it is switched on, and that the run differs from the run without it. A flag on the command line is not evidence. | D1 D2 D4 D5 D6 D7 D8 D9 D10 D11 D14 E3 C4 C5 |
| 2 | **Is the cause proven, or only plausible?** Change that one thing and nothing else. Expect the symptom to go away, and to come back when the change is undone. | F1 F2 F3 F4 F5 F6 F7 F8 F9 G2 G3 G5 |
| 3 | **Does the test measure the model that will be used?** Same inputs, same way of choosing the answer, same settings, same item list. Do two independent tools agree on the same weights? | C1 C2 C3 C4 C5 C6 C7 F3 F7 F8 K2 |
| 4 | **Would it survive five seeds, compared pair by pair?** How many variants were tried before this one won? How big is the normal gap between two identical runs? | G1 G2 G3 G4 G5 G6 G7 G8 F8 B6 |
| 5 | **Can this test fail, and can it pass?** Feed it a broken model and a known-good signal. It must reject one and accept the other. | H1 H2 H3 H4 H5 H7 E5 K1 B1 |
| 6 | **What does a lazy answer score?** Always the commonest answer, always the average, random, untrained model, simple rule. Report per class. | B1 B2 B7 B8 H5 H6 E3 E4 E6 |
| 7 | **Did the thing we care about move, or only a number near it?** | B3 B4 B5 B6 B7 F2 I2 C1 |
| 8 | **Is a zero, flat or suspiciously round loss a warning?** Compare with the loss of a uniform guess and of a constant guess. Print the range of targets and predictions. | E1 E2 E3 E4 E5 E6 D4 D14 |
| 9 | **Is the training signal correct and learnable?** Line up teacher and student by name, look at ten examples by hand, and check that the student can see what the teacher used. | I1 I2 I3 I4 I5 E2 D8 F3 |
| 10 | **Could the answer be in the input?** An untrained model should score at chance. Remove the suspect input and watch the score. | A1 A2 A3 A4 I5 J2 |
| 11 | **Does the guard look at the object that matters, at full size, on the real path?** | K1 K2 K3 K4 K5 K6 |
| 12 | **How much different data was really used?** Count unique items seen, not items configured. Count independent events, not rows. | D3 D12 D13 G7 G8 C6 |
| 13 | **Is the old number we compare with still valid?** Follow it to its last correction, and correct it where it was first written. | J1 J2 J3 J4 J5 C1 |
| 14 | **What happens when something is missing?** A missing file, key, teacher or result must stop the run, not turn into 0, random weights or an empty list. | C7 D7 D14 J5 K5 |
| 15 | **Did the run finish, in a sane world?** Check how much of the test was completed, and whether the environment hands out something for nothing. | C4 A3 F4 |

---

## 2. The cases

How to read the marks:

- **What it was** is stated in the notes unless marked *(my inference)*.
- **Early check** is marked **[notes]** when the notes themselves name or later adopt it, and **[inference]** when it is my reading.
- Cost and time unnoticed appear only when written down.

Some words: *oracle* = labels made with knowledge of the future. *HOLD* = do nothing, the correct label 94 to 99 % of the time.
*Alpha* = return above a baseline. *pp* = percentage points. *Search* = planning on top of the model's first guess.
*Seed* = the random start of a run. *Out of sample* = data from a period never trained on.

### A. The answer was in the input, or the world gave free gifts (4 cases)

**A1. An untrained model made over 1000 %**
- Looked like: 777 to 1492 % alpha in the first epoch.
- Was: a chain of future leaks. The observation contained 59 future prices, and trades executed at a shifted time. After four fixes the note said all known leaks were fixed. The next day still showed 1753 %. The model could also see the very price it traded at, and that bug lived in a second copy of the observation code that was missed the first time.
- Found: by treating "random model should get about 0" as a test. After the fixes and a cleared compile cache it read -0.02 %.
- Also: one of the first fixes was itself wrong and was reverted.
- Source: `lore/notes_2026-01-29.md:3-12`, `:50`, `:69`; `lore/notes_2026-01-30.md:3-9`, `:145-168`, `:195-198`, `:211-232`
- Early check: run the untrained model through the full test first. **[notes]**

**A2. The model's "memory of itself" was the answer sheet**
- Looked like: best agreement ever, 72.7 %, then 97.8 to 98.5 %.
- Was: new inputs meant to describe the model's own past held the oracle's position after the action at the same step. The model was asked to predict something it was being shown.
- Found: the note called 98.5 % "too good". After shifting the input one step, the score fell straight to 50 %. A design note had claimed there was no leak, although one reviewer had raised it.
- Follow-up: still wired to the oracle's history rather than the model's own, which caused C2 the next day.
- Source: `lore/notes_2026-02-21.md:13-19`, `:90`, `:110`, `:118-126`, `:239-284`; `lore/notes_2026-02-22.md:62-76`
- Early check: for every input, ask "could this be computed before the answer is known?", then blank it and compare. **[inference]**

**A3. The simulator handed out free money, three times**
- Looked like: profit.
- Was: (1) orders filled at a better price than possible, with code comments calling it intentional; (2) opening a short position by limit order cost no deposit, leaving about 76 % alpha after the leaks were fixed; (3) months later, a fee rebate created money from nothing (+939 on a score where 1 to 2 is good).
- Found: the third by a small smoke test before the real run.
- Source: `lore/notes_2026-01-15.md:410-440`; `lore/notes_2026-01-30.md:236-272`; `lore/notes_2026-06-22.md:32-50`
- Early check: let a random or do-nothing player play. It must not win. **[inference]**

**A4. Measuring and acting at the same instant**
- Looked like: a daily signal with a strong link to the outcome (rank correlation 0.119).
- Was: the signal was computed from the same closing price it then acted on. With one day of delay the correlation was 0.012. In a sister test a score of +4.45 became +0.73.
- Found: by a one-day-delay variant. The notes say a shuffle test cannot catch this.
- Source: `lore/notes_2026-09-28.md:146-151`
- Early check: always run a delayed variant next to the main one. **[notes]**

### B. The number went the right way, the goal did not (8 cases)

**B1. 98.4 % agreement by doing nothing**
- Looked like: 98.4 % agreement with the teacher from step 100.
- Was: the teacher said HOLD 98.4 % of the time, and so did the model. After the training metric was fixed, the validation metric still used the old formula, printed "SUCCESS" and stopped the run after epoch 0. A week later 52.5 % "balanced" agreement hid only 9.4 % on the class that mattered.
- Source: `lore/notes_2026-02-10.md:196-203`, `:289-338`; `lore/notes_2026-02-17.md:98-123`
- Early check: print the score of "always the commonest answer" beside every score, and report each class. **[inference]**

**B2. "Value calibration excellent"**
- Looked like: prediction error down to 0.69.
- Was: the targets had been rescaled to a tiny range, so 5 of 751 output bins were in use and the model predicted zero for everything. The later audit calls it a local minimum, "not actual learning".
- Unnoticed: about a week between the two notes.
- Source: `lore/NOTES_20251228.md:313-326`; `lore/2026-01-04_information_loss_audit.md:9-21`
- Early check: compare the error with that of a constant guess, and count the bins in use. **[inference]**

**B3. More accurate, far worse**
- Looked like: 55.8 % step accuracy against 32.9 % for a rival model.
- Was: the accurate model lost 154 %, the inaccurate one lost 5.75 %.
- Found: when both were finally scored on the outcome.
- Source: `lore/notes_2026-04-08.md:42-51`, `:127-129`
- Note: the explanation given at the time ("search is adding real value") was itself reversed, see F7.
- Early check: score the end goal from the first run on. **[notes]**

**B4. An error tracked for two months that meant nothing**
- Looked like: benchmark value error falling 1160 to 291 to 185, read as progress.
- Was: it compared predictions limited to -5..5 with targets of 0..40. The drops came from changes to the pipeline, not from learning. The note says "meaningless all along".
- Cost: 2+ months as a progress signal. A note two weeks earlier had already called the number a metric bug.
- Source: `lore/notes_2026-03-29.md:97-124`; `lore/notes_2026-03-15.md:196-199`
- Early check: print the range of both sides of every error. **[inference]**

**B5. Agreement with the teacher that ignored direction**
- Looked like: richer inputs raised agreement from 76.7 to 83.3 %.
- Was: agreement counted whether the same item was picked, not whether the direction was right. Direction accuracy barely moved (0.569 to 0.576), and on the benchmark the direction was a coin flip. The note says the metric "was misleading".
- Source: `lore/notes_2026-04-22.md:513-544`
- Early check: build a wrong answer that differs only in the part you care about, and see whether the metric drops. **[inference]**

**B6. Using more of the vocabulary did not mean a better vocabulary** *(also in the earlier scout report, confirmed)*
- Looked like: more tokens in use, so a richer code. An early small test reached 85 %.
- Was: at larger scale, 74 % usage scored 40/150 on transfer, while 63 % usage scored 89/150. The 85 % did not reproduce. In one design the "use more tokens" loss made collapse worse (34 of 256 tokens instead of 64).
- Fair reading: a badly collapsed code really was poor (23/150). Past that point, usage stopped ranking the variants.
- Source: `lore/notes_2026-06-06.md:263-282`, `:341-347`
- Early check: choose by transfer score, use usage only as a collapse alarm. **[inference]**

**B7. A healthy training run that did nothing**
- Looked like: healthy entropy and reward loss for 2000 epochs, and a test profile that seemed to do well in falling markets.
- Was: on the test it chose HOLD every time, 0 actions in 1670 decisions. The profile was just the market's return with a minus sign.
- Source: `lore/notes_2026-07-06.md:105-149`
- Early check: print the spread of answers on the test set before any score. **[inference]**

**B8. Skill that was mostly size**
- Looked like: an advantage in 16 of 16 comparisons (+0.10 to +0.29).
- Was: about 85 % disappeared once both sides took the same amount of risk. Two ways of matching gave opposite signs, so the ledger ends at UNRESOLVED. In another experiment the unmatched reading would have been +0.321 and the matched one was -1.308.
- Source: `LEDGER:45-50`, `LEDGER:109`; `lore/notes_2026-08-19.md:96-111`
- Early check: match the obvious confounder before comparing. **[notes]**

### C. The test was broken, or tested something else (7 cases)

**C1. A whole campaign scored with the wrong way of choosing answers**
- Looked like: variants with clear gains and one "CATASTROPHIC" loss of -16.54 pp, for which three plausible mechanisms were written down.
- Was: the benchmark took the model's first guess, while real use ran search on top. Rescored the right way, the catastrophe became +0.13 pp, nothing. The seed that had read -37.93 became the best seed, at +1.88.
- Cost: 14 evaluations affected.
- Source: `lore/notes_2026-05-19.md:329-359`, `:432-444`; `lore/notes_2026-05-20.md:5-48`; `lore/notes_2026-07-05.md:101-118`
- Early check: use one shared "choose the answer" function in test and in use. **[inference]**

**C2. Good in training, chance in the benchmark**
- Looked like: 83.6 % agreement in training.
- Was: 33.8 %, chance level for three answers. In training the model received a perfect history from the oracle. In the benchmark it had to live with its own. The first repair created a new mismatch. In March, training again read 85 % against 48 % in the benchmark.
- Source: `lore/notes_2026-02-22.md:26-49`, `:62-76`, `:109-132`; `lore/notes_2026-03-15.md:183-214`
- Early check: during training, also score with the model fed on its own outputs. **[inference]**

**C3. Two tools, same weights, opposite verdicts**
- Looked like: +0.839 in one tool and -0.6145 in the other.
- Was: one tool silently used a different item list. 63 of 64 slots held the wrong item. With the list pinned the tools agreed to 0.0002. The older checkpoint's own number stays unresolved.
- Source: `LEDGER:100-101`; `lore/handoff_2026-08-07_instrument-disagreement-subtractive-search-planner.md:28-68`
- Early check: store item names and order inside the checkpoint and refuse a mismatch. **[inference]**

**C4. Detailed conclusions from runs that had died at the start**
- Looked like: a careful FAIL with "every mechanism-level number moved the right way".
- Was: the simulated account went bankrupt after 1.7 % of the test window. The fix already existed but was off by default, so an exact rerun also ran the broken version. First coherent measurement: 6 of 6 trained versions were worse.
- Source: `LEDGER:88`, `:92`, `:99`; `lore/handoff_2026-08-07_instrument-disagreement-subtractive-search-planner.md:28-68`
- Early check: print "completed N of M" next to every score. Make fixes the default. **[inference]**

**C5. The benchmark quietly built another model**
- Looked like: poor benchmark results.
- Was: flags describing the model were not passed, so a reduced ("lobotomized") version was tested. In April and June, settings were again dropped silently because the config class had no such field.
- Source: `lore/notes_2026-01-15.md:317-336`; `lore/notes_2026-04-24.md:89`; `lore/notes_2026-06-26.md:40-46`
- Early check: unknown settings must raise an error. Rebuild the model from the settings saved with the weights. **[inference]**

**C6. A replacement dataset with most of the items missing**
- Looked like: first results on new data (31 decisions).
- Was: the substitute dataset covered 27 of 64 items. A known-good model scored -0.344 on it instead of +0.839, which invalidated that night's number.
- Found: by the round-trip test "does a known result reproduce here?"
- Source: `LEDGER:79`, `:81`, `:86`
- Early check: reproduce a known number on any new test set before reading a new one. **[notes]**

**C7. An empty result that looked like "nothing found"**
- Looked like: a summary file with no positive findings.
- Was: the summary script looked for the wrong key names and wrote `[]`. The ledger calls it a "silent fake-null". The real data said 1 of 5 windows positive.
- Source: `LEDGER:105`; `lore/notes_2026-08-25.md:36-48`
- Early check: a summary with fewer rows than runs must fail. **[inference]**

### D. It was never switched on (14 cases)

**D1. Merged models were saved but never loaded**
- Looked like: two training branches being merged regularly.
- Was: the merged file was written, but the branches kept their old weights.
- Unnoticed: 5 merges, while the branches drifted apart (similarity 0.72 to 0.30).
- Source: `lore/notes_2026-02-07.md:372-392`
- Early check: after a load, compare a fingerprint of the weights with the file. **[inference]**

**D2. A new memory module with infinite gradients** *(earlier scout report, confirmed)*
- Looked like: a clean smoke run.
- Was: the gradient was infinite at every step, and `optax.zero_nans()` hid it. The module did nothing. After the repair, its gate still could not move because of its starting value and learning rate.
- Last word: when it did run, it scored -3.11 pp, later about -0.33 under the corrected test. So no gain.
- Source: `lore/notes_2026-05-16.md:89-129`, `:161-177`; `lore/notes_2026-05-19.md:244-266`; `lore/notes_2026-05-20.md:17`
- Early check: log the raw gradient norm before any cleaning, and the number of cleaned values. Assert that new weights moved. **[inference]**

**D3. Training on far less data than believed, four times**
- Looked like: large, varied datasets.
- Was: samples drawn only from the newest 0.2 % of the memory (January); 17 times too much repetition of 16 episodes (February); under 1 % of each segment seen per visit (March); the same 17 segments for 1000 epochs, 6.3 % of the data (April).
- Source: `lore/notes_2026-01-31.md:237-242`; `lore/notes_2026-02-16.md:154-156`; `lore/notes_2026-03-15.md:32-41`; `lore/notes_2026-04-08.md:53-66`; `lore/notes_2026-04-13.md:33-37`
- Early check: log unique examples seen per epoch. **[inference]**

**D4. A new loss identical to an old one**
- Looked like: a new training idea.
- Was: algebra. The shared term cancels, so the "velocity" loss equalled the existing loss. The log showed the same two numbers, 8.79 and 8.79, every epoch.
- Later: a result with this same flag was celebrated, see G3.
- Source: `lore/notes_2026-04-22.md:650-665`, `:703`
- Early check: two losses that match to all printed digits are the same loss. **[inference]**

**D5. A cache that was fully built and never used**
- Looked like: a slow 47-minute step, first blamed on a table join, then on a cold start. Precomputing the data did not help.
- Was: one missing key in one dictionary, so the cache was off. With it, 2852 seconds became about 26.
- Cost: 9 runs launched, 0 evaluations.
- Source: `lore/notes_2026-06-17.md:176-223`
- Early check: log cache hits and stop if zero. **[inference]**

**D6. Noise added to 3 of 15 difficulty levels**
- Looked like: strong results on synthetic data (+51), poor on real data (-61).
- Was: levels 3 to 14 never received noise, so their patterns could be memorised. One of several causes listed.
- Source: `lore/notes_2026-01-15.md:23-50`
- Early check: test that each option changes the output at every level. **[inference]**

**D7. A checkpoint that did not load, with a message saying it did** *(earlier scout report, confirmed in code)*
- Looked like: "loaded successfully".
- Was: with a bad path the restore function hands back the random starting weights. One evaluation of a nonexistent checkpoint finished without error and printed a row ready to paste into the ledger.
- Cost: of 367 result files that name a checkpoint, none records whether it loaded, so the notes say no historical number can be cleared on this point.
- Source: `mcts_trader/jax_agent/checkpoint_io.py:878-912`; `lore/handoff_2026-08-09_factory_run_30.md:39-43`; `lore/handoff_2026-08-11_adaptive-collapse-guard-class-planner.md:54-70`
- Early check: refuse if the weights are unchanged after loading. **[notes]**

**D8. The "correct answer" was the model's own answer**
- Looked like: learning from optimal actions.
- Was: the stored "optimal" action was the action the agent had just taken. The note says "no learning signal". In the same review: importance weights never applied, and a target network updated but never used.
- Source: `lore/notes_2026-01-31.md:62`, `:110-115`, `:187`, `:254-258`
- Early check: compare targets with the model's outputs. They must differ. **[inference]**

**D9. The encoder saw 64 copies of one row**
- Looked like: a 64-step picture of the past.
- Was: the latest row repeated 64 times, so no time information at all. A week later another encoder was found to flatten time away as well.
- Source: `lore/notes_2026-02-10.md:459-487`; `lore/notes_2026-02-17.md:9-18`
- Early check: look at the real input as an image. Shuffle the time axis and see whether the output changes. **[inference]**

**D10. "Frozen" weights that were not frozen**
- Looked like: a frozen encoder.
- Was: `optax.masked` skips the optimiser for masked weights but still passes the raw gradient through as an update. The spread of the encoder's output went from 4.2 to over 2600. The previous stage had the same mistake without symptoms.
- Source: `lore/notes_2026-04-03.md:32-50`
- Early check: after one step, the largest change in frozen weights must be exactly 0. **[notes]**

**D11. Knobs connected to nothing**
- Looked like: settings being tested.
- Was: at least five separate times a setting had no effect. `--levels` was overridden by saved state; new defaults were overridden by the old checkpoint's config; `--value-scale` was inert; `reward_scale` was read by no code; an entropy flag worked only on an unused path. The last two were caught before launch.
- Source: `lore/notes_2026-02-24.md:7-15`; `lore/notes_2026-04-13.md:140`; `LEDGER:85`; `lore/notes_2026-05-21.md:32-40`; `lore/validation_2026-05-26_ship_path.md:199-218`
- Early check: set the knob to an absurd value and confirm the run changes. **[inference]**

**D12. Columns full of zeros, and overwritten memories**
- Looked like: valid training batches.
- Was: up to 33 of 64 columns were empty in early periods. The guard checked the shape, which was always right, and not the content. Earlier, the replay memory had been serving overwritten entries after it wrapped around.
- Source: `lore/notes_2026-03-03.md:146-151`; `lore/NOTES_20251228.md:182-218`
- Early check: test content (share of zeros, variance per column), not shape. **[inference]**

**D13. One of eight code levels could never be reached**
- Looked like: a tokeniser with 8 levels per dimension.
- Was: an offset was computed and then thrown away, so 7 levels were reachable. The first test written for it was wrong too.
- Source: `lore/notes_2026-06-03.md:16-25`
- Early check: feed the full input range and list the codes reached. **[inference]**

**D14. A missing teacher gives a perfect loss of 0** *(earlier scout report; a hazard, not a proven event)*
- Looks like: distillation loss 0.
- Is: when no teacher data is found, the loader returns nothing with a warning and the masked average becomes 0. A report on a run using this loss recommended it as "engaging the model" while also saying the share of valid teacher data was not checked.
- I found no note saying that the share was in fact zero in that run.
- Source: `train_phase2.py` about `:1750-1787`; `mcts_trader/data/segment_pool.py:924-945`; `runs/740_bella_distill/result.md` (the `bella_valid_frac` remarks)
- Early check: stop if the valid share is below a limit. **[inference]**

### E. A quiet loss was the alarm (6 cases)

**E1. Loss 0 because everything hit the ceiling**
- Looked like: a perfect value loss.
- Was: the targets were scaled beyond the largest output bin, so every target became "maximum". Loss about 0, real error about 42. The same family returned in April, when the value head flipped between two saturated states with loss 0.000.
- Unnoticed: 229 epochs in the April run before it was stopped.
- Source: `lore/notes_2026-02-07.md:94-106`; `lore/notes_2026-04-05.md:11-27`; `lore/notes_2026-04-06.md:13-28`
- Early check: log the share of targets at the edge. **[inference]**

**E2. Loss 0 because the model predicted itself**
- Looked like: value loss 0.0 in the first epoch.
- Was: the target was the model's own prediction.
- Source: `lore/notes_2026-04-03.md:52-58`
- Early check: loss near 0 at the start is a bug until explained. **[inference]**

**E3. Six runs with the loss of a blind guess**
- Looked like: training, since helper losses were falling.
- Was: the main loss stood near 1.61, the loss of a uniform guess among 5 answers (ln 5). One setting, value weight 0, had been carried along in all of them. The note says the falling helper losses gave "false reassurance".
- Unnoticed: six consecutive runs.
- Last word: the fix moved all the mechanical numbers, but direction accuracy stayed put, so the diagnosis was only partly right.
- Source: `lore/notes_2026-04-19.md:30-46`; `lore/notes_2026-04-22.md:705-752`, `:782-798`
- Early check: draw the uniform-guess line on every loss chart. **[inference]**

**E4. A head that learned only the average**
- Looked like: a trained reward head.
- Was: its loss sat at the floor you get by predicting the overall distribution and ignoring the input. Its sibling head had an extra term preventing exactly this.
- Source: `lore/notes_2026-06-27.md:18-45`
- Early check: compare with a model that ignores its input. **[inference]**

**E5. The same answer for every input, and the test passed**
- Looked like: a passed smoke test.
- Was: the root value was 10.0 for all samples. Around it, targets had been loosened until they passed, from below 0.05 to below 2.0.
- The notes disagree on the explanation, see section 6.
- Source: `lore/notes_2026-03-29.md:168-196`, `:209-225`; `lore/notes_2026-04-01.md:127-131`, `:149-156`
- Early check: a smoke test must require that outputs vary with inputs. **[inference]**

**E6. A mask that flattened the targets**
- Looked like: normal startup, with a logged limit-order share of 0.
- Was: forbidden options were set to minus one billion before the average was subtracted. That wiped out all differences, so the targets became uniform. A trade rate of 0.667 was the visible clue, but the smoke test did not print it.
- Source: `lore/notes_2026-05-23.md:21-44`
- Early check: print the entropy of the targets. **[inference]**

### F. The wrong cause was blamed (9 cases)

**F1. The "final piece", several times**
- Looked like: a solved training plateau.
- Was: within about a week the notes name an identical-row encoder ("final boss"), 17x repetition ("the plateau root cause"), and warmup ("the final piece"). The next day training plateaued at 52.5 %. The bugs were real. None of them was the whole cause.
- Source: `lore/notes_2026-02-10.md:459`; `lore/notes_2026-02-16.md:154-156`, `:268-293`; `lore/notes_2026-02-17.md:98-123`
- Early check: say "fixed a bug" until the symptom has stayed away for a full run. **[inference]**

**F2. "The encoder is the bottleneck"**
- Looked like: a cause found by elimination. Five fixes each improved their own metric while the ceiling stayed, so the encoder was blamed with high confidence.
- Was: a new encoder gave a definitive negative. Three encoders of very different quality all stopped within 0.007 of each other, and the note concludes "the ceiling is not encoder quality".
- Not the last word on the wider question: a test with the answer given as input peaked at 87 %, which was read as roughly half a limit of the architecture and half missing information. On 5 May the "architecture bottleneck" was called confirmed.
- Source: `lore/notes_2026-04-19.md:268-322`; `lore/notes_2026-04-22.md:233-257`; `lore/notes_2026-04-24.md:204-227`; `lore/notes_2026-05-05.md:30-45`
- Early check: give the model the answer as input and see how high it can go. This separates "cannot learn" from "nothing to learn". **[notes]**

**F3. Three reviewers agreed on the wrong bug**
- Looked like: model size accidentally halved, confirmed three times.
- Was: a real change, but with no effect (+0.27 points). The cause was training on the model's own history with targets from the oracle's history. The outcome changed from about 3 % to 45.4 % when that was switched off.
- Found: a small three-way test, A/B/C.
- Source: `lore/notes_2026-02-23.md:64-108`, `:198-215`
- Early check: agreement between reviewers is not an experiment. **[inference]**

**F4. Why does the model stop acting?**
- Looked like, in order: fees punish exploration; the simulator bankrupts anyone who buys broadly; a cash limit; a feedback loop in training.
- Was: the simulator bug was real, but fixing it did not help. The cash limit was "a co-occurring defect, not the cause". Blocking the collapse worked mechanically and made losses 4.8 times larger (-13.8 % against -2.9 %). Doing nothing was the better behaviour given what the model knew. The ledger's words are "adaptive, not pathological".
- A later correction withdraws two side claims of that row and says the wider reading overreached.
- Source: `LEDGER:55`, `:62`, `:69`, `:102-104`, `:115-125`; `lore/handoff_2026-08-11_adaptive-collapse-guard-class-planner.md:14-45`
- Early check: before curing a behaviour, force the opposite and see if the goal improves. **[inference]**

**F5. Hardware and disk trouble**
- Looked like: bad memory, then a bad processor; in another case two different disk culprits.
- Was: the disk stalls came from the drive's own health check. For the crashes, the July note ends at memory modules in the wrong slots plus firmware settings that had silently gone back. 18 clean stress tests did not reproduce it, and the error recorder had recorded nothing since it was installed in June.
- Source: `lore/notes_2026-07-06.md:11-55`; `lore/notes_2026-08-31.md:5-16`
- Early check: test that the recorder records. **[inference]**

**F6. Runs that froze**
- Looked like: one model part was "implicated", because only its runs froze.
- Was: that did not reproduce. Next came "definitive evidence" for too many processes at once. Later freezes happened with one or two processes, and July traced a freeze to the framework after saving a checkpoint, with a third theory refuted.
- Source: `lore/notes_2026-05-12.md:189-193`, `:253-302`, `:500-515`; `lore/notes_2026-06-19.md:73-83`; `lore/notes_2026-07-12.md:3-27`
- Early check: repeat the "innocent" setup as often as the guilty one. **[inference]**

**F7. "Search is adding real value"**
- Looked like: the model with search lost far less.
- Was: five days later three audits called the search "functionally broken". In July, on fixed weights, search alone turned +0.839 into -6.92, because its value estimates barely distinguished the actions. It reached +8.02 only when allowed to look at the true future.
- Source: `lore/notes_2026-04-08.md:51`; `lore/notes_2026-04-13.md:59-100`; `LEDGER:77`, `:80`, `:87`
- Early check: same weights, part on and part off. **[notes]**

**F8. "Better classifiers trade worse"**
- Looked like: a law, repeated for weeks, after accuracy rose 3.29 pp and return fell 6.98 pp.
- Was: a July correction says it was largely an artifact of the wrong test in C1. It asks for care rather than deleting the idea.
- Source: `lore/notes_2026-05-13.md:401-432`; `lore/notes_2026-05-15.md:74-93`; `lore/notes_2026-07-05.md:112-118`, `:145-147`
- Early check: re-measure a surprising pattern with a second tool before naming it. **[inference]**

**F9. A setting blamed for damage done by order of operations**
- Looked like: a larger reward scale hurts.
- Was: values were clipped before they were normalised, so changing the scale also changed how much was cut off. The sweep mixed two effects.
- Source: `lore/notes_2026-05-22.md:19`, `:80-107`
- Early check: log the clipped share for every setting in a sweep. **[inference]**

### G. Luck, few examples, best of many (8 cases)

**G1. "First genuinely positive signal"**
- Looked like: +3.87 % alpha and better than random in 6 of 6 periods, called a "qualitative inflection".
- Was: the same configuration, run again, gave -1.99 %. A sister configuration run with five seeds spread from -4.38 to +7.82.
- Source: `lore/notes_2026-04-22.md:848-880`; `lore/notes_2026-05-12.md:539-558`; `lore/notes_2026-05-13.md:253-284`
- Early check: run the identical configuration twice before celebrating. **[inference]**

**G2. A theory built on four single runs**
- Looked like: removing two parts gives the best model (+7.06 %). Then one of the parts is "load-bearing" (+8.24 pp). Then the parts "interact negatively".
- Was: noise. A repeat of the first gave -4.99 %. After five seeds the rule became: gaps of up to 5 pp from one seed are not signal.
- Source: `lore/notes_2026-04-24.md:51-75`; `lore/notes_2026-05-12.md:388-434`, `:539-558`; `lore/notes_2026-05-13.md:253-284`, `:376`
- Early check: measure run-to-run noise first. A band of about 5 to 6 pp was already written in `lore/notes_2026-05-05.md:34`. **[notes]**

**G3. A mechanism explained for an effect that was not there**
- Looked like: +3.38 pp, "first credible candidate", with an explanation of why it works.
- Was: +0.20 pp over five seeds. It was the same loss as in D4.
- Source: `lore/notes_2026-05-15.md:53-72`; `lore/notes_2026-05-16.md:44-81`
- Early check: no mechanism paragraph before the paired seeds are in. **[inference]**

**G4. Five of five positive, against the wrong baseline**
- Looked like: "strongest signal of the campaign", 5/5 seeds positive, +2.23 pp.
- Was: each seed had been compared with a stand-in baseline. Against its own partner: +0.72 pp and 2 of 5 positive.
- Source: `lore/notes_2026-05-17.md:102-137`; `lore/notes_2026-05-19.md:35-106`
- Early check: run the baseline with the same seeds in the same batch. **[notes]**

**G5. The first success on unseen data**
- Looked like: +0.898 out of sample, then both of two quarters positive.
- Was: withdrawn on 3 August when it did not reproduce under corrected rules. The first explanation (contamination) was withdrawn two days later. A wider test with 5 periods and 3 seeds found 1 of 5 periods positive: no edge.
- Source: `LEDGER:89-90`, `:97-98`, `:105`
- Early check: decide the number of periods in advance. Two is not enough. **[inference]**

**G6. The best cell of seven**
- Looked like: a winner at +0.635.
- Was: not confirmed out of sample. A similar early "first positive learning signal" was 1 of 5 windows and faded to weak and mixed.
- Source: `LEDGER:91`, `:93`; `LEDGER:67-68`, `:71`
- Early check: confirm the winner on untouched data, and report how many were tried. **[inference]**

**G7. Six events that looked like many**
- Looked like: a GO, with a score of +9.26 in one cell.
- Was: many simultaneous signals from one market move had been counted separately. The cell rested on 6 events. On held-out data 0 of 48 passed, and the best one turned to -4.08.
- Source: `lore/notes_2026-06-26.md:137-163`
- Early check: count independent events. **[notes]**

**G8. "Safe delay" revised twice**
- Looked like: tokens are final immediately, checked on "20 assets".
- Was: 15 of the 20 produced no data. With real coverage the safe delay became 1 step, then 3 on the final version (worst case 6).
- Source: `lore/notes_2026-06-06.md:527-534`, `:571-577`; `lore/notes_2026-06-12.md:51-72`
- Early check: print the effective sample count, and re-test on the exact version that ships. **[notes]**

### H. A control or gate that could not do its job (7 cases)

**H1. A transfer test stuck at the top**
- Looked like: four different token designs all failed to beat the control, nearly closing a research direction.
- Was: real and control both scored about 0.9996. The test had no room to show a difference. A second control had been written but was never called.
- Last word: with a repaired test several designs transferred. In later training runs, though, real tokens still did no better than shuffled ones (`lore/notes_2026-06-18.md:25-62`; `lore/notes_2026-06-19.md:26-71`).
- Source: `lore/notes_2026-06-06.md:5-65`, `:126-144`
- Early check: plant a known signal and see if the test finds it. **[notes]**

**H2. A shuffled control that differed in more than order**
- Looked like: a fair comparison.
- Was: shuffling also changed how varied the data was, and that kept a wrong "no effect" verdict alive.
- Source: `lore/notes_2026-06-06.md:176-200`
- Early check: compare basic statistics of real and control. **[inference]**

**H3. A placebo that was the medicine**
- Looked like: relabelled tokens as a meaningless control.
- Was: a consistent relabelling holds the same information, and a fresh embedding table simply learns the new names. Agreement was 1.0. It was replaced by a time shift (0.0186, chance 0.0198).
- Found: by auditing the control before the run.
- Source: `lore/notes_2026-06-12.md:100-142`
- Early check: measure how much of the real signal can be recovered from the control. **[notes]**

**H4. Gates that passed or failed by construction**
- Looked like: PASS.
- Was: in one, the true effect was about 1.6e-10, so the bar sank to zero. In another, the search result was bit-identical (+8.0236) for three checkpoints because it used nothing learned. In a third, the disqualifying conditions could never happen.
- Source: `LEDGER:70`, `LEDGER:94`; `lore/handoff_2026-07-14_d13-wall-postmortem-running-planner.md:35-47`; `lore/notes_2026-09-28.md:151-156`
- Early check: write down which observation would make the gate fail. **[notes]**

**H5. Beating an opponent who always loses**
- Looked like: "beats random 6/6".
- Was: the random player lost about 66 % in every period, mostly by acting so often *(my inference)*. All variants beat it 6/6, including one at -4.99 % alpha.
- Source: `lore/notes_2026-05-12.md:341-349`, `:393-397`
- Early check: add a do-nothing baseline and a random one with the same activity. **[inference]**

**H6. The fallback rule that was not one**
- Looked like: a simple rule that could be used if learning failed.
- Was: its edge existed only in 2021 to 2023, and its reference score was flattered by testing only on items that survived (+0.97 became +0.56). The claim was struck.
- Source: `LEDGER:109`; `lore/notes_2026-08-19.md:7-18`
- Early check: test the baseline as strictly as the model. **[inference]**

**H7. A placebo containing copies of the real thing**
- Looked like: a stop signal.
- Was: the placebo set held exact copies of the real statistic, and the stop fired on an unregistered setting, so the verdict became inconclusive. The next placebo silently dropped 2124 of 7360 events.
- Last word: the third version survived its placebo, but was later judged underpowered, with costs in the way.
- Source: `LEDGER:126-128`; `lore/handoff_2026-09-28_factory_run_57.md:17-49`
- Early check: assert no overlap and equal counts. **[inference]**

### I. The teacher was wrong, misaligned or not learnable (5 cases)

**I1. The teacher's column 7 was not the student's column 7**
- Looked like: distillation, working.
- Was: teacher and student ordered the items differently, so each student column learned from another item's teacher. No error appeared.
- Found: precomputing took 70 minutes instead of a predicted 35 hours, and someone asked why.
- Source: `lore/notes_2026-05-13.md:539-575`
- Early check: store names with the vectors and join by name. **[inference]**

**I2. A stronger teacher made a worse student** *(earlier scout report, confirmed)*
- Looked like: an easy win, a teacher scoring +8.118.
- Was: its students reached +0.6923, against +0.9914 with the ordinary teacher. 0 of 3 seeds improved.
- The strong teacher used true future information (`LEDGER:87`). That the student could not see what the teacher saw is a likely reason, but *my inference*.
- Source: `LEDGER:95-96`
- Early check: judge a teacher by its student. **[inference]**

**I3. Labels close to random**
- Looked like: a denser, richer teacher.
- Was: near-random labels. The loss stayed at the uniform-guess level.
- Source: `lore/notes_2026-04-24.md:23-47`
- Early check: first train a tiny model on a handful of examples, then measure whether labels can be predicted at all. **[inference]**

**I4. A target describing the past**
- Looked like: teaching the model to value the future.
- Was: the target was profit so far, not profit still to come.
- Source: `lore/notes_2026-02-07.md:78-92`
- Early check: work through one short example by hand. **[inference]**

**I5. A yardstick became the teacher**
- Looked like: a natural target.
- Was: the perfect-hindsight path was meant as an upper limit for comparison, and gradually became what the model was trained on. A clean experiment decided on 27 June had still not been run on 5 July.
- Source: `lore/notes_2026-07-05.md:54-86`
- Early check: write "measure only" or "train on" beside each data source. **[inference]**

### J. The record itself was wrong (5 cases)

**J1. A PASS that outlived its retraction**
- Looked like: +5.08, the only strategy to pass a gate.
- Was: the yearly scaling treated overlapping measurements as independent. The next idea, "headroom found", was also an artifact: the model lost less to fees because it traded less than the simple linear rule, not because it predicted better (15.43 against 24.43 before costs). According to the August audit, the retraction stayed in the notes and never reached the source record (a July note says it did, see section 6). A corrected test in August: 0 of 576 cells passed.
- Source: `lore/notes_2026-06-22.md:104-127`; `lore/notes_2026-06-23.md:7-18`, `:64-95`; `lore/notes_2026-06-25.md:7-50`; `LEDGER:111`; `lore/notes_2026-08-19.md:7-18`
- Early check: correct the original file the same day. **[notes]**

**J2. The good old models that never were**
- Looked like: remembered early successes (1753 %, 526 %, 50,000 %) worth returning to.
- Was: all came from leaks or hidden borrowing.
- Source: `lore/notes_2026-06-26.md:23-36`; `lore/notes_2026-02-01.md:359-406`
- Early check: a remembered number needs a link to its last correction. **[inference]**

**J3. Numbers copied wrong, even backwards**
- Looked like: a specification citing earlier results.
- Was: one result was quoted the wrong way round, a formula reproduced none of its own numbers, and "40 to 50 %" measured 73.1 %. In May, one average appeared as 4.02 in the file and 3.61 everywhere else.
- Source: `LEDGER:48-50`; `lore/notes_2026-07-05.md:105-107`; `lore/notes_2026-09-06.md:44-73`
- Early check: generate cited numbers by script. One audit asked whether each file is the exact output of the command it names. 5 of 7 failed (`lore/notes_2026-08-19.md:139-151`). **[notes]**

**J4. A temporary rule that became a law**
- Looked like: "never use the workstation's GPU".
- Was: an overcorrection. The crashes behind the rule had come from jobs without memory limits, so the rule became "always set limits".
- Source: `lore/notes_2026-07-05.md:12-23`
- Early check: write the reason beside the rule. **[inference]**

**J5. "Nobody wrote it down" read as "worthless"**
- Looked like: 27 of 28 checkpoints safe to delete.
- Was: a missing score had been treated as a bad score. A related claim, that old profits were "fabricated", was withdrawn after its own numbers contradicted it.
- Source: `lore/handoff_2026-08-07_instrument-disagreement-subtractive-search-planner.md:28-68`; `lore/handoff_2026-08-05_operator-rulings-rerun-doctrine-planner.md:31-34`, `:50-55`
- Early check: keep "unknown" as its own value. **[inference]**

### K. Guards watching the wrong thing (6 cases)

**K1. `pinned: true`, and still wrong**
- Looked like: a verified item list.
- Was: 6 of 8 slots were wrong while the flag said true. The flag recorded an intention, not a check. In August another guard compared with outdated pins and rejected all 864 cells. At least that one failed loudly.
- Source: `lore/handoff_2026-08-08_factory_run_29.md:18-45`; `lore/notes_2026-08-19.md:239-258`; `lore/notes_2026-08-24.md:7-15`
- Early check: a guard must read the object after loading, and be tested with a planted mistake. **[notes]**

**K2. Small smoke tests that said nothing about the full run**
- Looked like: green.
- Was: the smoke used a small window, and the full run ran out of memory, twice. Another time six import tests passed while the real path failed after about 80 seconds.
- Source: `lore/notes_2026-05-17.md:24-51`; `lore/notes_2026-05-18.md:117-151`, `:240-243`; `lore/notes_2026-05-23.md:134-142`
- Early check: smoke at full shape with few steps. **[notes]**

**K3. A chain that only stopped on crashes**
- Looked like: an automated sequence with a gate.
- Was: a check missed its target, but nothing crashed, so the next stage ran and produced a number that had to be discarded. Elsewhere, an automatic follow-up never started at all.
- Source: `LEDGER:86`; `lore/notes_2026-05-17.md:210-221`
- Early check: a missed gate must return an error code. **[inference]**

**K4. Protection that did not protect**
- Looked like: important files marked to be kept.
- Was: a protected checkpoint was deleted because the live process used an old list, while the offline tool said "keeping". In March, milestone checkpoints were never saved, because the save step and the milestone step never coincided.
- Source: `lore/notes_2026-08-24.md:47-51`; `lore/notes_2026-03-15.md:171-173`
- Early check: list what is on disk after the first cleanup. **[inference]**

**K5. Watchers that were not watching**
- Looked like: quiet, so all is well.
- Was: a disk health check had failed 11,793 times in a row since 10 June, and was noticed at the end of August (it was also what stalled the disk, see F5). Another watcher matched its own command line, so it never saw the job finish, and about 4.5 hours went idle.
- Source: `lore/notes_2026-08-31.md:5-16`; `lore/handoff_2026-09-28_factory_run_57.md:79-80`
- Early check: a watcher reports its last success, not only failures. **[inference]**

**K6. Copies that were faithful to the wrong thing**
- Looked like: verified backups and a healthy repository.
- Was: a database was already damaged before it was copied, which the compress-and-copy routine could not notice (about 3.5 months of writes lost). The repository could not be cloned for about 6 months, because deployment copied the working folder. A restore silently replaced newer, repaired files with old ones.
- Source: `lore/notes_2026-05-12.md:105-115`; `lore/notes_2026-07-06.md:72-75`; `lore/notes_2026-08-25.md:99-104`
- Early check: open and use the copy. Now and then, start from a fresh clone. **[inference]**

---

## 3. What is most likely to come back in the new project

All of this section is my inference. It joins the cases above with the plan in `ideas/06-ladder.md`.

| Risk | Form it would take here | First test |
|---|---|---|
| **Near-identical answers** (B1, B2, E4) | "ball left" and "ball right" may have almost the same embedding. Predicting the middle then gives an excellent cosine score with no idea of left or right. | Ask for the right answer among close wrong ones: opposite direction, other object. Print the score of the average vector. |
| **Quiet collapse** (E1, E2, B6) | JEPA learns from its own vectors, so a low loss can mean all vectors became the same. | Log the spread and rank of the vectors, and compare matched with mismatched pairs. |
| **Answer in the card** (A1, A2, A4) | Recipe fields, file order, card id, drawing position or caption reveal the answer. The LLM may also write training cards near mistakes that are almost test cards. | An untrained model scores at chance. A question-only and a picture-only model must fail where both are needed. Split by recipe, not by card, and check new cards against test recipes. |
| **Thinking steps that do nothing** (D2, D4, D11, H4) | 1, 2 and 4 steps give the same result, or more steps help only because of extra parameters or training. | Compare the vectors after each step. Swap step counts on the same weights. |
| **"Frozen" teacher or encoder** (D10) | The same JAX library is likely, and so is the same `optax.masked` trap. | Change after one step is exactly 0. |
| **Mixed-up or missing embeddings** (I1, D14) | Precomputed LLM vectors in another order than the cards, or a missing file turned into loss 0. | Key by card text or hash. Check ten pairs. Stop on a missing vector. |
| **Fooled scorer** (B3, C1, H5) | A classifier that scores generated pictures learns the generator's habits, or always says "ball". | Test the scorer on blank, wrong and swapped pictures. Use a rule-based check wherever the recipe allows it. |
| **Too few different cards** (D3, G8, D6) | Thousands of cards, a few dozen ideas. Some options used only on some levels. | Count unique recipes, relations and object-position pairs per level. |
| **Same-place test stuck at the top** (H1, H3) | Picture and word look close, but so does every other pair. | Always show matched, mismatched and shuffled pairs together. |
| **Best of many small runs** (G1, G2, G6) | Tiny models make it cheap to run 50 seeds or settings at once and to look at the winner. | Fix the rule first. Report the median and all seeds. |
| **Easy synthetic world** (D6, C2) | Perfect on generated cards, chance on a photo or a freely worded question. | Keep a small handmade set outside the generator. |
| **Checkpoint that did not load** (D7, C5) | A mouth or predictor test with random or partly loaded weights. | Reproduce one saved output after every load. |

The one to do first is the embedding distance check. It is already named in the plan and it decides whether the main score means anything.

---

## 4. Habits that worked

| Habit | Evidence |
|---|---|
| **Untrained model as an alarm.** It should score zero or chance. | Found the January leaks and confirmed the repair at -0.02 %: `lore/notes_2026-01-30.md:211-225` |
| **Remove the suspect input and watch.** | 98.5 to 50 % at once: `lore/notes_2026-02-21.md:274-284` |
| **Small A/B/C test instead of a vote.** | Overruled three agreeing reviewers in 13 epochs: `lore/notes_2026-02-23.md:198-215` |
| **Cheat test.** Give the answer as input to find the ceiling. | Peaked at 87 %, which put a number on the model's own limit: `lore/notes_2026-04-24.md:142-227` |
| **Paired seeds.** Five seeds, same batch, each with its own baseline. | Took down G1 to G4: `lore/notes_2026-05-13.md:253-284`, `:376`; `lore/notes_2026-05-19.md:93-103` |
| **Bars written before the run.** | A 40-epoch check cost 9 GPU-minutes and saved about 24 GPU-hours: `LEDGER:102`. A +0.12 pp result against a +3 pp bar was simply declined: `lore/notes_2026-06-19.md:47-51` |
| **Plant a known signal** to test the test. | Showed the transfer test was dead and overturned a wrong closure: `lore/notes_2026-06-06.md:82-87`, `:161-167` |
| **Audit the control before the run.** | H3 never cost a run: `lore/notes_2026-06-12.md:100-142` |
| **Untouched data for the winner.** | 0 of 48 survived: `lore/notes_2026-06-26.md:137-163` |
| **Same weights, one part swapped.** | Located the damage in search: `LEDGER:77-87` |
| **Two tools on the same weights.** | Exposed the wrong item list: `LEDGER:100-101` |
| **Calibrate probes on a fresh, untrained model.** | The ledger calls it load-bearing: `LEDGER:72` |
| **Smoke test with hard numeric checks.** | Caught a dead knob and the +939 money bug before launch: `lore/notes_2026-06-22.md:32-50`. 75 seconds exposed 3,538+ rejected messages before a 7-day recording: `lore/notes_2026-08-25.md:71-93` |
| **Full-shape smoke.** | Adopted after two out-of-memory failures: `lore/notes_2026-05-18.md:240-243` |
| **Plant damage to test a checker.** | One changed byte, to prove the comparison sees it: `lore/notes_2026-11-08.md:34-38` |
| **Independent hunt, then cross-check.** | Found E6: `lore/notes_2026-05-23.md:21-44`. Reviewers need checking too: 9 of 15 findings in one round were false: `lore/notes_2026-02-17.md:386` |
| **Dated corrections in the original file.** | Adopted after stale verdicts were found: `lore/notes_2026-07-05.md:119-121`. The ledger's own corrections: `LEDGER:115-125` |
| **"Unresolved" as an allowed verdict.** | `LEDGER:45-50`, `:100-101` |

---

## 5. Beliefs that were repeated and later reversed

- **"The encoder is the bottleneck."** F2. Reversed within days, then partly returned as an architecture claim.
- **"Better classifiers trade worse."** F8. Largely the wrong test.
- **"New best" or "first positive signal."** G1 to G6. None survived more seeds or more periods.
- **"The model stops acting because something is broken."** F4. Mostly a sensible reaction to having no edge.
- **"The early models were promising."** J2.
- **"The simple rule is our fallback."** H6.
- **"Never use the workstation GPU."** J4.

## 6. Where the notes disagree

| Topic | One note | Another |
|---|---|---|
| Chance level | 50 % (`lore/notes_2026-02-22.md:33-39`) | 33.3 % (`lore/notes_2026-03-03.md:90`). Probably two different metrics *(my inference)* |
| Value head, December | "calibration excellent" (`lore/NOTES_20251228.md:325`) | "not actual learning" (`lore/2026-01-04_information_loss_audit.md:17-21`) |
| Root value of 10 for all samples | a problem (`lore/notes_2026-03-29.md:209-225`) | expected for random-noise input (`lore/notes_2026-04-01.md:149-156`) |
| "Velocity" loss | identical to the old loss (`lore/notes_2026-04-22.md:650-665`) | a credible mechanism (`lore/notes_2026-05-15.md:53-72`). It could still act as extra weight on the old loss *(my inference)* |
| One extreme seed | normal seed noise (`lore/notes_2026-05-19.md:77-80`) | artifact of the wrong test (`lore/notes_2026-05-20.md:20`) |
| Frozen runs | contention, "definitive" (`lore/notes_2026-05-12.md:500-515`) | also with one process (`lore/notes_2026-06-19.md:73-83`) |
| March crash | hardware error, not memory (`lore/notes_2026-03-15.md:7-14`) | the same note then finds an out-of-memory "root cause" (`:16-18`) |
| Was the +5.08 PASS corrected at its source? | yes, appended to the result file (`lore/notes_2026-07-05.md:112-113`) | no, only in the notes (`lore/notes_2026-08-19.md:10-12`). I did not open the result file |
| One five-seed average | 4.02 | 3.61 (`lore/notes_2026-07-05.md:105-107`) |
| Token design L4 | file says FAIL (`runs/796_token_v2/L4_RESULT.md`) | notes call the repaired variant strong (`lore/notes_2026-06-06.md:341-347`). Different variants and tests, so not a clean conflict |

---

## 7. Coverage

**How I chose.** I read the ledger whole. I listed `lore/` once, counted failure words per file ("turned out", "root cause", "leak", "artifact" and so on), and read the files with the most hits, those named in the ledger, and those needed to follow an experiment to its last mention. No case rests on a search hit alone. Before writing, I re-checked a sample of the quoted lines against the files.

**Read in full**
- `experiments/LEDGER.md`
- `lore/NOTES_20251228.md`, `lore/2026-01-04_information_loss_audit.md`
- `lore/notes_2026-MM-DD.md` for these dates:
  - January: 15, 29, 30, 31
  - February: 01, 07, 10, 16, 17, 21, 22, 23, 24*
  - March: 03*, 15*, 29
  - April: 01, 03, 04*, 05*, 06*, 08*, 12*, 13, 19, 22, 24
  - May: 05, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 26
  - June: 03, 06, 12, 17, 18, 19, 22, 23, 25, 26, 27, 28
  - July: 05, 06, 12
  - August: 19, 24, 25, 31
  - September: 06, 28
  - November: 08
- Seven handoffs in `lore/`: 2026-07-14 (d13 wall post-mortem), 2026-08-05 (operator rulings), 2026-08-07 (instrument disagreement), 2026-08-08 (factory run 29), 2026-08-09 (factory run 30), 2026-08-11 (adaptive collapse), 2026-09-28 (factory run 57)

\* Very long lines were cut at 900 characters, so ends of some lines were not seen.

**Read in part**
- `lore/validation_2026-05-26_ship_path.md`, lines 190-259
- `tasks/DECISIONS.md`, start of lines 11-15
- `runs/749_titans_mag/result.md`, `runs/796_token_v2/L4_RESULT.md`, `runs/740_bella_distill/result.md`, first 3,000 to 5,000 characters
- Code, only around the cited lines: `checkpoint_io.py`, `segment_pool.py`, `train_phase2.py`

**Searched only**
- All other text files in `lore/`, including later notes such as 2026-05-29, 06-01, 06-02, 07-09, 07-14, 07-22, 07-24, 08-02, 08-29, 08-30, 09-01, 09-02, 09-05, and the remaining handoffs
- The rest of `tasks/DECISIONS.md`

**Not opened**
- `experiments/*/SPEC.md`, every other `runs/*/result.md`, individual task files, patches and test files in `lore/`, `docs/`
- By instruction: `.env`, the real-trade config, databases, model weights, raw logs

**Limits**
- The handoffs from June to September are the largest gap. More guard and tooling cases (kind K) probably sit there.
- The case counts show what was written down and what I read, not true rates.
- I recomputed no number. A case marked as settled means "last word I found".
