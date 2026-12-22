# What the video claims, checked against the arXiv records

Video: [JEPA Is this the End of LLMs?](https://www.youtube.com/watch?v=Kk25mhGvTsU), Kai, published 21 Dec 2026, 22:37.
The transcript is not in this repo (it is the video author's work). Each row: what the video says, and whether the arXiv metadata on disk agrees.
"Agrees" here means the abstract or the paper's stated setup matches. **No PDF was read**, only abstracts and the transcript.

| Video says | Source | Status |
|---|---|---|
| The "completely solved JEPA" post (13 Dec 2026) has no paper, code or weights | X post; `jepasolved.com` | Not checkable from arXiv. No arXiv paper by that author dated after 16 Nov 2026 is in the records |
| SADL takes collapse from 5/10 seeds to 0/10, on ViT-Tiny and ViT-Small | `2611.21596` | Agrees: SADL, Nov 2026, same first author (Junhan Sun) |
| The rumoured "18M" model matches INTACT's 18.03M backbone | `2607.26056` | Abstract does not state the parameter count. **Unverified** from metadata |
| INTACT: 95.61% average over PushT, Cube, Reacher, TwoRoom; 96.58% with a light check over 384 candidates; 60% on unseen real robot scenes; planner ~300x faster than search | `2607.26056` | Numbers are not in the abstract. **Unverified** from metadata |
| INTACT picks a move in 15-16 ms on an 8 GB RTX 5060 | video's own measurement | Not a paper claim. Would need the code to check |
| LeWorldModel: 15M parameters, end-to-end from pixels, loss knobs 6 -> 1, one GPU, under a second per plan | `2603.19312` | "6 to 1" agrees (abstract). Parameter count and timings **unverified** from metadata |
| A reproduction moved LeWorldModel from 84% to 8% by changing only the goal rule; batch norm made validation loss look up to 300x higher | Joy J. Singh, Aug 2026 | **Not found on arXiv.** Probably a blog or repo; the description links a YouTube video (`youtu.be/3P1VIw47tgQ` etc.) |
| V-JEPA 2: 1M+ hours of video; 77.3 on Something-Something v2; robot arm 65-80% on unseen labs with 3 photos; 16 s a move on one RTX 4090; sizes 300M/600M/1B, 2.1 adds 80M and 2B | `2506.09985` | "over 1 million hours" and "77.3" agree (abstract). Sizes, 65-80%, 16 s **unverified** from metadata |
| 360-JEPA: 85,000 panoramas, 1,478 s per pass on one RTX PRO 6000, peak ~10 GB; segmentation 19.72 -> 46.78, depth +11 points, helped 15 of 16 models | `2612.22573` | Objective and "unlabeled panoramas" agree (abstract). Numbers **unverified** from metadata |
| LeJEPA / SIGReg: ~50 lines, one knob, tested on 60+ architectures, ViT-T 79% | `2511.08544` | SIGReg and isotropic Gaussian agree (abstract). Numbers **unverified** from metadata |
| Chen (Lean 4): JEPA and LeJEPA can fail at every global optimum; a process where the input gives 99% and every optimum gives 1% | `2612.26987` | Agrees (abstract: "input permits 99% accuracy, while every globally optimal code permits only 1%") |
| LeCun and Balestriero, 29 Oct: a 109M text JEPA lines up with two image models better than any LM up to 72B | `2610.39302` | Paper exists and date agrees. The 109M / 72B detail **unverified** from metadata |
| First video JEPA scaling study: extra compute should mostly go to bigger models | `2612.06223` | 5.5M-1.01B encoders, ~170,000 hours of video agree (abstract). The "bigger models" conclusion **unverified** |
| An unofficial 15M rebuild scores 46.7% on LIBERO vs OpenVLA-OFT 97.1%, and 0% with two identical blocks | `github.com/vanwayplus/open_solved_jepa` | Not a paper. Not checked |
| ~440 arXiv papers with JEPA in the title since 2022, 370 this year | Turing Post count | The 20 searches here found 165 on-topic cs/stat hits. Same order of magnitude; not independently counted |
| AMI Labs raised $1.03B in March at a $3.5B valuation, NVIDIA on the cap table | TechCrunch, 9 Mar 2026 | Not checked (news, not a paper) |

## What this means for the project

- The two things you can run at home (SADL, LeWorldModel) are real papers with real abstracts. The headline numbers are the
  authors' own and mostly from one team on four simulated tasks.
- The reproduction that moved a result 76 points by changing the goal rule is the most important item and it is **not in the
  arXiv records**. Find it before trusting any percentage, including anything measured here.

## Open items

- [ ] Find the Singh reproduction (blog / repo / the linked video) and record its exact goal rule.
- [ ] Read the PDFs of `2611.21596` and `2607.26056` to confirm the 18.03M and the timing tables.
- [ ] Find OpenVLA-OFT's arXiv id by title (it is the baseline named in the video).
