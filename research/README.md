# Reading list

69 papers from arXiv, grouped by the question they answer. Metadata comes from the arXiv API on 2026-12-21, 2026-12-26 and 2026-12-29. Available abstracts are in `papers.json`. 16 pinned versions have a linked reading note, which states what was covered. The other 53 are metadata only - not read. `status` in the JSON says which is which.

The 9 sources of the video are marked 'Dec-2026 story'. `search/arxiv_candidates_2026-12-21.json` holds the wider 165 hits from 20 keyword searches (JEPA, world model, latent dynamics, language-conditioned, distillation, platonic), uncurated.

[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) is a research post. See the [construction and transfer note](../notes/papers/weight-space-and-transfer.md).

## Control and transfer

| arXiv | date | title | why here |
|---|---|---|---|
| [2312.00752](https://arxiv.org/abs/2312.00752v2) | 2023-12-01 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | Does a frozen selective recurrence retain a requested binding among distractors? ([reading note](../notes/papers/mamba-trajectory.md)) |
| [2404.03646](https://arxiv.org/abs/2404.03646v2) | 2024-04-04 | Locating and Editing Factual Associations in Mamba | Can interventions distinguish restoring an answer from restoring the operation? ([reading note](../notes/papers/mamba-trajectory.md)) |
| [2405.21060](https://arxiv.org/abs/2405.21060v1) | 2024-05-31 | Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Spac | Which structured state transitions admit equivalent recurrent and matrix evaluations? ([reading note](../notes/papers/mamba-trajectory.md)) |
| [2605.23315](https://arxiv.org/abs/2605.23315v1) | 2026-05-22 | Convergence Without Understanding: When Language Models Agree on Representations but Disagree on | Can similar representations conceal divergent reasoning? ([reading note](../notes/papers/answer-containment.md)) |
| [2606.03280](https://arxiv.org/abs/2606.03280v3) | 2026-06-02 | Auditing Answer Containment under Cross-Model Activation Replacement: A Pythia Case Study | How much answer information is already in a transplanted state? ([reading note](../notes/papers/answer-containment.md)) |
| [2608.09521](https://arxiv.org/abs/2608.09521v1) | 2026-08-10 | One Adapter Pair per Model: A Universal Activation Interface for Language Models | Which recipients can use a shared activation interface after compatibility screening? ([reading note](../notes/papers/knot-extraction.md)) |
| [2612.33762](https://arxiv.org/abs/2612.33762v1) | 2026-12-21 | Plato's Key: The Shared Geometry of Language Models | Does a mapped entity state retain what the receiving model needs to act? ([reading note](../notes/papers/weight-space-and-transfer.md)) |
## Dec-2026 story

| arXiv | date | title | why here |
|---|---|---|---|
| [2607.26056](https://arxiv.org/abs/2607.26056v2) | 2026-07-28 | INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models | INTACT pairs predictive training with local and goal action supervision. Which signal teaches choice? ([reading note](../notes/papers/intact-control.md)) |
| [2611.21596](https://arxiv.org/abs/2611.21596v2) | 2026-11-16 | SADL: On the Demand-Supply Geometry of Representation Collapse | SADL: collapse 5/10 seeds -> 0/10 on ViT-Tiny/Small, from the author of the viral post; code at github.com/zju3dv/SADL ([reading note](../notes/papers/rollout-failures.md)) |
| [2612.06223](https://arxiv.org/abs/2612.06223v2) | 2026-12-03 | Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Lear | LeVJEPA scaling laws: 5.5M-1.01B encoders; where extra compute should go (bigger models, not a short-Nvidia story) |
| [2612.22573](https://arxiv.org/abs/2612.22573v2) | 2026-12-14 | 360°-JEPA: Latent Prediction Is All You Need | 360-JEPA: latent prediction on 85k panoramas, ~25 min per pass on one card; the other 'solved' post |
| [2612.26987](https://arxiv.org/abs/2612.26987v1) | 2026-12-16 | Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Pr | Chen: a process where every global optimum of JEPA/LeJEPA loses the task (99% -> 1%); the Lean 4 impossibility result ([reading note](../notes/papers/rollout-failures.md)) |
## Roots

| arXiv | date | title | why here |
|---|---|---|---|
| [2301.04104](https://arxiv.org/abs/2301.04104v2) | 2023-01-10 | Mastering Diverse Domains through World Models | DreamerV3: the token/pixel-reconstruction world model JEPA is measured against |
| [2301.08243](https://arxiv.org/abs/2301.08243v3) | 2023-01-19 | Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture | I-JEPA: masked feature prediction in latent space (Assran et al.) |
| [2404.08471](https://arxiv.org/abs/2404.08471v1) | 2024-02-15 | Revisiting Feature Prediction for Learning Visual Representations from Video | V-JEPA: feature prediction for video representations |
| [2405.07987](https://arxiv.org/abs/2405.07987v5) | 2024-05-13 | The Platonic Representation Hypothesis | The Platonic Representation Hypothesis (the original statement) |
| [2405.12399](https://arxiv.org/abs/2405.12399v2) | 2024-05-20 | Diffusion for World Modeling: Visual Details Matter in Atari | Diffusion for World Modeling (GameNGen line): pixels matter in Atari |
| [2410.12822](https://arxiv.org/abs/2410.12822v2) | 2024-10-01 | AVID: Adapting Video Diffusion Models to World Models | AVID: video diffusion models adapted into action-conditioned world models |
| [2506.09985](https://arxiv.org/abs/2506.09985v1) | 2025-06-11 | V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning | V-JEPA 2: 1M+ hours of video, then a robot-planning arm; 0.6B/1B, 2.1 adds 80M and 2B |
| [2511.08544](https://arxiv.org/abs/2511.08544v3) | 2025-11-11 | LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics | LeJEPA + SIGReg: isotropic Gaussian regulariser, ~50 lines, one knob |
| [2603.19312](https://arxiv.org/abs/2603.19312v3) | 2026-03-13 | LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels | LeWorldModel: end-to-end JEPA from pixels, 15M params, one loss knob ([reading note](../notes/papers/rollout-failures.md)) |
## Collapse

| arXiv | date | title | why here |
|---|---|---|---|
| [2509.12249](https://arxiv.org/abs/2509.12249v2) | 2025-09-12 | Why and How Auxiliary Tasks Improve JEPA Representations | Why and How Auxiliary Tasks Improve JEPA Representations |
| [2510.05949](https://arxiv.org/abs/2510.05949v1) | 2025-10-07 | Gaussian Embeddings: How JEPAs Secretly Learn Your Data Density | Gaussian Embeddings: How JEPAs Secretly Learn Your Data Density |
| [2512.19605](https://arxiv.org/abs/2512.19605v2) | 2025-12-22 | KerJEPA: Kernel Discrepancies for Euclidean Self-Supervised Learning | KerJEPA: kernel discrepancies as the regulariser |
| [2603.14131](https://arxiv.org/abs/2603.14131v1) | 2026-03-14 | Is the reconstruction loss culprit? An attempt to outperform JEPA | Is the reconstruction loss culprit? an attempt to outperform JEPA |
| [2603.20111](https://arxiv.org/abs/2603.20111v2) | 2026-03-20 | Var-JEPA: A Variational Formulation of the Joint-Embedding Predictive Architecture - Bridging Pr | Var-JEPA: variational formulation bridging predictive and generative |
| [2605.09241](https://arxiv.org/abs/2605.09241v1) | 2026-05-10 | Sub-JEPA: Subspace Gaussian Regularization for Stable End-to-End World Models | Sub-JEPA: subspace Gaussian regularisation for stable end-to-end world models |
| [2605.17165](https://arxiv.org/abs/2605.17165v1) | 2026-05-16 | Factorized Latent Dynamics for Video JEPA: An Empirical Study of Auxiliary Objectives | Factorized Latent Dynamics for Video JEPA: auxiliary objectives, an empirical study |
| [2607.04044](https://arxiv.org/abs/2607.04044v3) | 2026-07-04 | SiamJEPA: On the Role of Siamese Student Encoders in JEPA | SiamJEPA: the role of the Siamese student encoder |
| [2609.32481](https://arxiv.org/abs/2609.32481v1) | 2026-09-26 | JEPA Learns What the Mask Leaves Unrecoverable | JEPA Learns What the Mask Leaves Unrecoverable: what masking makes unpredictable |
| [2611.09302](https://arxiv.org/abs/2611.09302v1) | 2026-11-06 | A Stochastic Latent Variable Generalization of Joint-Embedding Predictive Architectures | A stochastic latent-variable generalisation of JEPAs |
## Language x JEPA

| arXiv | date | title | why here |
|---|---|---|---|
| [2503.06380](https://arxiv.org/abs/2503.06380v1) | 2025-03-09 | TI-JEPA: An Innovative Energy-based Joint Embedding Strategy for Text-Image Multimodal Systems | TI-JEPA: energy-based joint embedding for text-image |
| [2503.10370](https://arxiv.org/abs/2503.10370v1) | 2025-03-13 | LUMOS: Language-Conditioned Imitation Learning with World Models | LUMOS: language-conditioned imitation learning with world models |
| [2505.04999](https://arxiv.org/abs/2505.04999v2) | 2025-05-08 | CLAM: Continuous Latent Action Models for Robot Learning from Unlabeled Demonstrations | CLAM: continuous latent action models from unlabelled demonstrations |
| [2509.14252](https://arxiv.org/abs/2509.14252v2) | 2025-09-11 | LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures | LLM-JEPA: JEPA-style objectives inside LLM training; the closest existing 'train JEPA with an LLM' paper |
| [2511.22904](https://arxiv.org/abs/2511.22904v1) | 2025-11-28 | Language-conditioned world model improves policy generalization by reading environmental descrip | A language-conditioned world model that reads descriptions of the dynamics |
| [2512.10942](https://arxiv.org/abs/2512.10942v2) | 2025-12-11 | VL-JEPA: Joint Embedding Predictive Architecture for Vision-language | VL-JEPA: a VLM that predicts continuous text embeddings instead of tokens |
| [2601.00366](https://arxiv.org/abs/2601.00366v1) | 2026-01-01 | BERT-JEPA: Reorganizing CLS Embeddings for Language-Invariant Semantics | BERT-JEPA: reorganising CLS embeddings for language-invariant semantics |
| [2601.22032](https://arxiv.org/abs/2601.22032v2) | 2026-01-29 | Drive-JEPA: Video JEPA Meets Multimodal Trajectory Distillation for End-to-End Driving | Drive-JEPA: video JEPA + multimodal trajectory distillation |
| [2601.22714](https://arxiv.org/abs/2601.22714v1) | 2026-01-30 | Vision-Language Models Unlock Task-Centric Latent Actions | VLMs unlock task-centric latent actions (VLM as the labeller of latent actions) |
| [2603.26741](https://arxiv.org/abs/2603.26741v2) | 2026-03-23 | Language-Conditioned World Modeling for Visual Navigation | Language-conditioned world modelling for visual navigation (LCVN benchmark) |
| [2605.03245](https://arxiv.org/abs/2605.03245v1) | 2026-05-05 | Text-Conditional JEPA for Learning Semantically Rich Visual Representations | TC-JEPA: captions as the conditioning signal that reduces masked-prediction uncertainty |
| [2605.15725](https://arxiv.org/abs/2605.15725v1) | 2026-05-15 | DiLA: Disentangled Latent Action World Models | DiLA: disentangled latent action world models |
| [2607.23531](https://arxiv.org/abs/2607.23531v1) | 2026-07-26 | The JEPA Paradox in Language: The Geometry of Linguistic Alternatives | The JEPA Paradox in Language: why deterministic latent prediction has not worked for text |
| [2609.20277](https://arxiv.org/abs/2609.20277v1) | 2026-08-04 | JEPA-WAM: Connecting Generated Visual Instructions to World Action Models through JEPA Latent Re | JEPA-WAM: connecting generated visual instructions to world-action models via JEPA latents |
| [2609.36952](https://arxiv.org/abs/2609.36952v1) | 2026-09-29 | ER-JEPA: Experience Replay Improves Joint-Embedding Predictive Learning in Language Models | ER-JEPA: experience replay for joint-embedding predictive learning in LMs |
## Distillation

| arXiv | date | title | why here |
|---|---|---|---|
| [2507.07104](https://arxiv.org/abs/2507.07104v2) | 2025-07-09 | Vision-Language-Vision Auto-Encoder: Scalable Knowledge Distillation from Diffusion Models | VLV auto-encoder: distilling a T2I diffusion decoder + LLM into a VLM with far fewer GPU hours |
| [2609.09630](https://arxiv.org/abs/2609.09630v1) | 2026-09-09 | JEPA Policy: Diffusion-Free Imitation Learning via Paired Action and Future Representation Predi | JEPA Policy: diffusion-free imitation via paired action and future-representation prediction |
| [2610.36791](https://arxiv.org/abs/2610.36791v1) | 2026-10-27 | RynnWorld-Latent: A Cross-Embodiment World Model Conditioned on Universal Latent Actions | RynnWorld-Latent: cross-embodiment world model on universal latent actions |
| [2610.38508](https://arxiv.org/abs/2610.38508v1) | 2026-10-28 | SaiVLA-JEPA: Evaluating Future Latent Prediction in JEPA-Conditioned VLA Control | SaiVLA-JEPA: future-latent prediction inside a VLA controller |
## Read-outs

| arXiv | date | title | why here |
|---|---|---|---|
| [2306.15111](https://arxiv.org/abs/2306.15111v2) | 2023-06-26 | Self-Supervised Image Captioning with CLIP | Self-Supervised Image Captioning with CLIP: captions with few labelled pairs |
| [2410.03538](https://arxiv.org/abs/2410.03538v2) | 2024-09-15 | Dreaming User Multimodal Representation Guided by The Platonic Representation Hypothesis for Mic | Dreaming User Multimodal Representation (PRH-guided cross-modal alignment, micro-video) |
| [2607.16274](https://arxiv.org/abs/2607.16274v3) | 2026-07-08 | The JEPA Predictor: A Transferable Operator for Occluded Feature Completion | The JEPA Predictor as a transferable operator for occluded feature completion |
| [2609.33110](https://arxiv.org/abs/2609.33110v1) | 2026-09-27 | D-JEPA: Design-Recoverable JEPA Representation with Swappable Physics Decoders | D-JEPA: design-recoverable JEPA with swappable physics decoders |
| [2612.18609](https://arxiv.org/abs/2612.18609v1) | 2026-12-11 | Decoding JEPAs in Ultrasound Imaging | Decoding JEPAs in Ultrasound Imaging: how to read pixels back out of a JEPA latent |
## Planning

| arXiv | date | title | why here |
|---|---|---|---|
| [2606.27014](https://arxiv.org/abs/2606.27014v2) | 2026-06-25 | A Generalization Theory for JEPA-Based World Models | A generalisation theory for JEPA-based world models |
| [2607.05966](https://arxiv.org/abs/2607.05966v1) | 2026-07-07 | Imagined Rollouts are Kinematic, Not Dynamic: A Diagnosis of Long-Horizon World-Model Failure | Imagined rollouts are kinematic, not dynamic: long-horizon failure diagnosis ([reading note](../notes/papers/rollout-failures.md)) |
| [2608.16287](https://arxiv.org/abs/2608.16287v3) | 2026-08-17 | Reperesentation Geometry Matters for Planning with JEPA World Models | Representation Geometry Matters for Planning with JEPA World Models ([reading note](../notes/papers/rollout-failures.md)) |
| [2608.23720](https://arxiv.org/abs/2608.23720v2) | 2026-08-24 | Platonic Representation Hypothesis on World Models | Platonic Representation Hypothesis on World Models |
| [2609.27252](https://arxiv.org/abs/2609.27252v1) | 2026-09-23 | What Converges in the Platonic Representation Hypothesis? Structure over Geometry | What Converges in the Platonic Representation Hypothesis? Structure over Geometry |
| [2609.37441](https://arxiv.org/abs/2609.37441v1) | 2026-09-29 | Anisotropic Representations Improve Planning in JEPA World Models | Anisotropic Representations Improve Planning in JEPA World Models |
| [2610.39302](https://arxiv.org/abs/2610.39302v1) | 2026-10-29 | Proving and Improving the Platonic Representation Hypothesis with JEPAs | Proving and Improving the Platonic Representation Hypothesis with JEPAs (Balestriero & LeCun) ([reading note](../notes/papers/platonic-jepa.md)) |
| [2611.16182](https://arxiv.org/abs/2611.16182v1) | 2026-11-12 | Same-State Pairs Make One JEPA Proof of the Platonic Representation Hypothesis Vacuous | Same-State Pairs Make One JEPA Proof of the PRH Vacuous (the reply to the paper above) ([reading note](../notes/papers/platonic-jepa.md)) |
| [2611.25415](https://arxiv.org/abs/2611.25415v1) | 2026-11-19 | Stuck in Place: Stall Diagnosis and Remedies for JEPA Planners | Stuck in Place: stall diagnosis and remedies for JEPA planners |
| [2612.28528](https://arxiv.org/abs/2612.28528v1) | 2026-12-17 | A$^2$-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models | A2-JEPA: from continuation to consequences, learning action dynamics ([reading note](../notes/papers/action-dynamics.md)) |
| [2612.30832](https://arxiv.org/abs/2612.30832v1) | 2026-12-18 | Res-JEPA: Residual Prediction for Latent World Modeling | Res-JEPA: residual prediction for latent world modelling |
## Surveys

| arXiv | date | title | why here |
|---|---|---|---|
| [2605.23993](https://arxiv.org/abs/2605.23993v2) | 2026-05-17 | Nano World Models: A Minimalist Implementation of Future Video Prediction | Nano World Models: a minimalist implementation of future video prediction (holiday-scale reference) |
| [2606.01164](https://arxiv.org/abs/2606.01164v1) | 2026-05-31 | Towards Interactive Video World Modeling: Frontiers, Challenges, Benchmarks, and Future Trends | Towards Interactive Video World Modeling: frontiers, challenges, benchmarks |
| [2608.02713](https://arxiv.org/abs/2608.02713v1) | 2026-08-03 | Quo Vadis, World Modeling? | Quo Vadis, World Modeling? |

Not on arXiv under a captured id (find by title before citing): OpenVLA-OFT ('Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success', the LIBERO 97.1% baseline named in the video), V-JEPA 2.1, DINOv3, Cosmos. Video claim with no paper behind it as of 2026-12-21: the 'I've completely solved JEPA' post (X, 13 Dec 2026) and its rumoured 18M model.
