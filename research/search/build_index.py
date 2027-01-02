"""Build research/papers.json + research/README.md from the arXiv API records already on disk.
Every entry carries the arXiv id, the pinned version, the date, and one line on why it is here.
usage: python research/search/build_index.py   (from the repo root)
"""
import json, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parents[2]
def load(p):
    return json.load(open(ROOT / p, encoding="utf-8"))

by_id = {}
for f in ["research/papers/mamba_sources.json", "research/papers/control_sources.json", "research/papers/video_sources.json", "research/papers/roots_and_related.json", "research/papers/lori_sources.json", "research/search/arxiv_candidates_2026-12-21.json"]:
    for d in load(f):
        by_id.setdefault(d["id"].split("v")[0], d)

def get(aid):
    if aid not in by_id:
        raise SystemExit(f"missing arXiv record for {aid}; run research/search/parse_arxiv.py ids {aid} first")
    return by_id[aid]

# (arXiv id, bucket, why it is in the reading list)
CURATED = [
    ("2312.00752", "Control and transfer", "Does a frozen selective recurrence retain a requested binding among distractors?"),
    ("2405.21060", "Control and transfer", "Which structured state transitions admit equivalent recurrent and matrix evaluations?"),
    ("2404.03646", "Control and transfer", "Can interventions distinguish restoring an answer from restoring the operation?"),
    ("2608.09521", "Control and transfer", "Which recipients can use a shared activation interface after compatibility screening?"),
    ("2605.23315", "Control and transfer", "Can similar representations conceal divergent reasoning?"),
    ("2606.03280", "Control and transfer", "How much answer information is already in a transplanted state?"),
    ("2612.33762", "Control and transfer", "Does a mapped entity state retain what the receiving model needs to act?"),
    # --- the December story -------------------------------------------------------
    ("2611.21596", "Dec-2026 story", "SADL: collapse 5/10 seeds -> 0/10 on ViT-Tiny/Small, from the author of the viral post; code at github.com/zju3dv/SADL"),
    ("2607.26056", "Dec-2026 story", "INTACT pairs predictive training with local and goal action supervision. Which signal teaches choice?"),
    ("2612.22573", "Dec-2026 story", "360-JEPA: latent prediction on 85k panoramas, ~25 min per pass on one card; the other 'solved' post"),
    ("2612.26987", "Dec-2026 story", "Chen: a process where every global optimum of JEPA/LeJEPA loses the task (99% -> 1%); the Lean 4 impossibility result"),
    ("2612.06223", "Dec-2026 story", "LeVJEPA scaling laws: 5.5M-1.01B encoders; where extra compute should go (bigger models, not a short-Nvidia story)"),
    # --- roots ---------------------------------------------------------------------
    ("2301.08243", "Roots", "I-JEPA: masked feature prediction in latent space (Assran et al.)"),
    ("2404.08471", "Roots", "V-JEPA: feature prediction for video representations"),
    ("2506.09985", "Roots", "V-JEPA 2: 1M+ hours of video, then a robot-planning arm; 0.6B/1B, 2.1 adds 80M and 2B"),
    ("2511.08544", "Roots", "LeJEPA + SIGReg: isotropic Gaussian regulariser, ~50 lines, one knob"),
    ("2603.19312", "Roots", "LeWorldModel: end-to-end JEPA from pixels, 15M params, one loss knob"),
    ("2405.07987", "Roots", "The Platonic Representation Hypothesis (the original statement)"),
    ("2301.04104", "Roots", "DreamerV3: the token/pixel-reconstruction world model JEPA is measured against"),
    ("2405.12399", "Roots", "Diffusion for World Modeling (GameNGen line): pixels matter in Atari"),
    ("2410.12822", "Roots", "AVID: video diffusion models adapted into action-conditioned world models"),
    # --- collapse: diagnosis and fixes -------------------------------------------
    ("2609.32481", "Collapse", "JEPA Learns What the Mask Leaves Unrecoverable: what masking makes unpredictable"),
    ("2510.05949", "Collapse", "Gaussian Embeddings: How JEPAs Secretly Learn Your Data Density"),
    ("2512.19605", "Collapse", "KerJEPA: kernel discrepancies as the regulariser"),
    ("2607.04044", "Collapse", "SiamJEPA: the role of the Siamese student encoder"),
    ("2603.14131", "Collapse", "Is the reconstruction loss culprit? an attempt to outperform JEPA"),
    ("2603.20111", "Collapse", "Var-JEPA: variational formulation bridging predictive and generative"),
    ("2611.09302", "Collapse", "A stochastic latent-variable generalisation of JEPAs"),
    ("2605.09241", "Collapse", "Sub-JEPA: subspace Gaussian regularisation for stable end-to-end world models"),
    ("2509.12249", "Collapse", "Why and How Auxiliary Tasks Improve JEPA Representations"),
    ("2605.17165", "Collapse", "Factorized Latent Dynamics for Video JEPA: auxiliary objectives, an empirical study"),
    # --- language x JEPA (the idea the owner wants to play with) -----------------
    ("2509.14252", "Language x JEPA", "LLM-JEPA: JEPA-style objectives inside LLM training; the closest existing 'train JEPA with an LLM' paper"),
    ("2512.10942", "Language x JEPA", "VL-JEPA: a VLM that predicts continuous text embeddings instead of tokens"),
    ("2605.03245", "Language x JEPA", "TC-JEPA: captions as the conditioning signal that reduces masked-prediction uncertainty"),
    ("2607.23531", "Language x JEPA", "The JEPA Paradox in Language: why deterministic latent prediction has not worked for text"),
    ("2609.36952", "Language x JEPA", "ER-JEPA: experience replay for joint-embedding predictive learning in LMs"),
    ("2601.00366", "Language x JEPA", "BERT-JEPA: reorganising CLS embeddings for language-invariant semantics"),
    ("2511.22904", "Language x JEPA", "A language-conditioned world model that reads descriptions of the dynamics"),
    ("2603.26741", "Language x JEPA", "Language-conditioned world modelling for visual navigation (LCVN benchmark)"),
    ("2609.20277", "Language x JEPA", "JEPA-WAM: connecting generated visual instructions to world-action models via JEPA latents"),
    ("2601.22032", "Language x JEPA", "Drive-JEPA: video JEPA + multimodal trajectory distillation"),
    ("2601.22714", "Language x JEPA", "VLMs unlock task-centric latent actions (VLM as the labeller of latent actions)"),
    ("2605.15725", "Language x JEPA", "DiLA: disentangled latent action world models"),
    ("2505.04999", "Language x JEPA", "CLAM: continuous latent action models from unlabelled demonstrations"),
    ("2503.06380", "Language x JEPA", "TI-JEPA: energy-based joint embedding for text-image"),
    ("2503.10370", "Language x JEPA", "LUMOS: language-conditioned imitation learning with world models"),
    # --- distillation into latents -------------------------------------------------
    ("2507.07104", "Distillation", "VLV auto-encoder: distilling a T2I diffusion decoder + LLM into a VLM with far fewer GPU hours"),
    ("2609.09630", "Distillation", "JEPA Policy: diffusion-free imitation via paired action and future-representation prediction"),
    ("2610.38508", "Distillation", "SaiVLA-JEPA: future-latent prediction inside a VLA controller"),
    ("2610.36791", "Distillation", "RynnWorld-Latent: cross-embodiment world model on universal latent actions"),
    # --- making a JEPA readable: decoding, read-outs -------------------------------
    ("2612.18609", "Read-outs", "Decoding JEPAs in Ultrasound Imaging: how to read pixels back out of a JEPA latent"),
    ("2609.33110", "Read-outs", "D-JEPA: design-recoverable JEPA with swappable physics decoders"),
    ("2306.15111", "Read-outs", "Self-Supervised Image Captioning with CLIP: captions with few labelled pairs"),
    ("2607.16274", "Read-outs", "The JEPA Predictor as a transferable operator for occluded feature completion"),
    ("2410.03538", "Read-outs", "Dreaming User Multimodal Representation (PRH-guided cross-modal alignment, micro-video)"),
    # --- geometry / planning: what makes a latent useful for control --------------
    ("2608.16287", "Planning", "Representation Geometry Matters for Planning with JEPA World Models"),
    ("2609.37441", "Planning", "Anisotropic Representations Improve Planning in JEPA World Models"),
    ("2611.25415", "Planning", "Stuck in Place: stall diagnosis and remedies for JEPA planners"),
    ("2606.27014", "Planning", "A generalisation theory for JEPA-based world models"),
    ("2607.05966", "Planning", "Imagined rollouts are kinematic, not dynamic: long-horizon failure diagnosis"),
    ("2612.28528", "Planning", "A2-JEPA: from continuation to consequences, learning action dynamics"),
    ("2612.30832", "Planning", "Res-JEPA: residual prediction for latent world modelling"),
    ("2608.23720", "Planning", "Platonic Representation Hypothesis on World Models"),
    ("2610.39302", "Planning", "Proving and Improving the Platonic Representation Hypothesis with JEPAs (Balestriero & LeCun)"),
    ("2611.16182", "Planning", "Same-State Pairs Make One JEPA Proof of the PRH Vacuous (the reply to the paper above)"),
    ("2609.27252", "Planning", "What Converges in the Platonic Representation Hypothesis? Structure over Geometry"),
    # --- surveys / framing -----------------------------------------------------------
    ("2608.02713", "Surveys", "Quo Vadis, World Modeling?"),
    ("2606.01164", "Surveys", "Towards Interactive Video World Modeling: frontiers, challenges, benchmarks"),
    ("2605.23993", "Surveys", "Nano World Models: a minimalist implementation of future video prediction (holiday-scale reference)"),
]

# Reading notes, keyed by the exact arXiv version each note covers. A later version does not inherit the note.
# How much of the paper was read is stated in the note itself. Paths are relative to the repo root.
NOTES = {
    "2312.00752v2": "notes/papers/mamba-trajectory.md",
    "2405.21060v1": "notes/papers/mamba-trajectory.md",
    "2404.03646v2": "notes/papers/mamba-trajectory.md",
    "2607.26056v2": "notes/papers/intact-control.md",
    "2612.28528v1": "notes/papers/action-dynamics.md",
    "2608.09521v1": "notes/papers/knot-extraction.md",
    "2606.03280v3": "notes/papers/answer-containment.md",
    "2605.23315v1": "notes/papers/answer-containment.md",
    "2612.33762v1": "notes/papers/weight-space-and-transfer.md",
    "2603.19312v3": "notes/papers/rollout-failures.md",
    "2607.05966v1": "notes/papers/rollout-failures.md",
    "2608.16287v3": "notes/papers/rollout-failures.md",
    "2610.39302v1": "notes/papers/platonic-jepa.md",
    "2611.16182v1": "notes/papers/platonic-jepa.md",
    "2611.21596v2": "notes/papers/rollout-failures.md",
    "2612.26987v1": "notes/papers/rollout-failures.md",
}
for note in NOTES.values():
    if not (ROOT / note).is_file():
        raise SystemExit(f"missing reading note {note}")

rows, missing = [], []
for aid, bucket, why in CURATED:
    try:
        d = get(aid)
    except SystemExit as e:
        missing.append(aid); continue
    rows.append({
        "arxiv": aid, "version": d["id"], "date": d["published"], "title": re.sub(r"\s+", " ", d["title"]),
        "authors": d["authors"], "primary": d["primary"], "bucket": bucket, "why": why,
        "abstract": d.get("abstract", ""), "url": f"https://arxiv.org/abs/{d['id']}",
        "code": {"2611.21596": "https://github.com/zju3dv/SADL", "2607.26056": "(see paper; INTACT code link not captured)"}.get(aid, ""),
        "status": "has reading note" if d["id"] in NOTES else "metadata only - not read",
    })

json.dump(rows, open(ROOT / "research/papers.json", "w"), indent=1, ensure_ascii=False)

noted = sum(r["version"] in NOTES for r in rows)
L = ["# Reading list", "",
     f"{len(rows)} papers from arXiv, grouped by the question they answer. Metadata comes from the arXiv API on 2026-12-21, 2026-12-26 and 2026-12-29. "
     f"Available abstracts are in `papers.json`. {noted} pinned versions have a linked reading note, which states what was covered. "
     f"The other {len(rows) - noted} are metadata only - not read. `status` in the JSON says which is which.",
     "", "The 9 sources of the video are marked 'Dec-2026 story'. `search/arxiv_candidates_2026-12-21.json` holds the wider "
     f"{len(load('research/search/arxiv_candidates_2026-12-21.json'))} hits from 20 keyword searches (JEPA, world model, "
     "latent dynamics, language-conditioned, distillation, platonic), uncurated.", ""]
L += ["[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) "
      "is a research post. See the [construction and transfer note](../notes/papers/weight-space-and-transfer.md).", ""]
cur = None
for r in sorted(rows, key=lambda r: (list(dict.fromkeys(c[1] for c in CURATED)).index(r["bucket"]), r["date"])):
    if r["bucket"] != cur:
        cur = r["bucket"]; L += [f"## {cur}", "", "| arXiv | date | title | why here |", "|---|---|---|---|"]
    note = f" ([reading note](../{NOTES[r['version']]}))" if r["version"] in NOTES else ""
    L.append(f"| [{r['arxiv']}](https://arxiv.org/abs/{r['version']}) | {r['date']} | {r['title'][:96]} | {r['why'][:150]}{note} |")
L += ["", "Not on arXiv under a captured id (find by title before citing): OpenVLA-OFT ('Fine-Tuning Vision-Language-Action Models: "
      "Optimizing Speed and Success', the LIBERO 97.1% baseline named in the video), V-JEPA 2.1, DINOv3, Cosmos. "
      "Video claim with no paper behind it as of 2026-12-21: the 'I've completely solved JEPA' post (X, 13 Dec 2026) and its rumoured 18M model.",
      ""]
if missing:
    L += ["Missing arXiv records (fetch before use): " + ", ".join(missing), ""]
(ROOT / "research/README.md").write_text("\n".join(L), encoding="utf-8")
print("papers:", len(rows), "| missing:", missing or "none")
