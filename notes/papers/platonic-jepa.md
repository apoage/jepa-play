# Platonic JEPA: the theorem and its rebuttal

Read on 2026-12-22. Titles, dates and versions are from the arXiv API; both papers have only a v1.

- **P** = `2610.39302v1`, 2026-10-29, Balestriero and LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs*
- **R** = `2611.16182v1`, 2026-11-12, Li, *Same-State Pairs Make One JEPA Proof of the Platonic Representation Hypothesis Vacuous*

*(ours)* marks our own inference, which neither paper states or tests.

**In short:** same links between states plus a clear spectral gap gives the same map, up to a rotation. Two captions per picture do not provide that,
and the theorem does not cover our predictor, the solved toddler or a swap between language models.

## The theorem

Take a finite list of world states and a rule for how often two states are paired. If all modalities share the rule, and the training problem has one
solution up to rotation, separately trained encoders agree up to one rotation (P Thm 1, p3). That solution is the top k eigenvectors of the normalised
pairing matrix (P Prop 1, p3).

| Assumption | Where in P |
|---|---|
| Finite world; every observation determines its state | §2.1 p3, §7 p15 |
| Same pairing rule and same state frequencies everywhere | Thm 1 p3, §7 p15 |
| One minimiser up to rotation: proved for whitening plus a gap after eigenvalue k, only assumed for SIGReg | Prop 1 p3, §7 p15 |
| Perfect optimum on the whole population | §2.1 p3, §7 p15 |
| Identity predictor; learned or action-conditioned ones are not covered | §2.1 p3 |

If the rules differ, the error is bounded by the mismatch divided by the gap (Thm 2, Eq. 3, p3-4). Dimensions spent on nuisance, such as wording, cannot
be aligned (Thm 3, Eq. 4, p5). P says no experiment meets Theorem 1 exactly (§7 p15).

## The rebuttal

- **It hits uniqueness.** If a state is only paired with itself, all eigenvalues are 1, there is no gap, and every centred, whitened map is optimal
  (R Lemma 1, p3). With at least 2k + 1 states, two optimal maps can be completely unrelated (R Prop 1, p4). Exception: k = states - 1.
- **It hits the link to the experiments.** A caption shows only part of a picture (R §2.3 p4). P admits this (§2.3 p5, §7 p15).
- **What survives:** Theorem 1 as an if-then statement (R §6 p10); Theorem 3, which cannot certify good alignment (R Prop 2, p6); "k pairs fix the
  rotation", refined (R Thm 2, p7); and the experiments as evidence that view quality matters (R §6 p10).
- **In fairness to P,** its formal rule allows pairs of different states (§2.1 p3, §2.3 p4), and R says so (R §1 p2). But its picture of good views joins
  every description of a scene "and never another" (Fig. 3, p6), which is the empty case.
- **Answered by a later version?** No: P has no v2.

## Five answers for us

**1. Does "solve instead of train" follow in a small, listed world?** Only narrowly. With a known pairing matrix, whitening, an identity predictor and a
gap, the optimum is an eigendecomposition (P Prop 1, p3); P checks this on small worlds to machine precision (§A.6 p23). Our baseline (teacher average,
PCA, ridge from question to answer, unseen cards) is a different problem, so it has to earn its score by measurement *(ours)*.

**2. How must related but different cards be linked?** With links between different states (R Lemma 1, p3), the same rule on both sides (P Thm 1, p3) and a
drop after eigenvalue k (P Prop 1, p3). Links alone are not enough: 5 classes of 6 states, linked equally inside each class, have a gap only at k = 4
(R §2.3 p4). So *(ours)*: link by degree (one changed attribute more often than two), let links cross groups, compute the card graph's eigenvalues
*before* training, and choose k at a drop, never inside a tie. Very symmetric card sets have many ties.

**3. What fits the rotation, and from how many pairs?** Orthogonal Procrustes. Without noise, k pairs that span the space are enough (P Prop 2, p4); k - 1
leave a reflection open (R Thm 2, p7). With noise the error falls like sqrt(k / pairs) (R Thm 2, p7), so half the error costs four times the pairs. For
64 numbers, 64 pairs is the floor, not the plan *(ours)*. P's captioner reached CIDEr .244, .317, .396 and .431 with 100, 300, 1,014 and 30k pairs
(Table 9, p27). Spaces of unequal size need a map with orthonormal rows, which the theory does not cover (P §2.2 p4).

**4. What did the good-view experiments really use?** Several observations of the *same* scene, never deliberate links between scenes:

- Flickr: five human captions per image, trimmed and masked (P §3 p7). Without trimming, R@1 fell from .246 to .185 (Table 8, p27).
- Web: alt-text plus two captions by LLaVA, which sees through CLIP (§4.1 p10, §7 p15).
- Web without LLaVA: alt-text plus a paraphrase by a text-only model. Against bad views of the same alt-text, WIT alignment rose only from .055 to .060,
  but Flickr R@1 rose clearly, from .180 to .233; seed ranges do not overlap. With the LLaVA captions both are much higher, .107 and .339 (Table 7, p25).
  P concludes that good views help without any image captioner, but adds that a paraphrase keeps the alt-text's own nuisance (§C p25).
- Video: frames and captions of one clip (§3.3 p9).
- The image side was mostly frozen DINOv2, a bad-view model by P's own definition (§2.3 p5). Training used SIGReg, not whitening (§3 p7).
- The 109M model beats the 72B one on WIT, .184 to .154 (Table 3, p12). A fourth seed with another SIGReg weight got .121, and the weight was then
  selected on WIT (§C p32).

**5. What does it say about the ship swap (test 8)?** It promises nothing. Next-token training fixes hidden states at best up to an *invertible linear
map*, not a rotation (P Prop 4 iii, p7). So *(ours)*:

- Try a rotation and a free linear adapter. In P the free map won at home (.531 to .504) and lost on new data (.635 to .802) (§5.1 p13).
- Score held-out cards, beside a random rotation and an adapter fitted on shuffled pairs.
- Success shows that an adapter exists, not that the theorem applies (compare R §1 p2). Failure rules out this pair, layer and adapter, not the hypothesis.

## Corrections to idea 08 (not edited there)

1. Line 170, "No full paper has been read." Out of date for these two.
2. Line 180, "separate JEPAs agree up to one rotation, given good views". Add the conditions: same pairing rule, a gap, observations that determine the
   state, perfect optimum (P Thm 1 and Prop 1, p3).
3. Line 181, "says the uniqueness claim is empty in the ideal case". Narrower: only for self-pairs with k below states - 1 (R Lemma 1, p3).
4. Line 184, "cards must also link *different but related* things". Right but incomplete: see answer 2.
5. Line 143, "it needs retraining: the Platonic bet failed". Too strong, and "adapter" should say which kind: see answer 5.
6. Lines 17-18, "If the Platonic hypothesis holds, it should not care much which model that is." A bet, not a result: the theorem is about JEPAs with
   shared pairs (P Thm 1, p3).

## Not read or not checked

- Both papers were read as extracted text, appendices included. Not checked: most figures as images, the proofs line by line, any code or result files.
- Cited by R [4, 5] and not opened: `2611.12137` (counterexamples for Gaussian-regularised JEPAs, so the SIGReg case) and `2611.11460` (alignment
  without pairs). The first is worth reading next.
