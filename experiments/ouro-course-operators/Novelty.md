# What may be new in the five Ouro experiments

*Assessment on 15 December 2026. Priority is provisional. No new numerical algorithm is established.*

The strongest research claim I can support is a **controlled comparison of five numerical choices in the same four-pass decoder**. Each uses earlier states or an approximation for speculation. Only a verified fourth-pass result can be emitted. Separating a faster inherited decoder from the cost of each numerical change is essential to interpreting this comparison.

## What was already known

[LoopSpec](https://arxiv.org/abs/2609.17184) already drafts from intermediate recurrent states, overlaps them with verification, and can request a second proposal. [WaveFront Decoding](https://arxiv.org/abs/2609.23033) already batches different depths of a looped model to reuse weights. [LoopAhead](https://arxiv.org/abs/2610.21594) uses an early-loop anchor and learned lookahead with a smaller draft vocabulary. The [existing Ouro depth study](https://github.com/SUPERustam/faster_looper/blob/35ddf0c2c9120b33d0819335bf963551a5507aae5b9c9382906901d8eb0ef76f/experiments/ouro-depth/METHODS.md) already implemented the four-position pipeline and row restoration used here. None of those broad mechanisms originates in this campaign. The native timing denominator comes from the original pilot.

## 1. Margin-weighted LDL feedback for the draft weights

**Established method.** [QuIP §3.1–3.2](https://arxiv.org/abs/2307.13304) develops adaptive rounding using a triangular factor of an input second moment. [LoopQuant](https://arxiv.org/abs/2610.16368) treats changing activation distributions and sensitivity across recurrent depth. [OPQSpec](https://arxiv.org/abs/2612.16478) explicitly addresses acceptance when quantizing drafters. The broad ideas of feedback rounding, loop conditioning and protecting draft acceptance all have prior art.

**Closest local work.** The earlier joint-readout experiment 3929550b and Fused share reads across positions. The unrun local branch at ab607ed proposed omitting vocabulary rows. B5 tried that choice live. None of these is a prior measured LDL result.

**Specific difference.** Form one damped early-state Gram matrix for the shared output head. At depth $d=1,2,3$ give an already-correct low-margin prediction weight $d(1+3/(1+g))$ where $g$ is the early top-two score gap. Other examples get weight $d$. Feed rounding error forward through a unit upper triangular factor. Use the resulting INT8 weights only on waves that emit no token, so every final score still uses the original head. A lower correction count might recover enough time to pay for feedback. Nearest rounding at identical scales and kernel isolates the effect. B11 and B15 also check unweighted feedback.

**Assessment.** This is a narrow application of known methods. An advantage over native alone cannot establish that the special weighting helped.

## 2. Reduced-rank prediction of the third-to-fourth change

**Established method.** [Mukherjee and Zhu](https://doi.org/10.1002/sam.10138) combine reduced rank and ridge regularization. [Tuned Lens](https://arxiv.org/abs/2303.08112) fits affine translators for intermediate representations. [RidgeFill](https://arxiv.org/abs/2611.09709) uses fitted layer-to-layer maps for later prompt cache entries.

**Closest local work.** The [earlier NLA ledger](https://github.com/SUPERustam/faster_looper/blob/35ddf0c2c9120b33d0819335bf963551a5507aae5b9c9382906901d8eb0ef76f/experiments/ouro-nla/EXPERIMENTS.md) has both hidden-space and output-weighted reduced-rank fits (6be1d718) and a fitted regression draft (11b78c80). The advanced experiment 981aabdb compared forecasting a removed pass with a Krylov approximation. Thus even regression-based Ouro drafting itself is previously tested.

**Specific difference.** Whiten the third-pass inputs with a regularized Cholesky factor. Project the cross-moment onto 128 approximate leading right singular vectors from randomized SVD. Use half of the predicted residual only for a provisional third-pass choice. With batch four, absorb the correction into the alternate draft weights offline. Singleton mixed waves use a separate transform. Truncation might reduce noisy corrections even where it saves no matrix multiplication. The control is the same untruncated fit.

**Assessment.** Close replication with a different intervention point. A positive control result supports the implementation choice, with little basis for an algorithm priority claim.

## 3. Two-sided projection weighted by competing final tokens

**Established method.** [Fisher-weighted SVD](https://arxiv.org/abs/2207.00112) gives sensitivity-dependent low-rank approximation. [OQER](https://arxiv.org/abs/2612.20204) is particularly close. It uses both an input moment and a moment of output gradients, including gradients of answer margins, for low-rank repair. This precedent limits novelty more strongly than a comparison with ordinary PCA alone.

**Closest local work.** The earlier 6be1d718 comparison used a centered output-head metric. The secant-margin experiment at adb578e considered competing scores. The immediate matched control here is method 2.

**Specific difference.** At each calibration position take the output rows $w_a,w_b$ of the two best fourth-pass tokens. Form an output metric proportional to the mean of $(w_a-w_b)(w_a-w_b)^T/(1+g)$, normalize it by its average diagonal and add $0.1I$. Use its square-root factor on the right of the whitened cross-moment before truncation, then undo both factors. This prioritizes directions where a rank error could change a greedy decision. The approximation target here is the change in hidden state across depths. OQER corrects errors in quantized weights. It shares the same rank, scale, support and verification as method 2.

**Assessment.** Potentially distinctive use of a final-token metric in recurrent speculation. The two-sided method and the general margin-weighted objective already exist. Claim only the tested combination.

## 4. Prefix-local kernel regression

**Established method.** The [ridge and kernel regression paper](https://doi.org/10.1002/sam.10138) covers the underlying estimator. [Kernel Ridge Attention](https://arxiv.org/abs/2611.23896) stores associations using recursive ridge regression. [HyFlash](https://arxiv.org/abs/2611.07263) uses a prefix-memory prior for an auxiliary parallel drafter. [LoopAhead](https://arxiv.org/abs/2610.21594) conditions drafts on prior early states. [BudgetSpec, pp. 5–6](https://arxiv.org/pdf/2612.17739) fits ridge regression to confidence before selecting draft positions. It predicts a scalar from request features. Here the regression target is a 2,048-coordinate change in the representation of one position.

**Closest local work.** b6c93edf used global Nyström features, 75b17971 used local kernel averaging, and ae4154a3 examined recent decode states with a shifted Gram system. All three are in the earlier [NLA](https://github.com/SUPERustam/faster_looper/blob/35ddf0c2c9120b33d0819335bf963551a5507aae5b9c9382906901d8eb0ef76f/experiments/ouro-nla/EXPERIMENTS.md) and [depth](https://github.com/SUPERustam/faster_looper/blob/35ddf0c2c9120b33d0819335bf963551a5507aae5b9c9382906901d8eb0ef76f/experiments/ouro-depth/SCREENS.md) reports.

**Specific difference.** The final 64 prompt positions supply pairs of corresponding early and fourth-pass outputs before decoding starts. For each relevant depth solve $(K+0.1I)A=D$ with $K_{ij}=\cos^2(h_i,h_j)$ and $D_i=h_{4,i}-h_{d,i}$. Apply a half step predicted from new kernel similarities during generation. The squared cosine is an inner product of tensor-square features, so the positive shift gives an SPD system. This justifies the PCG screen for this predictor. The frozen implementation instead uses FP32 elimination on the 64 × 64 system during prefill. No symmetry of the transformer is assumed. The control uses normalized kernel votes without a solve. Both pay for restoring the final prefix layer.

**Assessment.** A plausible application-level distinction is exploiting those exact within-request pairs without a trained auxiliary model. Kernel solves and the reservation of prompt information for drafts are established.

## 5. Spectral leverage of the early vocabulary distribution

**Established method.** [Statistical leverage](https://jmlr.csail.mit.edu/papers/v13/drineas12a.html) measures how columns participate in a leading singular subspace. [FR-Spec](https://aclanthology.org/2025.acl-long.198/) and [VocabTrim](https://arxiv.org/abs/2506.22694) reduce speculative vocabulary work. [SlimSpec](https://arxiv.org/abs/2605.10453) applies a low-rank draft head while retaining all vocabulary rows.

**Closest local work.** Local experiment d060a63d, commit ab607ed, proposed a fixed half vocabulary. It never produced a timed run. The static certificate 347c8581 asked when entire rows could safely be ruled out. B2 and B5 instead allow an incorrect draft, with full verification.

**Specific difference.** Stack the elementwise square roots of early softmax distributions on calibration histories into $P$. Score each vocabulary item by its squared row norm in the leading right singular vectors of $P$. Retain 24,576 rows in token-ID order. This can prefer unusual but independent directions that raw mass would miss. The squared column norms of $P$ give the raw mass control. Corpus frequency is a second, cheaper control.

**Assessment.** A plausible application-level distinction is this specific training-free row-selection statistic for a shared recurrent draft. Prior work covers both the decomposition and the strategy of vocabulary restriction.

## Original seed screened before the five live methods

[The Work a Verifier Needs, §5.1 and the low-rank transport experiments](https://doi.org/10.5281/zenodo.23147446) explicitly studies moving a prior vocabulary score bound to a new hidden state. It even tests low-rank bases from the readout and from state changes. The seed of transporting scores with a subspace radius therefore has a direct precedent. The local static PCA screen 347c8581 and B1 differ in which state and score are available. Here the prior score comes from the same recurrent position, and several active positions must all exclude a block to avoid reading the weight once.

On [B1 validation](evidence/ef53c741-8dad-4ab4-9780-6b0c2da3525c/result.json), a free exact threshold excluded 3.605% of 64-row groups using the projected update, 0.542% with a previous score and plain norm, and zero with static PCA. The estimated lower bound for extra reads was 6.657% of one dense head. These are counts and a traffic estimate, not latency measurements. [B6](evidence/e02563d1-de30-42d2-a306-c10489bc063f/result.json) then checked a reachable threshold and simultaneous eligibility. We ruled the implementation out. The Ouro-specific negative measurement is a more defensible contribution than an algorithm claim.

## Search coverage and limits

Checked the four existing experiment collections at 35ddf0c and the local experiment branches, including negative results. Searched scholarly indexes and the web using combinations of *Ouro*, *looped*, *early exit*, *speculative decoding*, *LDLQ*, *feedback*, *rank regression*, *competing logit margins*, *output-weighted SVD*, *prefix kernel ridge*, *spectral leverage*, *draft vocabulary* and *shortlist*. Checked the primary papers linked above, including the closest recent preprints. Reproducible search terms and the evidence trail are in [the source record](Sources.md).

The recorded search can miss concurrent work, non-indexed manuscripts, patents and implementations described under other terminology. It cannot certify first discovery. The criteria are the numerical operator, data available at the time of the decision, estimator or guarantee, and the work actually bypassed. A different rank alone does not establish a new method. The summaries describe this campaign's interpretation and do not imply endorsement by any cited author.
