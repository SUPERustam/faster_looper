# What the linear algebra changes

Ouro evaluates the same stack four times. Denote the 2,048-dimensional states at a given position by $h_1,\ldots,h_4$ and the 49,152-row output matrix by $W$. Four evaluations create several chances to predict the final winner before it is known. In a verified decoder an incorrect early token costs work. A more accurate early prediction can recover that work without changing the model.

The [inherited schedule](https://github.com/SUPERustam/faster_looper/blob/35ddf0c2c9120b33d0819335bf963551a5507aae5b9c9382906901d8eb0ef76f/experiments/ouro-depth/METHODS.md) processes several positions at different depths with shared weights. A wave is one sweep through the recurrent stack for its active positions. A draft can be revised as a position advances. When the verified predecessor disagrees with a provisional input, dependent speculative state must be discarded or repaired. Only computations that make **no final emission** can use one of the approximate readouts. Mixed waves with a final emission keep the full readout. The approximations below do not change the network weights used to produce verified outputs.

| Method and course connection | Matrix or system | Work it seeks to remove | Cost that can erase the gain |
|---|---|---|---|
| LDL feedback, lectures 2, 3, 5 | 2,048 × 2,048 activation moment | Half the weight bytes per eligible draft readout, plus fewer guesses lost to rounding | Factorization and packing offline, scales and unpacking online |
| Isotropic rank truncation, lectures 4, 8, 13 | Whitened cross-moment from pass three to four | Fewer speculative corrections | A dense state transform on mixed-depth singletons or alternate stored weights for batch four |
| Two-sided projection, lectures 4, 5, 8, 13 | Same cross-moment in a final-token metric | Fewer wrong winners at narrow margins | Extra output metric and basis fit offline. Same runtime form as the isotropic variant |
| Prefix kernel ridge, lectures 5, 11, 12 | 64 × 64 regularized kernel per sequence and relevant depth | Fewer corrections using examples from this prompt | Restore the last prefill layer, form the kernel, solve and apply the update per request |
| Vocabulary leverage, lectures 3, 4, 13 | Right singular space of a 5,376 × 49,152 matrix | Half the output rows on eligible draft waves | Matrix construction and randomized SVD offline, ID remapping and extra replays online |

The [small identity checks](check_math.py) use NumPy and float64 to check the following algebra independently. They do not measure decoder speed or establish floating-point equivalence. The [full benchmark code](src/course_nla/frozen_time.py) times the complete implemented paths.

## Feedback rounding

Take $X$ to contain the first three pass states. For a state from depth $d$, define $a=d(1+3c/(1+g))$ using its early top-two gap $g$ and an indicator $c$ of agreement with the fourth-pass choice on calibration data. Let $G_0=X^T\mathrm{diag}(a)X/\sum a$ and $G=G_0+0.03\,\mathrm{mean}(\mathrm{diag}\,G_0)I$. A reversed Cholesky gives $G=U D U^T$ for unit upper triangular $U$ and positive diagonal $D$.

For weight error $E$, the weighted squared error is $\mathrm{tr}(EGE^T)=\|EU D^{1/2}\|_F^2$. A column can offset the effect of earlier rounding errors using $U$. The input scale for each weight row is its absolute maximum divided by 127, with a floor for a zero row. The [implementation](src/course_nla/rounding.py) rounds each normalized coordinate with accumulated feedback and clips to signed magnitudes up to 127. Nearest rounding at identical scales distinguishes this choice from the savings available to ordinary packed INT8. The kernel loads INT8, promotes the weights for a BF16 product and scales after FP32 accumulation.

## The two rank objectives

Put $X=h_3$ and $D=h_4-h_3$ in row form with $n$ samples. Fit the correction $A$ by minimizing

$$\frac{1}{n}\|(XA-D)F\|_F^2+\lambda\|AF\|_F^2,\qquad \operatorname{rank}(A)\le128.$$

Write $LL^T=X^TX/n+\lambda I$, where $\lambda$ is 0.1 times the average diagonal of the unregularized input moment. With $H=X^TD/n$, completing the square gives an ordinary Frobenius approximation to $T=L^{-1}HF$. If $T_r$ is the best rank-$r$ approximation, the optimizer is $L^{-T}T_r F^{-1}$. With a nonsingular $F$, the full-rank solution is independent of the right metric. The code uses triangular solves and a randomized estimate of the right singular basis with 24 extra columns and three power iterations. Its approximation is not promised to attain the optimum.

For the isotropic fit $F=I$. For the two-sided fit, take $w_a,w_b$ from the highest two logits of pass four in each calibration example. Form $B_0$ as the mean of $(w_a-w_b)(w_a-w_b)^T/(1+g)$ with the **final** gap $g$. Set $FF^T=B_0/\mathrm{mean}(\mathrm{diag}\,B_0)+0.1I$. Fitting near likely decision boundaries can help if small changes there rescue a draft.

At runtime the proposal uses $h_3(I+0.5A)$. At batch four the expression can be folded into $W(I+0.5A)^T$ before decoding. Both forms agree in exact arithmetic. BF16 rounding can change the provisional result. The stored correction is dense. Rank is a statistical restriction here and does not directly reduce the size of the deployed multiplication. See [the fit](src/course_nla/rival_map.py) and [the two deployed forms](src/course_nla/third.py).

## A solve only where one is justified

Normalized rows $z_i$ of a depth-specific prefix bank define $K_{ij}=(z_i^Tz_j)^2$. This Gram matrix of tensor squares is positive semidefinite even with repeated rows. Adding $0.1I$ makes it SPD. With normalized inputs the spectrum of the 64 × 64 shifted matrix is contained in $[0.1,64.1]$ in real arithmetic. This is a conservative interval. It is not a spectrum for the transformer.

The [frozen method](src/course_nla/kernel_head.py) precomputes $A=(K+0.1I)^{-1}D$ during prefill with a small FP32 elimination kernel, where the 64 rows of $D$ are the fourth-minus-early changes. An incoming state with similarity vector $k$ receives $0.5k^T A$. Normalized voting uses $0.5k^T D/\sum k_i$ with a denominator floor. Both methods pay for producing the whole prefix bank. A small error in the inverse checks numerical implementation. It does not say whether $D$ predicts future corrections.

The [separate PCG screen](src/course_nla/prefix_krylov.py) used a recycled space built only from known prefix right-hand sides. In the [second validation set](evidence/826ac669-dda0-4955-b01a-96b7b6d144f5/result.json), four iterations with both the Nyström preconditioner and recycling reduced median relative residuals from 0.0385, 0.0328 and 0.0376 to 0.0256, 0.0215 and 0.0244. With the same iteration count the Nyström preconditioner alone increased these to 0.1902, 0.2007 and 0.1903. A better residual alone is insufficient to save a wave. Direct elimination was the preselected kernel finalist. The validation-only iterative alternatives stayed outside the timing comparison.

**Why no Richardson or Chebyshev guarantee for recurrent depth?** If consecutive differences $u,v,w$ obeyed $v=Au$ and $w=Av$ for one self-adjoint $A$, then $u^Tw=v^Tv$. The [earlier diagnostic](https://github.com/SUPERustam/faster_looper/blob/35ddf0c2c9120b33d0819335bf963551a5507aae5b9c9382906901d8eb0ef76f/experiments/ouro-depth/METHODS.md#richardson-and-chebyshev) found median ratios near −0.05 in all three workloads. A symmetric scalar-interval argument would miss this behavior. The goal is the fourth iterate, not convergence to a fixed point. Even on the positive shifted prefix problem, introducing iterations must buy something beyond direct elimination and simple voting.

## Choosing vocabulary rows

Make a matrix $P$ of the elementwise square roots of early token probabilities. Ordinary token mass is the squared column norm. With rank-$128$ right singular vectors $V$, the alternative uses $\ell_i=\|V_{i,:}\|_2^2$. The sum of leverages is 128 up to numerical error. Unlike raw mass the score does not weight directions by their singular values. It can therefore preserve unusual directions while discarding likely winners. [Fit](src/course_nla/leverage.py) and [packing](src/course_nla/row_lists.py) keep the top 24,576 rows in increasing token-ID order. A tie inside the subset then resolves to the smallest retained token ID. Excluded winners are possible, so verification is essential.

## Limits of the guarantee

In real arithmetic, causality and full verification preserve the greedy sequence by induction when all dependencies of an emitted token match the accepted prefix and all speculation outside it is discarded or repaired. A proposed ID need not be correct. In BF16, changed reduction order, masks or cache layout could violate the premises. The stage guard checks unused attention-slot safety. It does not certify every floating-point operation. A rejected request recomputes from the prefilled cache. Audits that request a trace fail on an unsafe guard so that failures remain visible. Ordinary requests, including timed ones, pay for recovery. See [held-out checks](Quality.csv), [fault injections](Stress.csv), [the guard](src/campaign/fused_guard.py) and [the recovery test](src/course_nla/stress_frozen.py).
