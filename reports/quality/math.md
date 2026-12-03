# Quality pass: `math` track

File: `content_src/math.py` (id prefix `math-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02.
Validation: `python tools/build.py content_src/math.py` reports **28 items, 14 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 22 | 28 (limit 18-29) |
| code | 12 (55%) | 14 (50%) |
| recall | 4 | 5 |
| math | 6 | 8 |
| intuition | 0 | 0 |
| puzzle | 0 | 1 |

- 19 existing items kept with ids unchanged. 3 removed: one merge and two cross-track duplicates. 9 added, each scoring at least 20/25.
- 2 kept items edited for concrete flaws: math-ridge-closed-form was refocused (cross-track duplicate), and math-lu-solve absorbed the removed determinant item.
- New concept label **Structured & randomized methods** (Kronecker, circulant/FFT, stochastic trace estimation). It was a standard sub-topic with no coverage.

## Counts by concept

| concept | before | after | added | removed |
|---|---|---|---|---|
| Matrix basics | 2 | 3 | math-norms-lipschitz | |
| Linear systems | 3 | 4 | math-sherman-morrison-solve, math-condition-number | math-det-elimination (merged) |
| Decompositions | 2 | 3 | math-psd-closure | |
| Eigen & SVD | 3 | 5 | math-procrustes, math-puzzle-tridiagonal-det | |
| Least squares & projections | 3 | 3 | | |
| Matrix calculus | 4 | 3 | | math-finite-diff-grad |
| Optimization | 5 | 4 | | math-gd-conditioning |
| Structured & randomized methods (new) | - | 3 | math-hutchinson-trace, math-kron-matvec, math-circulant-dft | |

Every concept has at least 3 items.

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | MIT 18.065 (Strang), Spring 2018, all problem sets https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/pages/assignments/ | The best source for this track (ML-oriented linear algebra). Gave Procrustes (L34), Sherman-Morrison two-solve trick (L14), norms and $\|AB\|_F$ (L8, I.11), $\|A^{-1}\|_2$ (L7), $nI - \mathbf 1\mathbf 1^\top$ PSD and congruence (L13, L16), circulants and DFT (L31-32), randomized sampling probabilities (L13), MDS from distances (L33), interlacing and Sylvester equations (rejected) |
| S2 | MIT 18.06 Fall 2006 final, quiz 2 and quiz 3 solutions https://web.mit.edu/18.06/www/Fall06/examsF06.html | Tridiagonal determinant recurrence (final Q9), cyclic permutation eigenvalues (Q7), Rayleigh quotient, four subspaces, QR/projection (mostly N = 1 against existing items) |
| S3 | Deisenroth, Faisal, Ong, *Mathematics for Machine Learning*, ch. 4-5 exercises https://mml-book.github.io/ | Determinant, eigenspace and chain-rule drills. Low R; all duplicates or rejected |
| S4 | C. Musco, UMass CS614 lecture 12 (Hutchinson's estimator) https://people.cs.umass.edu/~cmusco/CS614S24/slides/lecture12/lecture12Compressed.pdf | Unbiasedness and the exact Rademacher variance $\sum_{i<j}(A_{ij} + A_{ji})^2$, the Chebyshev sample count $2/(\delta\epsilon^2)$, and Hanson-Wright |
| S5 | Wikipedia reference pages, used to check identities and as link chips: Orthogonal Procrustes problem, Kronecker product, Sherman-Morrison formula, Woodbury identity, Matrix determinant lemma, Condition number, Schur product theorem, Circulant matrix | Identity checks |
| S6 | arXiv abstracts checked via export.arxiv.org for every new paper link | 2010.09649 (Hutch++), 1810.01367 (FFJORD), 1503.05671 (K-FAC), 1802.05957 (spectral normalization) |

Note on S2: the posted 18.06 solution to final Q9 uses $D_n = 3D_{n-1} + 2D_{n-2}$ and gets $D_5 = 207$. The cofactor sign makes it $-2$, so $D_n = 2^{n+1} - 1$ and $D_5 = 63$ (checked numerically). Our puzzle uses the corrected recurrence.

## Judge: existing items (R relevance, D depth, C clarity, N novelty across all tracks, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| math-matmul-loops | code | 2 | 2 | 5 | 4 | 5 | 18 | keep |
| math-det-elimination | code | 3 | 2 | 5 | 2 | 5 | 17 | **remove**: same elimination as math-lu-solve (N = 2); content merged |
| math-inverse-gauss-jordan | code | 2 | 3 | 5 | 3 | 5 | 18 | keep |
| math-lu-solve | code | 4 | 3 | 5 | 4 | 5 | 21 | keep (merge target) |
| math-cholesky-pd | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| math-power-iteration | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| math-qr-mgs | code | 3 | 4 | 5 | 4 | 5 | 21 | keep |
| math-low-rank-svd | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| math-projection-colspace | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| math-finite-diff-grad | code | 4 | 2 | 5 | 2 | 5 | 18 | **remove**: N = 2 against dl-grad-check (same central-difference loop, plus relative error); the dl pass also recommends that dl own gradient checking |
| math-softmax-jacobian | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| math-newton-1d | code | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| math-svd-vs-eig | recall | 5 | 4 | 4 | 5 | 5 | 23 | keep |
| math-rank-nullity | math | 3 | 2 | 5 | 5 | 5 | 20 | keep |
| math-matrix-calculus-identities | math | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| math-ridge-closed-form | math | 4 | 3 | 5 | 2 | 5 | 19 | keep, **refocused** (N 2 -> 4): the SVD-shrinkage half duplicated ml-ridge-svd-shrinkage and ml-least-squares-gaussian-mle |
| math-vjp-jacobian-transpose | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| math-maxent-lagrange | math | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| math-kkt-conditions | recall | 4 | 3 | 4 | 3 | 5 | 19 | keep (ownership note below) |
| math-convexity-jensen | recall | 4 | 3 | 4 | 3 | 5 | 19 | keep (ELBO part is a one-line application; generative owns the ELBO) |
| math-gd-conditioning | math | 4 | 4 | 5 | 1 | 5 | 19 | **remove**: convergence rates belong to optimization, which already has opt-gd-quadratic-iters, opt-puzzle-optimal-step-rate ($2/(L+\mu)$, $(\kappa-1)/(\kappa+1)$) and opt-puzzle-heavy-ball-rate |
| math-min-norm-implicit-bias | math | 4 | 5 | 5 | 4 | 5 | 23 | keep |

Near-duplicate pairs inside the track, kept on purpose:
- math-inverse-gauss-jordan / math-lu-solve. Both use elimination, but they differ in the output (inverse vs factor-and-solve) and in the singularity rule.
- math-power-iteration / math-norms-lipschitz. The second cites one-step power iteration for spectral normalization in prose only.

## Judge: web candidates (45 collected, 9 added)

"dup" means an existing item covers it (N = 1-2). "xtrack" means another track owns it.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C01 | Orthogonal $Q$ minimizing $\|X - YQ\|_F$ (Procrustes), with the rotation-only variant | S1 L34 | 4 | 4 | 5 | 5 | 5 | 23 | **add** math-procrustes |
| C02 | Solve $(A - uv^\top)y = b$ with two solves using $A$ | S1 L14 | 3 | 4 | 5 | 5 | 5 | 22 | **add** math-sherman-morrison-solve |
| C03 | $(I - uv^\top)^{-1}$ via the geometric series | S1 L14 | 2 | 3 | 4 | 3 | 5 | 17 | folded into C02 |
| C04 | $\|A^{-1}\|_2$ and $\|A^{-1}\|_F$ from singular values | S1 L7 | 3 | 2 | 5 | 3 | 5 | 18 | folded into C06 |
| C05 | Closest rank-1 approximations | S1 L7 | 4 | 2 | 5 | 1 | 5 | 17 | dup math-low-rank-svd |
| C06 | Condition number, perturbation bound, normal equations vs QR, digits lost | S1 L7, S5 | 4 | 4 | 4 | 5 | 5 | 22 | **add** math-condition-number |
| C07 | Prove $\|AB\|_F \le \|A\|_F\|B\|_F$ | S1 L8 | 3 | 3 | 5 | 4 | 5 | 20 | merged into C08 |
| C08 | Spectral/Frobenius/nuclear norms, Lipschitz bound of an MLP, spectral normalization | S1 I.11, S6 | 4 | 4 | 4 | 4 | 5 | 21 | **add** math-norms-lipschitz |
| C09 | $\ell_1$, $\ell_2$, $\ell_\infty$ norm inequalities | S1 L8 | 2 | 2 | 5 | 4 | 5 | 18 | reject |
| C10 | $nI - \mathbf 1\mathbf 1^\top$ is PSD | S1 L13 | 3 | 3 | 5 | 4 | 5 | 20 | merged into C11 |
| C11 | PSD tests and closure ($C^\top SC$, Hadamard, Schur complement); kernels | S1 L16, S5 | 4 | 4 | 4 | 5 | 5 | 22 | **add** math-psd-closure |
| C12 | Optimal sampling probabilities for randomized matrix multiplication | S1 L13 | 3 | 4 | 5 | 3 | 5 | 20 | folded into the math-hutchinson-trace answer (N = 3: same optimum as prob-is-variance-blowup's $q^* \propto |f|p$) |
| C13 | Hutchinson trace estimator: unbiasedness, variance, probes needed | S4 | 4 | 4 | 4 | 5 | 5 | 22 | **add** math-hutchinson-trace |
| C14 | Circulant eigenvalues are the DFT; circulants commute | S1 L31-32 | 3 | 4 | 4 | 5 | 5 | 21 | **add** math-circulant-dft |
| C15 | Eigenvalues of the cyclic permutation; $\det(C + I)$, $\det(C + 2I)$ | S2 final Q7 | 2 | 3 | 5 | 3 | 5 | 18 | folded into C14 |
| C16 | Kronecker vec trick, Kronecker solve (K-FAC, separable GPs) | S5, S6 | 3 | 4 | 5 | 5 | 5 | 22 | **add** math-kron-matvec |
| C17 | Tridiagonal determinant via a recurrence and companion eigenvalues | S2 final Q9 | 2 | 3 | 5 | 5 | 5 | 20 | **add** math-puzzle-tridiagonal-det |
| C18 | Distance matrix to Gram matrix to points (classical MDS) | S1 L33 | 3 | 4 | 4 | 5 | 4 | 20 | not added (size budget; lowest R among the 20+ candidates) |
| C19 | Cost of $A(A^\top A)$ vs $(AA^\top)A$ | S1 L27 | 3 | 2 | 5 | 3 | 5 | 18 | reject (associativity trick is in tf linear attention) |
| C20 | Eigenvalue interlacing under PSD updates | S1 L15-16 | 2 | 3 | 4 | 5 | 4 | 18 | reject |
| C21 | Sylvester equation for the Hilbert matrix | S1 L17 | 1 | 3 | 4 | 5 | 4 | 17 | reject |
| C22 | KKT saddle matrix has $n$ positive and $n$ negative eigenvalues | S1 L18 | 2 | 4 | 4 | 4 | 4 | 18 | reject (optimization) |
| C23 | Rayleigh quotient is maximized by the top eigenvector | S2 final Q5, S1 L6 | 4 | 2 | 5 | 2 | 5 | 18 | dup ml-pca-variance-reconstruction, math-power-iteration |
| C24 | Multiplier as sensitivity: $\partial F^*/\partial b = -\lambda$ | S1 L24 | 3 | 3 | 4 | 3 | 5 | 18 | reject (optimization duality) |
| C25 | Gradient descent on least squares | S1 L22 | 3 | 2 | 5 | 1 | 5 | 16 | xtrack optimization |
| C26 | Projection onto a convex set is non-expansive | S1 L23 | 3 | 3 | 4 | 2 | 5 | 17 | xtrack optimization |
| C27 | RREF from special solutions; four subspaces | S2 final Q1, Q3 | 2 | 2 | 5 | 1 | 5 | 15 | dup math-rank-nullity |
| C28 | $A^\top A$ invertible iff independent columns; left inverse | S2 final Q4 | 3 | 2 | 5 | 1 | 5 | 16 | dup math-rank-nullity |
| C29 | Gram-Schmidt on two vectors, $P = QQ^\top$ | S2 final Q6, S1 II.2 | 3 | 2 | 5 | 1 | 5 | 16 | dup math-qr-mgs, math-projection-colspace |
| C30 | Least-squares projection matrix by hand | S2 final Q8, S1 L10 | 3 | 1 | 5 | 1 | 5 | 15 | dup |
| C31 | Inverse of an upper-triangular matrix | S2 final Q2 | 2 | 2 | 5 | 3 | 5 | 17 | reject |
| C32 | All singular values 1 implies orthogonal | S2 quiz 3 Q1 | 3 | 2 | 5 | 3 | 5 | 18 | folded into math-procrustes (polar factor) |
| C33 | $A^{1001} = A$; diagonal of $e^{At}$ | S2 quiz 3 Q2 | 2 | 2 | 5 | 4 | 5 | 18 | reject |
| C34 | Solve $Ax = b$ in an orthonormal eigenbasis | S2 quiz 3 Q3 | 3 | 2 | 5 | 2 | 5 | 17 | dup |
| C35 | Determinants by Laplace/Sarrus | S3 4.1-4.2 | 1 | 1 | 5 | 2 | 5 | 14 | reject |
| C36 | Eigenspaces; diagonalizable vs invertible | S3 4.3-4.5 | 2 | 2 | 5 | 3 | 5 | 17 | reject |
| C37 | Gradient of $\mathrm{tr}(AXB)$ | S3 5.6 | 3 | 2 | 5 | 1 | 5 | 16 | dup math-matrix-calculus-identities |
| C38 | Chain-rule gradient of a Gaussian exponent | S3 5.8 | 3 | 2 | 5 | 2 | 5 | 17 | dup |
| C39 | Chain rule through a reparameterized sample | S3 5.9 | 3 | 3 | 4 | 2 | 5 | 17 | xtrack bayes/generative |
| C40 | Woodbury identity | S5 | 4 | 3 | 5 | 3 | 5 | 20 | merged into refocused math-ridge-closed-form |
| C41 | Matrix determinant lemma | S5 | 3 | 2 | 5 | 3 | 5 | 18 | folded into math-sherman-morrison-solve |
| C42 | Johnson-Lindenstrauss random projections | general | 3 | 3 | 4 | 3 | 4 | 17 | reject (ml-curse-of-dimensionality covers near-orthogonality) |
| C43 | Cosine of random vectors ~ $1/\sqrt d$ (puzzle) | general | 3 | 2 | 5 | 2 | 5 | 17 | dup ml-curse-of-dimensionality |
| C44 | Randomized SVD (range finder) | general | 3 | 4 | 4 | 3 | 5 | 19 | not added (in math-low-rank-svd's answer; size budget) |
| C45 | Householder QR | general | 2 | 3 | 5 | 2 | 5 | 17 | dup math-qr-mgs answer |

## Removed items

| id | reason |
|---|---|
| math-det-elimination | Scored 17 with N = 2. It runs the same partial-pivot elimination as math-lu-solve, where the determinant is a by-product. Its unique content (slogdet, log-dets in flows and GPs, "det is a bad singularity test") moved into math-lu-solve's answer. |
| math-finite-diff-grad | N = 2 against dl-grad-check, the same central-difference checker plus a relative-error metric. Gradient checking is backprop tooling (dl). The h-tradeoff content is already in dl-grad-check's answer. |
| math-gd-conditioning | N = 1. Convergence rates are owned by optimization, which covers the derivation in opt-gd-quadratic-iters, the optimal step and contraction in opt-puzzle-optimal-step-rate, and momentum in opt-puzzle-heavy-ball-rate / opt-heavy-ball-vs-nesterov. |

## Merged items

| from | into | what moved |
|---|---|---|
| math-det-elimination | math-lu-solve | $\det A = (-1)^{\#\text{swaps}}\prod U_{ii}$, slogdet, log-det uses, $\det(0.1I_{100})$ example |
| C03, C41 (web) | math-sherman-morrison-solve | geometric-series derivation, matrix determinant lemma |
| C04, C07, C10, C15, C32 (web) | math-condition-number, math-norms-lipschitz, math-psd-closure, math-circulant-dft, math-procrustes | folded into the answers |
| C40 (web) | math-ridge-closed-form | Woodbury derivation as the generalization of push-through |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| math-procrustes | code (medium) | Eigen & SVD | https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/pages/assignments/ (L34) | 23 |
| math-hutchinson-trace | code (medium) | Structured & randomized methods | https://people.cs.umass.edu/~cmusco/CS614S24/slides/lecture12/lecture12Compressed.pdf | 22 |
| math-kron-matvec | code (medium) | Structured & randomized methods | https://en.wikipedia.org/wiki/Kronecker_product | 22 |
| math-sherman-morrison-solve | code (medium) | Linear systems | 18.065 problem sets (L14) | 22 |
| math-condition-number | math | Linear systems | 18.065 problem sets (L7) + Wikipedia | 22 |
| math-psd-closure | recall | Decompositions | 18.065 problem sets (L13, L16) | 22 |
| math-norms-lipschitz | math | Matrix basics | 18.065 problem sets (L8, I.11) | 21 |
| math-circulant-dft | math | Structured & randomized methods | 18.065 problem sets (L31-32) | 21 |
| math-puzzle-tridiagonal-det | puzzle | Eigen & SVD | https://web.mit.edu/18.06/www/Fall06/final-sols-1806-F06.pdf (Q9, corrected) | 20 |

Every added item has a `source` field and a link chip, either to the source or to a stable reference page (Wikipedia, arXiv, the 18.06 exam page). The UMass slides got no chip of their own; the Hutchinson item links Hutch++ and FFJORD on arXiv instead.

**Code-item tests:** every new code item has 2 visible and 4 hidden tests. Expected values come from independent computations:
- math-procrustes: hand-computed polar factor of $\begin{psmallmatrix}1&2\\2&1\end{psmallmatrix}$ (reflection $\begin{psmallmatrix}0&1\\1&0\end{psmallmatrix}$, err 2; rotation $I$, err $\sqrt8$); recovery of a known rotation; brute-force grid over 60k 2-D rotation angles for the Kabsch case.
- math-hutchinson-trace: a diagonal matrix gives the exact trace with zero stderr for any probes; an einsum re-evaluation of the specified probes; the closed-form Rademacher variance $\sum_{i<j}(A_{ij} + A_{ji})^2$ checks both mean and stderr, for symmetric and non-symmetric $A$; matvec call counting.
- math-kron-matvec: `np.kron(A, B) @ x` and `np.linalg.solve(np.kron(A, B), x)` on small cases; blockwise $d_i\,Bx_i$ products for $300\times300$ and $200\times200$ factors, where forming the Kronecker product would need 60 GiB.
- math-sherman-morrison-solve: hand calculation; a dense `np.linalg.solve(A + outer(u, v), b)`; the residual of a $10^6$-dimensional diagonal-plus-rank-one system; solver call counting; two exactly singular updates.

**Mutation tests** (planted bugs, each confirmed to fail at least one test):

| item | planted bug | failing tests |
|---|---|---|
| math-procrustes | $R = VU^\top$ (transposed) | 2, 3, 4, 5 |
| math-procrustes | $M = B^\top A$ | 2, 3, 4, 5 |
| math-procrustes | Kabsch fix flips the first column, not the last | 1, 4 |
| math-procrustes | `allow_reflection` ignored | 1, 4, 5 |
| math-hutchinson-trace | Gaussian probes | 0, 1, 3 |
| math-hutchinson-trace | stderr with `ddof=0` | 1, 3 |
| math-hutchinson-trace | stderr without $1/\sqrt m$ | 1, 3, 4, 5 |
| math-hutchinson-trace | $\{0,1\}$ probes | 0, 1, 3, 4, 5 |
| math-kron-matvec | $AXB$ (no transpose) | 1, 3, 5 |
| math-kron-matvec | column-major reshape | 0-4 |
| math-kron-matvec | solve uses $B^{-1}$ instead of $B^{-\top}$ | 2, 4 |
| math-kron-matvec | forms `np.kron` explicitly | 2, 3, 4 (out of memory) |
| math-sherman-morrison-solve | `+` instead of `-` in the correction | 0, 2, 3, 5 |
| math-sherman-morrison-solve | denominator $1 - v^\top z$ | 1-5 |
| math-sherman-morrison-solve | a third `solve_A` call | 2 |
| math-sherman-morrison-solve | no singularity check | 1, 4 |

**Puzzle verification:** $D_{10} = 2047$ was checked with `np.linalg.det` for $n = 2, 3, 5, 10$ and against the product of the closed-form eigenvalues $3 + 2\sqrt2\cos(k\pi/11)$. Numeric claims in the new text items were also checked numerically:
- $\kappa(\text{Hilbert}_7) = 4.75\times10^8$;
- $I + P + P^2 + P^3$ has eigenvalues $\{4, 0, 0, 0\}$;
- circulant eigenvalues equal `np.fft.fft(c)`, and $Cx$ equals the FFT convolution.

## Edited kept items (concrete flaws only)

| id | flaw | fix |
|---|---|---|
| math-ridge-closed-form | Half the item (SVD shrinkage factor, conditioning) duplicated ml-ridge-svd-shrinkage, and the $\lambda$-from-priors view lives in ml-least-squares-gaussian-mle (N = 2). | Refocused on the matrix identities: push-through proof, dual (kernel) form, cost choice, the $\lambda \to 0$ limits in both regimes (OLS vs min-norm), and Woodbury. Title, prompt, answer and key points rewritten; id unchanged. |
| math-lu-solve | (merge target) | Answer gained the determinant/slogdet paragraph from math-det-elimination. |

All other kept items were re-read against the new items; no factual errors were found.

## Concepts that were missing (now filled)

- **Structured matrices and randomized linear algebra** (new concept): Kronecker identities (K-FAC/Shampoo), circulant/FFT convolution, Hutchinson trace estimation (Hessian trace, FFJORD divergence, log-det).
- **Numerical conditioning**: mentioned in passing in 5 answers but never asked. Now covered by math-condition-number.
- **Rank-one updates and Woodbury**: math-sherman-morrison-solve, plus the refocused ridge item.
- **Positive (semi)definiteness as a topic**: only Cholesky existed. Now math-psd-closure covers tests, closure rules and kernel validity.
- **Matrix norms and Lipschitz bounds**: math-norms-lipschitz.
- **Procrustes / polar decomposition** (embedding alignment, Kabsch; the object Muon approximates): math-procrustes.
- **Puzzles**: the track had none. Added one checkable 18.06 classic.
- Not added, by scope rule: convergence rates and momentum (optimization), gradient checking (dl).

## Cross-track duplicates and ownership notes

- **optimization**:
  - math-gd-conditioning was removed as a duplicate of opt-gd-quadratic-iters, opt-puzzle-optimal-step-rate and opt-puzzle-heavy-ball-rate.
  - math-kkt-conditions is the only general KKT statement (stationarity, feasibility, complementary slackness, LICQ/Slater) in the app; optimization has LP-specific KKT (opt-lp-kkt-certificate, opt-lp-qp-duals) and opt-lagrange-duality. By the ownership rule KKT belongs to optimization; kept here because no other copy exists. The optimization pass may want to adopt it.
  - math-newton-1d's optimization paragraph overlaps opt-newton-quasi-natural in prose only; the item itself is 1-D root finding.
- **dl**: math-finite-diff-grad was removed in favour of dl-grad-check (dl owns gradient checking). math-vjp-jacobian-transpose (concept) and dl-autograd-engine (implementation) are a deliberate pair.
- **ml**: ml-ridge-svd-shrinkage owns the SVD view of ridge; math-ridge-closed-form now covers only push-through and Woodbury. math-min-norm-implicit-bias supports ml-double-descent (different question).
- **generative**: math-convexity-jensen part (b) derives the ELBO by Jensen in one line; gen-elbo-derivation owns the ELBO. Kept as a one-line application of Jensen.
- **inference**: math-matmul-loops' arithmetic-intensity paragraph overlaps inf-prefill-vs-decode in prose only.

## Protocol notes

- MIT 18.065 was by far the highest-yield source: 7 of 9 additions trace to it. It is linear algebra written for ML (norms, low rank, randomization, Procrustes, circulants). 18.06 exams and the MML exercises were mostly N = 1 drills, useful only as relevance checks.
- Puzzles are a poor fit for this track. Most linear-algebra "puzzles" are drills (R ≤ 2); one well-posed classic was added.
- Every rejected candidate scored ≤ 18, or N ≤ 2, or was a ≥ 19 candidate left out by the size limit (C18, C44).
