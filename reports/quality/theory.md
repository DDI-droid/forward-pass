# Quality pass: `theory` track

File: `content_src/theory.py` (id prefix `thy-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02/03.
Validation: `python tools/build.py content_src/theory.py` reports **35 items, 9 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 28 | 35 (limit 23-37) |
| code | 8 (29%) | 9 (26%) |
| recall | 9 | 10 |
| math | 7 | 11 |
| intuition | 2 | 2 |
| puzzle | 2 | 3 |

- 26 existing items kept with their ids unchanged. 2 removed (duplicates, merged into kept items). 9 added, each scoring at least 21/25.
- 2 kept items edited as merge targets (thy-rademacher-bound, thy-compression-prediction). The other 24 kept items were fact-checked; no errors found.
- Three new concepts: Concentration, Stability, Expressivity & approximation (2 items each).

## Counts by concept

| concept | before | after | added | removed |
|---|---|---|---|---|
| PAC learning | 5 | 5 | | |
| VC dimension | 2 | 2 | | |
| Rademacher & uniform convergence | 3 | 3 | thy-two-layer-rademacher | thy-invent-rademacher |
| Concentration (new) | - | 2 | thy-hoeffding-chernoff, thy-tail-bounds | |
| Stability (new) | - | 2 | thy-ridge-stability, thy-invent-stability | |
| Generalization in deep learning | 4 | 4 | | |
| Expressivity & approximation (new) | - | 2 | thy-universal-approximation, thy-sawtooth-depth-puzzle | |
| Lower bounds | 3 | 4 | thy-le-cam-coin | |
| Entropy & mutual information | 4 | 5 | thy-infonce-mi-bound | |
| Data processing & bottlenecks | 3 | 3 | | |
| Coding & compression | 4 | 3 | | thy-ce-kl-perplexity |

Every concept has at least 2 items. The core ones (PAC, entropy/MI, lower bounds, DL generalization) have 4-5.

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | Tengyu Ma, CS229M/STATS214 lecture notes (2022) https://tselilschramm.org/mltheory/ma.pdf | syllabus map: concentration (ch. 3), covering/Dudley, margin theory, l1 vs l2 linear classes, two-layer net Rademacher (§5.3), ERM asymptotics (ch. 2), implicit regularization, online learning |
| S2 | RTG learning-theory practice set https://lowrank.github.io/rtg-mfdl/lectures/03-learning-theory/PRACTICE/ | 8 problems: Hoeffding lemma + Chernoff, Sauer-Shelah, ridge uniform stability, Massart, two-layer ReLU Rademacher via contraction, Radon/halfspaces, Donsker-Varadhan, benign overfitting; 3 coding tasks |
| S3 | Duchi, Lecture Notes on Statistics and Information Theory https://web.stanford.edu/class/stats311/lecture-notes.pdf | Le Cam two-point method, Bernoulli mean example (§8.3), Pinsker exercise 2.19, Fano/Assouad |
| S4 | Poole et al. 2019 https://arxiv.org/abs/1905.06922; McAllester & Stratos https://arxiv.org/abs/1811.04251; MINE https://arxiv.org/abs/1801.04062; CPC https://arxiv.org/abs/1807.03748; Tschannen et al. https://arxiv.org/abs/1907.13625 | MI variational bounds, InfoNCE cap, O(ln N) limit |
| S5 | Hardt, Recht & Singer https://arxiv.org/abs/1509.01240; Bousquet & Elisseeff (JMLR 2002) https://www.jmlr.org/papers/v2/bousquet02a.html | uniform stability, SGD stability bound |
| S6 | Telgarsky https://arxiv.org/abs/1602.04485; Eldan & Shamir https://arxiv.org/abs/1512.03965 | depth separation |
| S7 | Search hits used only to check relevance: Cornell CS3780 lec. 17, CMU 10-701 lec. 21, Oxford SLT notes (Kanade), NeurIPS 2018 SLT tutorial | confirmed VC/Rademacher/PAC-Bayes/stability as the standard interview-level syllabus |
| S8 | Chip Huyen ML Interviews Book §8.1.2 https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html | no theory questions (classical ML only); relevance signal only |

Not usable: the SSBD book PDF host (cs.huji.ac.il) returned an error page to curl, so SSBD was used only for remembered chapter references (Thm 5.1 NFL, ch. 13 stability constants) and was checked against S2/S5. Cover & Thomas was not fetched, so no candidate from it was added.

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| thy-rademacher-finite | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| thy-vc-dichotomies | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| thy-pac-sample-sizes | code | 4 | 2 | 5 | 3 | 5 | 19 | keep |
| thy-mi-joint-table | code | 4 | 2 | 5 | 3 | 5 | 19 | keep |
| thy-conditional-mi-xor | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| thy-dpi-markov-chain | code | 3 | 3 | 5 | 3 | 5 | 19 | keep (code twin of the DPI proof) |
| thy-huffman-vs-entropy | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| thy-mdl-markov-order | code | 3 | 4 | 4 | 4 | 5 | 20 | keep |
| thy-pac-realizable-bound | math | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| thy-agnostic-bound | math | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| thy-fundamental-theorem | recall | 4 | 5 | 4 | 4 | 5 | 22 | keep |
| thy-rademacher-bound | math | 5 | 5 | 4 | 4 | 5 | 23 | keep (merge target) |
| thy-invent-rademacher | intuition | 4 | 4 | 4 | 2 | 5 | 19 | **remove** (N=2, merged) |
| thy-invent-occam-bound | intuition | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| thy-no-free-lunch | recall | 4 | 3 | 4 | 4 | 5 | 20 | keep |
| thy-rethinking-generalization | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| thy-implicit-bias-max-margin | math | 5 | 5 | 4 | 5 | 4 | 23 | keep |
| thy-ntk-lazy-regime | recall | 5 | 5 | 4 | 5 | 4 | 23 | keep |
| thy-pac-bayes-flat-minima | recall | 4 | 5 | 4 | 4 | 4 | 21 | keep |
| thy-statistical-vs-computational | recall | 3 | 5 | 3 | 5 | 4 | 20 | keep |
| thy-fano-inequality | math | 3 | 5 | 4 | 4 | 5 | 21 | keep |
| thy-fano-puzzle | puzzle | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| thy-entropy-mi-properties | recall | 4 | 3 | 4 | 4 | 5 | 20 | keep |
| thy-bsc-capacity-puzzle | puzzle | 2 | 2 | 5 | 4 | 5 | 18 | keep |
| thy-data-processing-inequality | math | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| thy-information-bottleneck | recall | 4 | 4 | 4 | 5 | 4 | 21 | keep |
| thy-compression-prediction | recall | 5 | 4 | 4 | 5 | 5 | 23 | keep (merge target) |
| thy-ce-kl-perplexity | math | 5 | 2 | 5 | 2 | 5 | 19 | **remove** (N=2, merged) |

Near-duplicate pairs kept on purpose, because each pairs code with a proof or concept and so tests a different skill: thy-dpi-markov-chain / thy-data-processing-inequality; thy-pac-sample-sizes / thy-pac-realizable-bound + thy-agnostic-bound; thy-fano-inequality / thy-fano-puzzle.

Spot checks on kept items: thy-fano-puzzle's "full inequality gives about 0.31" (numerically 0.306); thy-bsc-capacity-puzzle 1 - h(0.11) = 0.50008; Delétang et al. numbers (43.4% / 16.4% vs PNG 58.5% / FLAC 30.3%); Zhang et al. 2n+d construction; Hanneke 2016; Saxe et al. tanh vs ReLU and full-batch GD claim; Maurer form of the PAC-Bayes bound; Gaussian KL formula in thy-pac-bayes-flat-minima. All are correct.

## Judge: web candidates (50 collected, 9 added)

"dup" means an existing or newly added item already covers it (N = 1-2). "xtrack" means another track owns it.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C01 | Prove Hoeffding via Chernoff + Hoeffding's lemma | S2 P1, S1 ch. 3 | 5 | 4 | 4 | 5 | 5 | 23 | **add** thy-hoeffding-chernoff |
| C02 | Sub-Gaussian variables; proxies add | S1 §3.4 | 4 | 3 | 4 | 4 | 5 | 20 | folded into C01 |
| C03 | Chebyshev vs Hoeffding vs Bernstein sample sizes | S1 §3.2-3.3 | 4 | 4 | 4 | 4 | 5 | 21 | folded into C01 (part c) |
| C04 | Compare tail bounds with the exact binomial tail (code) | S1 ch. 3 | 4 | 3 | 4 | 5 | 5 | 21 | **add** thy-tail-bounds |
| C05 | McDiarmid / bounded differences | S1 §3.5 | 4 | 3 | 4 | 2 | 5 | 18 | dup (thy-rademacher-bound proof) |
| C06 | Prove Sauer-Shelah by induction | S2 P2 | 3 | 4 | 4 | 2 | 5 | 18 | dup (stated in thy-fundamental-theorem, shown in thy-vc-dichotomies) |
| C07 | Ridge regression is O(1/(λn)) uniformly stable | S2 P3 | 4 | 5 | 4 | 5 | 4 | 22 | **add** thy-ridge-stability |
| C08 | Prove Massart's finite-class lemma | S2 P4 | 3 | 3 | 5 | 1 | 5 | 17 | dup thy-rademacher-finite |
| C09 | Two-layer ReLU Rademacher ≤ 2B₁B₂X/√n via contraction | S2 P5, S1 §5.3 | 4 | 5 | 4 | 4 | 4 | 21 | **add** thy-two-layer-rademacher |
| C10 | VC of halfspaces = d+1 via Radon | S2 P6 | 4 | 3 | 5 | 1 | 5 | 18 | dup ml-vc-dimension-generalization |
| C11 | Prove Donsker-Varadhan | S2 P7 | 3 | 4 | 5 | 3 | 5 | 20 | folded into C17 (DV/MINE paragraph) |
| C12 | Benign overfitting: effective-rank conditions | S2 P8 | 4 | 5 | 3 | 2 | 3 | 17 | reject (double descent already in ml and dl; hard to state crisply) |
| C13 | Linear class Rademacher BX/√m | S2 worked ex. | 4 | 3 | 5 | 1 | 5 | 18 | dup thy-rademacher-bound |
| C14 | Numerical McAllester bound for logistic regression | S2 task 3 | 3 | 3 | 3 | 2 | 4 | 15 | dup thy-pac-bayes-flat-minima |
| C15 | Estimate Rademacher with a CNN on random labels | S2 task 2 | 3 | 2 | 2 | 1 | 4 | 12 | dup; not runnable under numpy limits |
| C16 | Random-features double descent | S2 task 1 | 4 | 3 | 4 | 1 | 4 | 16 | xtrack (ml/dl double descent) |
| C17 | InfoNCE ≤ log K and ≤ I(X;Y) | S4 | 5 | 5 | 4 | 5 | 4 | 23 | **add** thy-infonce-mi-bound |
| C18 | MINE / DV estimator bias and variance | S4 | 4 | 4 | 3 | 3 | 4 | 18 | folded into C17 |
| C19 | MI lower bounds are O(ln N) (McAllester-Stratos) | S4 | 4 | 4 | 4 | 3 | 4 | 19 | folded into C17 (part d) |
| C20 | Invent algorithmic stability; SGD stability (Hardt et al.) | S5 | 5 | 5 | 4 | 5 | 4 | 23 | **add** thy-invent-stability |
| C21 | Le Cam two-point: Ω(1/ε²) flips, Ω(1/n) Bernoulli minimax | S3 §8.3 | 5 | 4 | 5 | 5 | 5 | 24 | **add** thy-le-cam-coin |
| C22 | Prove Pinsker via data processing | S3 ex. 2.19 | 3 | 4 | 4 | 3 | 5 | 19 | folded (Pinsker is a step in C21); no gap left |
| C23 | Assouad's lemma | S3 | 2 | 5 | 3 | 4 | 4 | 18 | reject |
| C24 | ERM/MLE asymptotics: excess risk tr(H⁻¹Σ)/2n, d/2n well-specified | S1 ch. 2 | 3 | 4 | 4 | 5 | 4 | 20 | not added: would be a 1-item concept; first candidate for a later pass |
| C25 | Covering numbers and Dudley chaining | S1 §4.6 | 3 | 4 | 3 | 4 | 4 | 18 | reject |
| C26 | l1- vs l2-bounded linear classes (sparse vs dense) | S1 §5.2 | 3 | 4 | 4 | 3 | 5 | 19 | reject (variant of thy-rademacher-bound; no gap) |
| C27 | Margin theory for classification | S1 §5.1 | 4 | 3 | 4 | 2 | 4 | 17 | dup thy-rademacher-bound |
| C28 | All-layer margin bounds | S1 ch. 6 | 3 | 5 | 2 | 4 | 3 | 17 | reject |
| C29 | Strict saddle; all local minima global (PCA, matrix completion) | S1 ch. 8 | 3 | 4 | 3 | 4 | 4 | 18 | reject / xtrack optimization |
| C30 | NTK regime examples | S1 §8.4 | 4 | 4 | 4 | 1 | 4 | 17 | dup thy-ntk-lazy-regime |
| C31 | Zero init gives min-norm in overparameterized regression | S1 §9.1 | 4 | 3 | 5 | 1 | 5 | 18 | dup (math-min-norm-implicit-bias, thy-implicit-bias-max-margin) |
| C32 | Label-noise SGD implicit regularization | S1 §9.5 | 3 | 5 | 3 | 4 | 3 | 18 | reject |
| C33 | Method of moments for Gaussian mixtures | S1 §10.1 | 2 | 4 | 3 | 5 | 4 | 18 | reject |
| C34 | Spectral clustering / SBM | S1 §10.2 | 2 | 4 | 3 | 4 | 4 | 17 | reject |
| C35 | Spectral contrastive loss analysis | S1 §10.3 | 3 | 5 | 3 | 4 | 3 | 18 | reject |
| C36 | Online learning: experts, FTL/FTRL | S1 ch. 11 | 4 | 4 | 4 | 1 | 5 | 18 | xtrack (opt-exponentiated-gradient, opt-ogd-regret) |
| C37 | Universal approximation: statement, limits, Barron | S6 | 4 | 4 | 4 | 5 | 4 | 21 | **add** thy-universal-approximation |
| C38 | Tent-map composition: 2^k pieces vs one hidden layer | S6 | 3 | 4 | 5 | 5 | 5 | 22 | **add** thy-sawtooth-depth-puzzle |
| C39 | 3-layer vs 2-layer separation (Eldan-Shamir) | S6 | 3 | 4 | 3 | 4 | 4 | 18 | folded into C37 |
| C40 | Approximation / estimation / optimization error trade-off (Bottou-Bousquet) | S7 | 3 | 4 | 4 | 3 | 4 | 18 | reject |
| C41 | Domain-adaptation H-divergence bound (Ben-David) | S7 | 2 | 4 | 3 | 5 | 4 | 18 | reject |
| C42 | AEP and typical sets | Cover & Thomas ch. 3 | 2 | 3 | 5 | 3 | 5 | 18 | reject |
| C43 | MI of a bivariate Gaussian -½ log(1-ρ²) | Cover & Thomas | 3 | 2 | 5 | 3 | 5 | 18 | reject |
| C44 | Rate-distortion and β-VAE | Cover & Thomas | 2 | 4 | 3 | 4 | 4 | 17 | reject |
| C45 | VC bound vs ln|H| bound | S7 (Cornell lec. 17) | 4 | 2 | 5 | 1 | 5 | 17 | dup |
| C46 | Rademacher = correlation with random labels | S7 (CMU 10-701 lec. 21) | 4 | 2 | 5 | 1 | 5 | 17 | dup |
| C47 | Stability-based generalization lecture | S7 (Oxford SLT) | 4 | 4 | 4 | 1 | 4 | 17 | merged into C20 |
| C48 | Sample compression schemes | S7 | 2 | 4 | 4 | 4 | 4 | 18 | reject |
| C49 | Differential privacy implies generalization | S5 | 3 | 4 | 3 | 4 | 4 | 18 | folded into C20 (one line) |
| C50 | SSBD ch. 13 RLM stability constant 2ρ²/(λm) | SSBD (book reference) | 4 | 5 | 4 | 1 | 5 | 19 | merged into C07 (constant and proof) |

## Removed items

| id | reason |
|---|---|
| thy-invent-rademacher | N=2. Same idea as thy-rademacher-bound: definition, symmetrization, McDiarmid, Massart+Sauer, the BX/√m linear class; the random-label point is in thy-rethinking-generalization. The intuition-type slot went to thy-invent-stability, which covers a missing sub-topic. |
| thy-ce-kl-perplexity | N=2. CE = H + KL and "min CE = min forward KL" is prob-entropy-ce-kl (probability owns KL/entropy basics), and the expected-code-length identity is already in thy-compression-prediction. Its perplexity content moved there. |

## Merged items

| from | into | what moved |
|---|---|---|
| thy-invent-rademacher | thy-rademacher-bound | the "data-dependent" paragraph (points on a line), and the Massart+Sauer recovery of the VC rate $\sqrt{2d\ln(em/d)/m}$; +1 key point (5 → 6) |
| thy-ce-kl-perplexity | thy-compression-prediction | perplexity = exp(mean NLL), PPL ≥ e^H, uniform model = V, loss floor = E in scaling laws, bits per byte; prompt extended to ask it; +1 key point (5 → 6) |
| C02, C03, C11, C18, C19, C22, C39, C47, C49, C50 (web) | new items | folded into the answers of thy-hoeffding-chernoff, thy-infonce-mi-bound, thy-le-cam-coin, thy-universal-approximation, thy-invent-stability, thy-ridge-stability |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| thy-le-cam-coin | math | Lower bounds | https://web.stanford.edu/class/stats311/lecture-notes.pdf | 24 |
| thy-hoeffding-chernoff | math | Concentration | https://lowrank.github.io/rtg-mfdl/lectures/03-learning-theory/PRACTICE/ | 23 |
| thy-infonce-mi-bound | math | Entropy & mutual information | https://arxiv.org/abs/1905.06922 | 23 |
| thy-invent-stability | intuition | Stability | https://arxiv.org/abs/1509.01240 | 23 |
| thy-ridge-stability | math | Stability | https://lowrank.github.io/rtg-mfdl/lectures/03-learning-theory/PRACTICE/ | 22 |
| thy-sawtooth-depth-puzzle | puzzle | Expressivity & approximation | https://arxiv.org/abs/1602.04485 | 22 |
| thy-tail-bounds | code | Concentration | https://tselilschramm.org/mltheory/ma.pdf | 21 |
| thy-two-layer-rademacher | math | Rademacher & uniform convergence | https://lowrank.github.io/rtg-mfdl/lectures/03-learning-theory/PRACTICE/ | 21 |
| thy-universal-approximation | recall | Expressivity & approximation | https://arxiv.org/abs/1602.04485 | 21 |

Every added item has a `source` field. Link chips go to arXiv abs pages, the JMLR page, Duchi's official course PDF, and Ma's notes on the STATS214 co-instructor's course site. The lowrank.github.io practice page is a personal course site, so it is a `source` only, with no chip.

**Code item thy-tail-bounds.** 2 visible and 4 hidden tests.
- Expected values come from an independent script:
  - exact binomial tails with `fractions.Fraction`, using exact integer arithmetic for n = 4000;
  - the Chernoff value by numerically minimizing $e^{-\lambda n(p+t)}(1-p+pe^\lambda)^n$ with golden-section search, which checks the closed-form KL rather than copying it;
  - the closed-form bounds evaluated separately.
- Planted bugs, each caught:
  - Bernstein variance $p$ instead of $p(1-p)$ → fails 5/6;
  - strict tail $S>n(p+t)$ → fails 6/6;
  - reversed KL arguments → fails 6/6;
  - naive `math.comb` with no log space → fails the n = 4000 test (OverflowError);
  - missing float guard in the ceiling → fails the (10, 0.1, 0.2) test;
  - Hoeffding without the factor 2 → fails 5/6.

**Numeric checks for text items** (independent script): Hoeffding 73,778 / Chebyshev 7,920 / Bernstein 3,413 / CLT 1,521 samples for p = 0.01 ± 0.005; KL(Bern(½+ε)‖Bern(½−ε)) = 8.03ε², 8.11ε², 8.79ε² at ε = 0.05, 0.1, 0.25 (hence "≤ 9ε² for ε ≤ ¼"); ln 1024 = 6.93; two-layer contraction constant 2 (Ledoux-Talagrand, absolute-value form); ridge λ* = (ρ/B)√(2/n) giving ρB√(8/n).

## Concepts that were missing (now filled)

- **Concentration inequalities**: Hoeffding, sub-Gaussian, Bernstein and Chernoff-KL were used inside bounds but never derived or compared. Now covered by thy-hoeffding-chernoff and thy-tail-bounds. The rare-event case shows Hoeffding is 35× looser than Bernstein.
- **Algorithmic stability**: absent, though it is a standard alternative to uniform convergence and the main tool for SGD generalization. Now covered by thy-ridge-stability and thy-invent-stability.
- **Expressivity / approximation theory**: no track had universal approximation, Barron or depth separation. Now covered by thy-universal-approximation and thy-sawtooth-depth-puzzle.
- **Le Cam / two-point lower bounds**: only Fano was present. The 1/ε² "how many samples to detect an edge" argument is now thy-le-cam-coin.
- **MI estimation bounds**: InfoNCE / MINE / NWJ as MI bounds (theory owns "MI, bounds"). Now thy-infonce-mi-bound.
- **Norm-based capacity of networks**: only the linear class had a Rademacher derivation. Now thy-two-layer-rademacher, with a width-independent bound and the path norm.
- Not added: ERM asymptotics (C24, scored 20), deferred because it would be a one-item concept. Online learning is owned by optimization. Double descent and benign overfitting already exist twice, in ml and dl.

## Cross-track duplicates (for the other tracks' passes)

- **ml**: `ml-vc-dimension-generalization` restates VC dimension, the VC bound and "why VC fails for deep nets", already covered by thy-fundamental-theorem, thy-vc-dichotomies and thy-rethinking-generalization. Theory owns PAC/VC. Recommendation: drop it, or narrow it to the halfspace VC = d+1 / Radon proof, which theory does not have. `ml-puzzle-vc-rectangles` is also VC material but is a distinct puzzle; it can stay.
- **probability**: `prob-entropy-ce-kl` owns the CE = H + KL identity. thy-ce-kl-perplexity was removed for that reason, so no action is needed there.
- **math**: `math-min-norm-implicit-bias` overlaps one paragraph of thy-implicit-bias-max-margin (the least-squares contrast). They are distinct items, so no action.
- **ml / dl**: `ml-double-descent` and `dl-double-descent` are near-identical to each other. Neither belongs to theory; flagged for those passes.
- **dl**: `dl-infonce` is the loss; thy-infonce-mi-bound is the MI-bound view, so the split follows the ownership rule.

## Process notes

- Most useful sources: Duchi's notes (Le Cam, Pinsker) and the RTG practice set, which had exactly the classic proofs a research interviewer asks for (Hoeffding lemma, ridge stability, contraction for two-layer nets). Ma's notes were best for mapping the syllabus and finding gaps. Interview-question lists contain essentially no learning-theory questions.
- The N ≤ 2 gate removed two items that would otherwise have scored 19.
- Several 18-20 candidates (ERM asymptotics, l1 vs l2 classes, AEP, Ben-David) were left out to avoid padding. ERM asymptotics is the strongest of them for a later pass.
