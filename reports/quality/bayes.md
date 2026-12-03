# Quality pass: `bayes` track

File: `content_src/bayes.py` (id prefix `bay-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02/03.
Validation: `python tools/build.py content_src/bayes.py` reports **36 items, 16 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 28 | 36 (limit 23-37) |
| code | 13 (46%) | 16 (44%) |
| recall | 7 | 8 |
| math | 5 | 8 |
| intuition | 2 | 3 |
| puzzle | 1 | 1 |

- 26 existing items kept with their ids unchanged. 2 removed (duplicates, merged into kept items). 10 added, each scoring at least 20/25.
- 2 kept items edited as merge targets (bay-epistemic-aleatoric, bay-conformal-guarantee). The other kept items were fact-checked and no errors were found; one example is the reparam-vs-score variance algebra, re-derived to $\mu^4+14\mu^2+15$ and $8\mu^2+10$.
- New concept: **Graphical models & exact inference** (2 items). "Posteriors & predictives" and "Laplace & model evidence" each had 1 item and now have 3.

## Counts by concept

| concept | before | after | added | removed |
|---|---|---|---|---|
| Bayesian linear models & GPs | 5 | 6 | bay-expected-improvement | |
| MCMC | 8 | 8 | | |
| Variational inference | 5 | 7 | bay-iwae-bound, bay-vi-vs-mcmc | |
| Laplace & model evidence | 1 | 3 | bay-bayes-factor-coin, bay-probit-predictive | |
| Posteriors & predictives | 1 | 3 | bay-decision-theory, bay-hierarchical-shrinkage | |
| Graphical models & exact inference (new) | - | 2 | bay-hmm-forward-backward, bay-invent-message-passing | |
| Uncertainty in deep learning | 4 | 3 | | bay-ensemble-variance |
| Calibration & conformal | 4 | 4 | bay-conformal-sets | bay-conformal-puzzle |

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | CMU 10-708 (Spring 2020) Homework 2 https://www.cs.cmu.edu/~epxing/Class/10708-20/files/homework2.pdf | mean-field VI for a topic model, importance-sampling weight variance in high dimensions, MH/HMC questions, a hierarchical Poisson model (Premier League) sampled with MH |
| S2 | CMU 10-708 lecture pages https://cs.cmu.edu/~epxing/Class/10708-16/lecture.html, https://www.cs.cmu.edu/~epxing/Class/10708-19/notes/lecture-13 | syllabus: variable elimination, BP / loopy BP, sequential Monte Carlo |
| S3 | Rasmussen & Williams, GPML ch. 2 and ch. 5 exercises http://gaussianprocess.org/gpml/chapters/RW2.pdf, http://gaussianprocess.org/gpml/chapters/RW5.pdf | 6 exercises (BLR covariance, Brownian bridge, variance monotonicity, closed-form scale, LOO vs marginal likelihood) |
| S4 | Frazier, A Tutorial on Bayesian Optimization https://arxiv.org/abs/1807.02811 | EI closed form (eq. 8), exploration/exploitation, KG, entropy search |
| S5 | Blei, Kucukelbir & McAuliffe, VI review https://arxiv.org/abs/1601.00670; Hoffman et al. SVI https://arxiv.org/abs/1206.7051; Salimans et al. https://arxiv.org/abs/1410.6460; Yao et al. https://arxiv.org/abs/1802.02538 | VI vs MCMC, SVI, MCMC inside VI, PSIS diagnostic |
| S6 | Burda et al. IWAE https://arxiv.org/abs/1509.00519; Rainforth et al. https://arxiv.org/abs/1802.04537; Tucker et al. DReG https://arxiv.org/abs/1810.04152 | IWAE bound monotonicity, encoder SNR, DReG |
| S7 | Angelopoulos & Bates, Gentle Intro to Conformal Prediction https://arxiv.org/abs/2107.07511 | LAC/APS classification sets, CQR, conformal risk control |
| S8 | Murphy, PML1 and PML2 book pages https://probml.github.io/pml-book/book1.html, https://probml.github.io/pml-book/book2.html | Bayesian decision theory, probit approximation, empirical Bayes, HMMs / state-space models |
| S9 | MacKay, ITILA https://www.inference.org.uk/mackay/itila/book.html | bent-coin model comparison, Occam factor |
| S10 | Search hits used for relevance only (VI vs MCMC explainers) | confirmed "VI vs MCMC" and "ELBO / reverse KL" as the most common interview framings |

BDA3 (Gelman) and Bishop's PRML pages returned 403 to curl. They are cited only in answers (eight schools, §4.5.2), with no link chip.

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| bay-blr-posterior | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| bay-gp-posterior | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| bay-gp-log-marginal | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| bay-mh-random-walk | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| bay-gibbs-bivariate | code | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| bay-hmc-leapfrog | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| bay-elbo-gaussian | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| bay-cavi-normal-gamma | code | 3 | 4 | 4 | 4 | 5 | 20 | keep |
| bay-laplace-logistic | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| bay-ensemble-variance | code | 3 | 2 | 5 | 2 | 5 | 17 | **remove** (N=2, merged) |
| bay-bald-entropy | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| bay-temperature-scaling | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| bay-split-conformal | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| bay-posterior-vs-predictive | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep |
| bay-vi-mean-field-underdispersion | math | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| bay-reparam-vs-score-variance | math | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| bay-invent-amortized-inference | intuition | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| bay-mh-detailed-balance | math | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| bay-gibbs-as-mh | math | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| bay-invent-hmc | intuition | 5 | 5 | 4 | 4 | 5 | 23 | keep |
| bay-langevin-sgld | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep |
| bay-mcmc-diagnostics | recall | 4 | 3 | 4 | 5 | 5 | 21 | keep |
| bay-gp-kernels | recall | 4 | 3 | 4 | 4 | 5 | 20 | keep |
| bay-gp-scaling-sparse | recall | 3 | 5 | 4 | 5 | 4 | 21 | keep |
| bay-bnn-practical | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| bay-epistemic-aleatoric | recall | 5 | 3 | 4 | 3 | 5 | 20 | keep (merge target) |
| bay-conformal-guarantee | math | 4 | 4 | 5 | 4 | 5 | 22 | keep (merge target) |
| bay-conformal-puzzle | puzzle | 3 | 2 | 5 | 2 | 5 | 17 | **remove** (N=2, merged) |

Near-duplicate pairs kept on purpose: each pairs an implementation with a derivation, so they test different skills.
- bay-gibbs-bivariate / bay-gibbs-as-mh: both quantify the ρ² AR(1) mixing, but only the math item proves acceptance = 1.
- bay-mh-random-walk / bay-mh-detailed-balance.
- bay-hmc-leapfrog / bay-invent-hmc.
- bay-split-conformal / bay-conformal-guarantee.

## Judge: web candidates (52 collected, 10 added)

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| D01 | Mean-field updates q*_j ∝ exp E[log p] for a topic model | S1 | 3 | 4 | 3 | 1 | 4 | 15 | dup bay-cavi-normal-gamma |
| D02 | Expand the variational-EM ELBO | S1 | 3 | 3 | 3 | 1 | 4 | 14 | dup |
| D03 | IS weights: mean, variance, E_p[p/q] ≥ 1, exponential growth in D | S1 | 4 | 4 | 4 | 1 | 5 | 18 | xtrack (prob-is-variance-blowup) |
| D04 | Properties of the MH acceptance rule (MCQ) | S1 | 4 | 2 | 5 | 1 | 5 | 17 | dup bay-mh-detailed-balance |
| D05 | HMC vs vanilla MCMC (MCQ) | S1 | 4 | 2 | 5 | 1 | 5 | 17 | dup bay-invent-hmc |
| D06 | Hierarchical Poisson model, MH by hand | S1 | 4 | 4 | 3 | 4 | 4 | 19 | became D07 (normal-normal is checkable in closed form) |
| D07 | Normal hierarchical model: partial pooling, marginal likelihood of τ | S1, S8, BDA | 5 | 4 | 4 | 5 | 5 | 23 | **add** bay-hierarchical-shrinkage |
| D08 | Sample GP prior/posterior functions | S3 2.1 | 3 | 2 | 4 | 2 | 5 | 16 | dup bay-gp-posterior |
| D09 | BLR predictive covariance at two test points | S3 2.2 | 3 | 3 | 5 | 2 | 5 | 18 | reject |
| D10 | Brownian bridge covariance min(x,x') − xx' | S3 2.3 | 2 | 3 | 5 | 4 | 5 | 19 | reject (low relevance, no gap) |
| D11 | GP predictive variance cannot increase with more data | S3 2.4 | 4 | 3 | 5 | 3 | 5 | 20 | reject (one-line fact; bay-gp-posterior already says variance depends only on inputs) |
| D12 | Closed-form optimum of the overall kernel scale | S3 5.1 | 3 | 3 | 4 | 4 | 5 | 19 | reject (narrow) |
| D13 | LOO-CV vs marginal likelihood | S3 5.2 | 3 | 4 | 3 | 4 | 4 | 18 | reject |
| D14 | Expected improvement in closed form | S4 | 4 | 3 | 5 | 5 | 5 | 22 | **add** bay-expected-improvement |
| D15 | Knowledge gradient / entropy search | S4 | 3 | 4 | 3 | 4 | 4 | 18 | folded into D14 answer |
| D16 | GP-UCB and its regret guarantee | S4 | 3 | 4 | 4 | 3 | 4 | 18 | folded into D14 answer |
| D17 | General CAVI recipe for exponential-family conditionals | S5 | 3 | 4 | 4 | 2 | 5 | 18 | dup CAVI |
| D18 | Stochastic VI with natural gradients | S5 | 3 | 4 | 3 | 4 | 4 | 18 | folded into D20 |
| D19 | CAVI for a Gaussian mixture | S5 | 3 | 3 | 4 | 2 | 5 | 17 | xtrack (ml GMM/EM) |
| D20 | VI vs MCMC: when to use which, diagnostics, hybrids | S5, S10 | 5 | 3 | 4 | 4 | 5 | 21 | **add** bay-vi-vs-mcmc |
| D21 | Black-box VI with score-function gradients and control variates | S5 | 4 | 4 | 4 | 2 | 4 | 18 | dup bay-reparam-vs-score-variance |
| D22 | IWAE bound: ≤ log p, monotone in K, gap ~ 1/K | S6 | 4 | 5 | 4 | 5 | 5 | 23 | **add** bay-iwae-bound |
| D23 | Tighter bounds hurt encoder SNR | S6 | 4 | 4 | 4 | 4 | 4 | 20 | folded into D22 (part e) |
| D24 | DReG estimator | S6 | 3 | 4 | 3 | 4 | 4 | 18 | folded into D22 |
| D25 | Conformal classification sets, LAC and APS | S7 | 4 | 3 | 4 | 4 | 5 | 20 | **add** bay-conformal-sets |
| D26 | Conformalized quantile regression | S7 | 4 | 3 | 4 | 3 | 5 | 19 | reject (already in the split-conformal and guarantee answers) |
| D27 | Conformal risk control / learn-then-test | S7 | 3 | 4 | 3 | 4 | 4 | 18 | reject |
| D28 | Weighted conformal under covariate shift | S7 | 4 | 3 | 4 | 1 | 4 | 16 | dup bay-conformal-guarantee |
| D29 | Bayes actions: mean/median/mode, cost thresholds, reject option | S8 | 4 | 3 | 5 | 5 | 5 | 22 | **add** bay-decision-theory |
| D30 | Probit approximation to the logistic predictive | S8, Bishop §4.5.2 | 3 | 4 | 5 | 5 | 5 | 22 | **add** bay-probit-predictive |
| D31 | Bayes factor for a coin, Occam factor | S9 | 4 | 3 | 5 | 4 | 5 | 21 | **add** bay-bayes-factor-coin |
| D32 | BIC from the Laplace approximation | S8 | 3 | 4 | 4 | 2 | 5 | 18 | dup (bay-laplace-logistic, thy-mdl-markov-order) |
| D33 | Evidence approximation for BLR (MacKay α/β updates, γ) | S9, S8 | 3 | 4 | 4 | 2 | 5 | 18 | dup bay-gp-log-marginal |
| D34 | HMM forward-backward with scaling | S8, S2 | 5 | 4 | 5 | 5 | 5 | 24 | **add** bay-hmm-forward-backward |
| D35 | Viterbi | S8 | 4 | 3 | 5 | 2 | 5 | 19 | folded into D34 |
| D36 | Kalman filter predict/update | S8 | 3 | 4 | 5 | 4 | 5 | 21 | folded into D37 (Gaussian BP paragraph); next candidate if a code slot opens |
| D37 | Variable elimination, BP, treewidth, loopy BP | S2 | 4 | 4 | 4 | 5 | 4 | 21 | **add** bay-invent-message-passing |
| D38 | Particle filter / SMC | S2 (lecture 13) | 3 | 4 | 3 | 5 | 4 | 19 | not added (size limit; MCMC concept already holds 8) |
| D39 | Collapsed Gibbs for LDA | 10-708 HW list | 3 | 4 | 4 | 3 | 4 | 18 | reject |
| D40 | Chinese restaurant process: expected number of tables | S8 | 2 | 3 | 4 | 5 | 5 | 19 | reject (low relevance) |
| D41 | Thompson sampling, Beta-Bernoulli | S4 | 4 | 3 | 5 | 1 | 5 | 18 | xtrack (rl-beta-posterior) |
| D42 | Importance sampling with ESS | S1 | 4 | 3 | 5 | 1 | 5 | 18 | xtrack (prob-importance-sampling) |
| D43 | Annealed importance sampling for the evidence | S8 | 3 | 4 | 3 | 4 | 4 | 18 | reject |
| D44 | Expectation propagation | S5, S8 | 3 | 4 | 3 | 4 | 4 | 18 | reject (mentioned in bay-vi-mean-field-underdispersion) |
| D45 | Stein variational gradient descent | S8 | 2 | 4 | 3 | 5 | 4 | 18 | reject |
| D46 | Cold posterior effect | S8 | 4 | 4 | 3 | 1 | 4 | 16 | dup (langevin, bnn items) |
| D47 | BMA vs ensembles (Minka) | S8 | 3 | 4 | 3 | 3 | 4 | 17 | reject (bay-bnn-practical covers it) |
| D48 | Normalizing flows as variational families | S5 | 3 | 4 | 3 | 2 | 4 | 16 | xtrack (generative) |
| D49 | MCMC steps inside VI (Salimans et al.) | S5 | 3 | 4 | 3 | 3 | 4 | 17 | folded into D20 |
| D50 | PSIS k̂ diagnostic for VI | S5 | 3 | 4 | 4 | 4 | 4 | 19 | folded into D20 |
| D51 | Split R-hat as code | S8 | 3 | 3 | 5 | 2 | 5 | 18 | dup bay-mcmc-diagnostics |
| D52 | Non-centered parameterization / funnel | S1, BDA | 4 | 4 | 4 | 2 | 5 | 19 | folded into D07 and bay-invent-hmc |

## Removed items

| id | reason |
|---|---|
| bay-ensemble-variance | N=2, D=2. A mean and a population variance. The law-of-total-variance decomposition is already stated in bay-epistemic-aleatoric (and in prob-total-variance), and bay-bald-entropy is the stronger code twin for classification. |
| bay-conformal-puzzle | N=2. Exact coverage $k/(n+1)$ is the result proved in bay-conformal-guarantee; the puzzle was one arithmetic instance of it. |

## Merged items

| from | into | what moved |
|---|---|---|
| bay-ensemble-variance | bay-epistemic-aleatoric | deep ensemble = uniform Gaussian mixture; average variances (not std devs) and add the 1/M variance of the means; M = 1 has zero epistemic term |
| bay-conformal-puzzle | bay-conformal-guarantee | the n = 24, α = 0.1 example (k = 23, coverage exactly 23/25 = 0.92), and when coverage equals 1 − α exactly |
| D15, D16, D18, D23, D24, D35, D36, D49, D50, D52 (web) | new items | folded into the answers of bay-expected-improvement, bay-vi-vs-mcmc, bay-iwae-bound, bay-hmm-forward-backward, bay-invent-message-passing, bay-hierarchical-shrinkage |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| bay-hmm-forward-backward | code | Graphical models & exact inference | https://probml.github.io/pml-book/book2.html | 24 |
| bay-hierarchical-shrinkage | code | Posteriors & predictives | https://www.cs.cmu.edu/~epxing/Class/10708-20/files/homework2.pdf | 23 |
| bay-iwae-bound | math | Variational inference | https://arxiv.org/abs/1509.00519 | 23 |
| bay-expected-improvement | code | Bayesian linear models & GPs | https://arxiv.org/abs/1807.02811 | 22 |
| bay-decision-theory | math | Posteriors & predictives | https://probml.github.io/pml-book/book1.html | 22 |
| bay-probit-predictive | math | Laplace & model evidence | https://probml.github.io/pml-book/book1.html | 22 |
| bay-invent-message-passing | intuition | Graphical models & exact inference | https://cs.cmu.edu/~epxing/Class/10708-16/lecture.html | 21 |
| bay-bayes-factor-coin | puzzle | Laplace & model evidence | https://www.inference.org.uk/mackay/itila/book.html | 21 |
| bay-vi-vs-mcmc | recall | Variational inference | https://arxiv.org/abs/1601.00670 | 21 |
| bay-conformal-sets | code | Calibration & conformal | https://arxiv.org/abs/2107.07511 | 20 |

Every added item has a `source` field and a `links` chip to a public, stable page (arXiv abs pages, the official probml.github.io, ITILA and CMU course pages).

**Code-item tests.** Each new code item has 2 visible and 2-3 hidden tests. Expected values come from independent computations:
- bay-hmm-forward-backward: brute-force enumeration of all $K^T$ paths (2-state T = 3, 3-state T = 7). The long test (T = 4000) uses an HMM with identical rows in $A$, so the states are i.i.d. and the log-likelihood and posteriors have a closed form.
- bay-expected-improvement: direct numerical integration of $\max(f-\text{best}-\xi,0)\,\mathcal N(f;\mu,\sigma^2)$ on a 400k-point grid.
- bay-hierarchical-shrinkage: numerical quadrature over $\mu$ for $\log p(y\mid\tau)$ and $\mathbb E[\theta_j\mid y,\tau]$. This was cross-checked against the large-variance limit of a proper $\mathcal N(0,s^2)$ prior. Data: eight schools.
- bay-conformal-sets: a separate sorting/loop implementation of LAC and APS scores and quantiles, run on hand examples and on a seeded synthetic set (500 calibration, 2000 test, K = 5).

**Planted bugs** (each fails at least one test):

| item | bug | tests failed |
|---|---|---|
| bay-hmm-forward-backward | `A @ alpha` (transposed transitions) | 3 of 4 |
| | filtered instead of smoothed posterior | 2 of 4 |
| | plain unscaled forward-backward | the T = 4000 test (underflow) |
| | backward pass not divided by $c_{t+1}$ | the long test |
| bay-expected-improvement | $\Phi(\Delta)$ instead of $\Phi(\Delta/\sigma)$ | 3 of 4 |
| | minimization sign | 3 of 4 |
| | missing $\sigma$ on the pdf term | 3 of 4 |
| | $\xi$ ignored | the ξ test |
| bay-hierarchical-shrinkage | $\hat\mu$ weighted by $1/\sigma_j^2$ | 3 of 5 |
| | shrinking toward 0 | 4 of 5 |
| | dropping the $\frac12\log V_\mu$ Occam term | 4 of 5 |
| bay-conformal-sets | $\lceil n(1-\alpha)\rceil$ instead of $(n+1)$ | 3 of 5 |
| | APS with strict $>$ | 2 of 5 |
| | scoring the predicted class instead of the true label | 4 of 5 |

**Numeric checks for text items** (independent script):
- Bayes factor $1024/110=512/55\approx9.31$; with 5/10 heads it is $1024/2772=0.369$.
- Exponential(2) mean 0.5, median 0.3466, mode 0.
- Probit: $\kappa=0.6237$ gives $\sigma(\kappa\mu)=0.7768$, against an exact quadrature of 0.7752 and a plug-in of 0.8808.
- Eight-schools $\log p(y\mid\tau)$ is −27.351, −27.359, −27.384, −27.572, −28.265 at $\tau=0,1,2,5,10$, so it is maximized at $\tau=0$, as the item states.

## Concepts that were missing (now filled)

- **Graphical models / exact inference**: no track had HMM forward-backward, variable elimination, BP, treewidth or loopy BP, though they are core CMU 10-708 material. Now covered by bay-hmm-forward-backward (code) and bay-invent-message-passing; the latter also covers Viterbi, Baum-Welch and Kalman/RTS as Gaussian BP.
- **Hierarchical models / empirical Bayes / shrinkage**: mentioned only as "funnel" inside the HMC item. Now bay-hierarchical-shrinkage covers partial pooling, the marginal likelihood of τ, James-Stein and non-centered parameterization.
- **Bayesian decision theory**: absent. Now bay-decision-theory.
- **Model evidence** had 1 item. Now there is a Bayes-factor puzzle (Occam factor, Lindley) and the probit predictive.
- **Bayesian optimization**: GPs had no acquisition function. Now bay-expected-improvement.
- **VI vs MCMC**, the most common interview framing, had no item. Now bay-vi-vs-mcmc, which includes the PSIS diagnostic.
- **Multi-sample bounds**: IWAE and its encoder-SNR caveat. Now bay-iwae-bound.
- **Conformal for classification**: only regression intervals existed. Now bay-conformal-sets (LAC/APS, empty sets).
- Ranked next, not added because of the size limit: Kalman filter as a code item (D36, 21) and particle filters (D38, 19).

## Cross-track duplicates (for the other tracks' passes)

- **ml**: `ml-kernel-ridge-vs-gp` re-derives the GP posterior mean/variance and marginal likelihood, which bay-gp-posterior and bay-gp-log-marginal cover. GP belongs to bayes. Recommendation: keep it focused on KRR = GP mean with λ = σ².
- **ml / generative / math**: the ELBO identity $\log p=\mathrm{ELBO}+\mathrm{KL}$ appears in `ml-em-elbo-coordinate-ascent`, `gen-elbo-derivation` and `math-convexity-jensen`, and in part (a) of bay-vi-mean-field-underdispersion. VI belongs to bayes and VAEs to generative. Each item has a different focus (EM, VAE, Jensen), so the overlap is acceptable, but no further copies should be added.
- **probability / posttraining**: `prob-forward-vs-reverse-kl` and `post-reverse-kl-mode-seeking` cover mode-seeking verbally. bay-vi-mean-field-underdispersion is the quantitative Gaussian case, so no action.
- **probability**: `prob-beta-binomial-update` overlaps the rule-of-succession example in bay-posterior-vs-predictive. Minor; no action.
- **ml / timeseries**: calibration is split across `ml-calibration-platt-isotonic`, `ts-brier-ece` and bay-temperature-scaling. The ownership table assigns conformal (not calibration) to bayes; this is flagged for the coordinator.
- **ml**: `ml-gmm-em-step` / `ml-em-elbo-coordinate-ascent` own EM, so no EM item was added here.

## Process notes

- Most useful sources:
  - CMU 10-708: the hierarchical model and the PGM syllabus.
  - Murphy's PML books: decision theory, probit, HMMs.
  - Primary papers for exact claims: Frazier for EI, Burda/Rainforth/Tucker for IWAE, Angelopoulos & Bates for conformal sets.
- GPML exercises are well posed but mostly too narrow, scoring 18-20 with no gap. General web interview lists only confirmed relevance.
- The synthetic conformal test showed a real subtlety worth teaching: deterministic APS returns empty sets (4 of 2000) when the top label alone exceeds $\hat q$. This is now stated in the answer, with the randomized-APS fix.
