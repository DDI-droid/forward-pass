# Quality pass: `optimization` track

File: `content_src/optimization.py` (id prefix `opt-`). Protocol: `QUALITY_PASS.md`. Run: 2026-12-02 to 2026-12-03 (the run was resumed once after a usage-limit stop).
Validation: `python tools/build.py content_src/optimization.py` reports **55 items, 23 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 47 | 55 (limit 38-63) |
| code | 18 (38%) | 23 (42%) |
| recall | 12 | 14 |
| math | 7 | 9 |
| intuition | 3 | 3 |
| puzzle | 7 | 6 |

- 45 existing items kept with ids unchanged; 2 removed (both N = 2 near-duplicates, merged into the better item).
- 10 items added, every one scoring at least 20/25: 5 code, 2 math, 2 recall, 1 puzzle.
- 2 kept items gained merged content (opt-gd-quadratic-iters, opt-cg-krylov). No factual errors were found in the kept items (every rate, constant and paper claim was rechecked); see "Edited kept items".
- One new concept label: **Minimax & bilevel** (3 items).

## Counts by concept

| concept | before | after | added | removed |
|---|---|---|---|---|
| Convexity & smoothness | 2 | 3 | opt-fenchel-conjugate | |
| Gradient descent & rates | 6 | 5 | | opt-puzzle-gd-iterations |
| Momentum & acceleration | 4 | 4 | | |
| Projection & constraints | 6 | 6 | | |
| Nonsmooth & proximal | 3 | 5 | opt-admm-lasso, opt-svt-matrix-completion | |
| Newton, quasi-Newton & CG | 8 | 8 | opt-puzzle-newton-divergence | opt-puzzle-cg-low-rank |
| Stochastic & adaptive methods | 7 | 8 | opt-zeroth-order | |
| Duality, KKT & LP | 5 | 7 | opt-water-filling, opt-sinkhorn | |
| Online learning & mirror descent | 3 | 3 | | |
| Non-convex landscapes | 3 | 3 | | |
| Minimax & bilevel (new) | - | 3 | opt-gda-extragradient, opt-minimax-games, opt-implicit-differentiation | |

Every concept has at least 3 items; the core ones (rates, Newton/CG, stochastic, duality, projection) have 5-8.

## Sources used

| # | source | what it gave |
|---|---|---|
| O1 | CMU 10-725 (Tibshirani) HW1 https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework1.pdf | convex sets/functions, smoothness and strong-convexity equivalences, the variational form of ℓ1 |
| O2 | CMU 10-725 HW2 https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework2.pdf | GD proofs (convex, nonconvex), subgradients, prox properties, group lasso + acceleration |
| O3 | CMU 10-725 HW3 https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework3.pdf | LP duality, min-cut relaxation, conjugates (f**, logistic conjugate), fused-lasso dual |
| O4 | CMU 10-725 HW4 https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework4.pdf | Newton's damped/pure phases, GLM convexity, dual Newton and barrier |
| O5 | CMU 10-725 HW5 https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework5.pdf | Fenchel dual of f(x) + g(Ax), Moreau decomposition, ADMM steps, graphical lasso, Dykstra |
| O6 | CMU 10-725 HW6 https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework6.pdf | nuclear-norm subgradient and projection, matrix completion, SVM screening, distributed ADMM |
| O7 | CMU 10-725 F16 HW4/HW5 and F18 HW4 (https://www.stat.cmu.edu/~ryantibs/convexopt-F16/homework/homework5.pdf etc.) | DFP derivation, quasi-Newton in practice, barrier for sparse eigenvectors |
| O8 | CMU 10-725 lectures: Newton https://www.stat.cmu.edu/~ryantibs/convexopt/lectures/newton.pdf, ADMM https://www.stat.cmu.edu/~ryantibs/convexopt/lectures/admm.pdf | pure vs damped Newton, ADMM lasso steps (scaled form), consensus ADMM, rho behaviour |
| O9 | Boyd & Vandenberghe, Convex Optimization https://web.stanford.edu/~boyd/cvxbook/ | water-filling (Sec. 5.5.3), pure-Newton divergence exercise (ch. 9) |
| O10 | Chip Huyen, ML Interviews book 5.1.4 https://huyenchip.com/ml-interviews-book/contents/5.1.4-calculus-and-convex-optimization.html (search snippet) | relevance calibration only (second-order pros/cons, differentiability) |
| O11 | Papers: Mokhtari et al. 2019 arXiv 1901.08511; Daskalakis et al. 2017 arXiv 1711.00141; Cuturi 2013 arXiv 1306.0895; Peyré & Cuturi arXiv 1803.00567; Deep Implicit Layers tutorial https://implicit-layers-tutorial.org/implicit_functions/; Lorraine et al. arXiv 1911.02590; MeZO arXiv 2305.17333; Salimans et al. arXiv 1703.03864 | research-lab topics missing from the track: min-max dynamics, OT, implicit differentiation, zeroth-order |

All arXiv ids above were checked against their abs pages. The Stanford EE364a "problems.pdf" turned out to be lecture slides, and `bv_cvxbook_extra_exercises.pdf` is no longer served (returns an HTML page), so B&V material was cited by book section.

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| opt-gd-quadratic-iters | code | 4 | 3 | 5 | 3 | 5 | 20 | keep (absorbed the kappa = 100 puzzle) |
| opt-armijo-backtracking | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| opt-heavy-ball-vs-nesterov | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| opt-project-simplex | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| opt-project-norm-balls | code | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| opt-ista-fista-lasso | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| opt-frank-wolfe-simplex | code | 3 | 4 | 5 | 3 | 5 | 20 | keep (code twin of opt-invent-frank-wolfe) |
| opt-conjugate-gradient | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| opt-bfgs-inverse-update | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| opt-lbfgs-two-loop | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| opt-newton-logistic | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| opt-coordinate-descent-quadratic | code | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| opt-exponentiated-gradient | code | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| opt-adagrad-rmsprop | code | 3 | 2 | 5 | 4 | 5 | 19 | keep (ownership note below) |
| opt-sgd-decaying-step | code | 4 | 3 | 5 | 3 | 5 | 20 | keep |
| opt-hinge-l1-subgradient | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| opt-qp-dual-ascent | code | 3 | 4 | 4 | 4 | 5 | 20 | keep |
| opt-lp-kkt-certificate | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| opt-smooth-strongly-convex | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep |
| opt-which-convex | math | 4 | 3 | 4 | 5 | 5 | 21 | keep |
| opt-gd-rate-proof | math | 5 | 5 | 5 | 4 | 5 | 24 | keep |
| opt-acceleration-lower-bounds | recall | 5 | 5 | 4 | 4 | 5 | 23 | keep |
| opt-sgd-rates-step-decay | math | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| opt-invent-variance-reduction | intuition | 4 | 5 | 4 | 4 | 5 | 22 | keep |
| opt-adaptive-preconditioning | recall | 4 | 5 | 4 | 4 | 4 | 21 | keep |
| opt-adam-nonconvergence | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep |
| opt-lagrange-duality | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| opt-lp-qp-duals | math | 4 | 4 | 5 | 3 | 5 | 21 | keep |
| opt-simplex-vs-interior-point | recall | 3 | 3 | 4 | 4 | 4 | 18 | keep |
| opt-penalty-barrier-auglag | recall | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| opt-invent-frank-wolfe | intuition | 3 | 4 | 4 | 3 | 5 | 19 | keep |
| opt-invent-proximal-gradient | intuition | 4 | 4 | 4 | 3 | 5 | 20 | keep |
| opt-newton-quasi-natural | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| opt-kfac-shampoo | recall | 4 | 5 | 4 | 4 | 4 | 21 | keep |
| opt-cg-krylov | recall | 4 | 4 | 4 | 3 | 5 | 20 | keep (absorbed the low-rank CG puzzle) |
| opt-nonconvex-stationary-rates | math | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| opt-saddle-points | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| opt-pl-condition | math | 5 | 5 | 4 | 5 | 5 | 24 | keep |
| opt-mirror-descent | recall | 4 | 5 | 4 | 3 | 5 | 21 | keep |
| opt-ogd-regret | math | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| opt-puzzle-gd-iterations | puzzle | 3 | 2 | 5 | 2 | 5 | 17 | **remove** (N = 2; merged into opt-gd-quadratic-iters) |
| opt-puzzle-optimal-step-rate | puzzle | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| opt-puzzle-heavy-ball-rate | puzzle | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| opt-puzzle-agd-iterations | puzzle | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| opt-puzzle-barrier-centering | puzzle | 2 | 3 | 5 | 3 | 5 | 18 | keep |
| opt-puzzle-sgd-noise-floor | puzzle | 4 | 3 | 5 | 3 | 5 | 20 | keep |
| opt-puzzle-cg-low-rank | puzzle | 3 | 3 | 5 | 2 | 5 | 18 | **remove** (N = 2; merged into opt-cg-krylov) |

Near-duplicate pairs kept on purpose (implementation vs concept, each N = 3): opt-frank-wolfe-simplex / opt-invent-frank-wolfe, opt-conjugate-gradient / opt-cg-krylov, opt-ista-fista-lasso / opt-invent-proximal-gradient, opt-exponentiated-gradient / opt-mirror-descent, opt-heavy-ball-vs-nesterov / opt-puzzle-heavy-ball-rate.

## Judge: web candidates (69 collected, 10 added)

"dup" = an existing item already covers it (N <= 2, rejected by the gate). "xtrack" = another track owns it.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C01 | Polyhedra are convex and closed; intersections | O1 | 1 | 1 | 4 | 3 | 5 | 14 | reject |
| C02 | Closed set whose convex hull (or linear image) is not closed | O1 | 1 | 3 | 4 | 5 | 5 | 18 | reject |
| C03 | Entropy is strictly concave | O1 | 2 | 2 | 5 | 2 | 5 | 16 | dup opt-which-convex |
| C04 | Monotone gradient iff convex | O1 | 3 | 3 | 4 | 2 | 5 | 17 | dup opt-smooth-strongly-convex |
| C05 | Strictly convex function that does not attain its infimum | O1 | 2 | 2 | 5 | 3 | 5 | 17 | reject |
| C06 | Max of a convex function over a polytope is at a vertex | O1 | 2 | 3 | 4 | 3 | 5 | 17 | folded into opt-simplex-vs-interior-point (already there) |
| C07 | min over sigma of beta^2/sigma + sigma = 2abs(beta): weighted l2 gives l1 | O1 | 2 | 4 | 4 | 4 | 5 | 19 | reject (no gap; niche) |
| C08 | Four equivalent forms of L-smoothness | O1 | 4 | 3 | 4 | 1 | 5 | 17 | dup opt-smooth-strongly-convex |
| C09 | Four equivalent forms of strong convexity | O1 | 4 | 3 | 4 | 1 | 5 | 17 | dup |
| C10 | DCP rules / CVX modelling | O1 | 2 | 2 | 3 | 3 | 5 | 15 | reject |
| C11 | GD on nonconvex smooth f: O(1/eps^2) proof | O2 | 4 | 4 | 5 | 1 | 5 | 19 | dup opt-nonconvex-stationary-rates |
| C12 | GD on convex smooth f: O(1/eps) proof | O2 | 5 | 4 | 5 | 1 | 5 | 20 | dup opt-gd-rate-proof |
| C13 | Subdifferential is closed convex; supporting hyperplane view | O2 | 2 | 3 | 4 | 3 | 5 | 17 | reject |
| C14 | Subgradients of the l2 norm and of a max of functions | O2 | 3 | 3 | 5 | 2 | 5 | 18 | dup opt-hinge-l1-subgradient |
| C15 | Subgradient of the nuclear norm at U Sigma V^T | O2, O6 | 3 | 4 | 4 | 3 | 4 | 18 | reject |
| C16 | Prox is well defined, characterized by an inequality, nonexpansive | O2 | 3 | 4 | 4 | 3 | 5 | 19 | reject (no gap; prox covered by opt-invent-proximal-gradient) |
| C17 | Group-lasso prox and accelerated logistic group lasso | O2 | 3 | 3 | 4 | 2 | 5 | 17 | dup opt-ista-fista-lasso |
| C18 | Dual of a 2-variable LP, duality gap | O3 | 3 | 2 | 5 | 1 | 5 | 16 | dup opt-lp-qp-duals |
| C19 | Min-cut ILP, LP relaxation, max-flow dual, tightness | O3 | 2 | 4 | 4 | 4 | 5 | 19 | reject (combinatorial, low ML relevance) |
| C20 | f** <= f, f** = sup of affine minorants, f** = f for convex, inverse subgradients | O3 | 3 | 4 | 4 | 5 | 5 | 21 | **add** (in opt-fenchel-conjugate) |
| C21 | Conjugate of the logistic loss; dual of logistic regression | O3 | 3 | 4 | 4 | 4 | 5 | 20 | folded into opt-fenchel-conjugate (LSE case) |
| C22 | Fused lasso via its dual | O3, O4 | 2 | 4 | 3 | 4 | 4 | 17 | reject |
| C23 | Newton's damped and quadratic phases (M/2m^2 recursion) | O4 | 3 | 5 | 4 | 3 | 5 | 20 | folded into opt-puzzle-newton-divergence |
| C24 | Exponential-family log partition convex; GLM MLE; IRLS | O4 | 3 | 3 | 4 | 2 | 5 | 17 | dup opt-newton-logistic (ml has the GLM item) |
| C25 | Dual Newton / barrier on the fused-lasso dual | O4 | 2 | 4 | 3 | 2 | 4 | 15 | reject |
| C26 | Fenchel dual of min f(x) + g(Ax) | O5 | 3 | 4 | 4 | 5 | 5 | 21 | **add** (in opt-fenchel-conjugate) |
| C27 | Moreau decomposition prox_g + prox_g* = I | O5 | 3 | 4 | 5 | 2 | 5 | 19 | dup opt-project-norm-balls (answer) |
| C28 | ADMM steps for f(x) + g(Ax); lasso in scaled form | O5, O8 | 4 | 4 | 4 | 5 | 5 | 22 | **add** opt-admm-lasso |
| C29 | Coordinatewise minimum is global for separable nonsmooth terms | O5 | 3 | 3 | 4 | 2 | 5 | 17 | dup opt-coordinate-descent-quadratic |
| C30 | Graphical lasso by block coordinate descent | O5 | 2 | 4 | 3 | 4 | 4 | 17 | reject |
| C31 | Dykstra's algorithm as dual coordinate descent | O5 | 2 | 4 | 3 | 4 | 4 | 17 | reject |
| C32 | Projection onto the nuclear-norm ball | O6 | 3 | 4 | 5 | 3 | 5 | 20 | folded into opt-svt-matrix-completion |
| C33 | Matrix completion by proximal gradient (singular value thresholding) | O6 | 4 | 4 | 5 | 5 | 5 | 23 | **add** opt-svt-matrix-completion |
| C34 | Safe screening rules for the SVM | O6 | 2 | 4 | 3 | 4 | 4 | 17 | reject |
| C35 | Distributed ADMM vs SGD | O6 | 3 | 3 | 3 | 3 | 4 | 16 | folded into opt-admm-lasso (consensus) |
| C36 | Derive the DFP update | O7 | 2 | 3 | 4 | 2 | 5 | 16 | dup opt-bfgs-inverse-update |
| C37 | BFGS vs L-BFGS in practice | O7 | 3 | 3 | 3 | 1 | 5 | 15 | dup |
| C38 | Sparse eigenvectors via the barrier method | O7 | 2 | 4 | 3 | 3 | 4 | 16 | reject |
| C39 | Newton vs proximal Newton vs GD on logistic regression | O7 | 3 | 3 | 3 | 2 | 5 | 16 | dup opt-newton-logistic |
| C40 | Newton's affine invariance | O8 | 4 | 3 | 5 | 2 | 5 | 19 | dup opt-newton-quasi-natural |
| C41 | Pure Newton diverges on log(e^x + e^-x) from far away | O9 | 3 | 3 | 5 | 4 | 5 | 20 | **add** opt-puzzle-newton-divergence |
| C42 | Water-filling from KKT | O9 | 3 | 4 | 5 | 5 | 5 | 22 | **add** opt-water-filling |
| C43 | Pros and cons of second-order methods for training | O10 | 5 | 3 | 3 | 1 | 4 | 16 | dup opt-newton-quasi-natural |
| C44 | Differentiability of abs(x); subgradients | O10 | 3 | 1 | 5 | 1 | 5 | 15 | dup |
| C45 | Why study convex optimization for deep learning | O10 | 3 | 2 | 2 | 2 | 4 | 13 | reject |
| C46 | Simultaneous GDA vs extragradient vs optimism on a bilinear game | O11 | 4 | 4 | 5 | 5 | 5 | 23 | **add** opt-gda-extragradient |
| C47 | Minimax theorem, Danskin, adversarial training, why GDA cycles | O11 | 4 | 4 | 4 | 4 | 4 | 20 | **add** opt-minimax-games |
| C48 | Hypergradients through an argmin (implicit function theorem) | O11 | 4 | 5 | 4 | 5 | 4 | 22 | **add** opt-implicit-differentiation |
| C49 | Entropic OT by Sinkhorn in the log domain | O11 | 4 | 4 | 5 | 5 | 5 | 23 | **add** opt-sinkhorn |
| C50 | Zeroth-order estimators, ES, MeZO | O11 | 3 | 4 | 4 | 5 | 4 | 20 | **add** opt-zeroth-order |
| C51 | Implement SVRG | O11 (Johnson & Zhang) | 3 | 4 | 4 | 2 | 5 | 18 | dup opt-invent-variance-reduction |
| C52 | Gauss-Newton and Levenberg-Marquardt | Nocedal & Wright ch. 10 | 3 | 4 | 4 | 3 | 5 | 19 | reject (N = 3: GGN in opt-newton-quasi-natural, LM in vision; Newton concept already 8) |
| C53 | Trust-region methods | Nocedal & Wright ch. 4 | 3 | 3 | 3 | 3 | 4 | 16 | reject |
| C54 | Self-concordance and the Newton decrement | O9 ch. 9 | 2 | 4 | 3 | 3 | 4 | 16 | folded into the Newton puzzle answer |
| C55 | Polyak step size | O2 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| C56 | Hessian-vector products (Pearlmutter) as code | O8 | 3 | 3 | 4 | 3 | 5 | 18 | reject (covered in prose by CG/Newton items) |
| C57 | Wolfe conditions | O8 | 3 | 3 | 4 | 2 | 5 | 17 | dup opt-armijo-backtracking |
| C58 | Subgradient method O(1/sqrt T) | O2 | 4 | 3 | 4 | 1 | 5 | 17 | dup opt-hinge-l1-subgradient |
| C59 | Projected gradient convergence | O2 | 3 | 3 | 4 | 2 | 5 | 17 | dup |
| C60 | Multiplier as sensitivity dp*/db | math report C24 | 3 | 3 | 4 | 3 | 5 | 18 | folded into opt-water-filling (nu as marginal value) |
| C61 | Projection is nonexpansive | math report C26 | 3 | 3 | 4 | 2 | 5 | 17 | dup opt-ogd-regret |
| C62 | Inertia of the KKT saddle matrix | math report C22 | 2 | 4 | 4 | 4 | 4 | 18 | reject |
| C63 | Max entropy with a mean constraint gives softmax | O3 | 4 | 3 | 5 | 1 | 5 | 18 | xtrack (math-maxent-lagrange) |
| C64 | Central path and the m/t duality gap | O4 | 3 | 4 | 4 | 1 | 5 | 17 | dup opt-puzzle-barrier-centering |
| C65 | Mirror descent on the simplex | O11 | 4 | 4 | 4 | 1 | 5 | 18 | dup opt-mirror-descent |
| C66 | Online-to-batch conversion | O11 | 4 | 4 | 4 | 1 | 5 | 18 | dup opt-ogd-regret |
| C67 | FISTA with backtracking | O2 | 4 | 3 | 4 | 1 | 5 | 17 | dup opt-ista-fista-lasso |
| C68 | Consensus ADMM | O8 | 3 | 3 | 4 | 3 | 4 | 17 | folded into opt-admm-lasso |
| C69 | Frank-Wolfe with the nuclear-norm LMO | O6 | 3 | 4 | 4 | 1 | 5 | 17 | dup opt-invent-frank-wolfe |

## Removed items

| id | reason |
|---|---|
| opt-puzzle-gd-iterations | Scored 17 with N = 2. It asks for $0.99^k \le 10^{-6}$; opt-gd-quadratic-iters already derives the same $(1 - 1/\kappa)^k$ count (its example is $0.9^k \le 10^{-6}$). The math pass also dropped math-gd-conditioning for the same reason. |
| opt-puzzle-cg-low-rank | Scored 18 with N = 2. "Identity plus rank 3 needs at most 4 CG iterations" is asserted by a visible test of opt-conjugate-gradient and explained in its answer, and opt-cg-krylov covers the polynomial argument. |

## Merged items

| from | into | what moved |
|---|---|---|
| opt-puzzle-gd-iterations | opt-gd-quadratic-iters | the kappa = 100 numbers: $k = 1375$ for step $1/L$, ~691 for $2/(L+\mu)$, ~69 for momentum/CG |
| opt-puzzle-cg-low-rank | opt-cg-krylov | the $I + UU^\top$ (rank 3, $n = 1000$) example: 4 distinct eigenvalues, at most 4 iterations |
| C21, C23, C32, C35, C54, C60, C68 (web) | new items | logistic/LSE conjugate, Newton phases and self-concordance, nuclear-ball projection, consensus ADMM, multiplier as sensitivity |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| opt-gda-extragradient | code | Minimax & bilevel | https://arxiv.org/abs/1901.08511 | 23 |
| opt-sinkhorn | code | Duality, KKT & LP | https://arxiv.org/abs/1306.0895 | 23 |
| opt-svt-matrix-completion | code | Nonsmooth & proximal | https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework6.pdf | 23 |
| opt-admm-lasso | code | Nonsmooth & proximal | https://www.stat.cmu.edu/~ryantibs/convexopt/lectures/admm.pdf | 22 |
| opt-water-filling | code | Duality, KKT & LP | https://web.stanford.edu/~boyd/cvxbook/ | 22 |
| opt-implicit-differentiation | math | Minimax & bilevel | https://implicit-layers-tutorial.org/implicit_functions/ | 22 |
| opt-fenchel-conjugate | math | Convexity & smoothness | https://www.stat.cmu.edu/~ryantibs/convexopt/homework/homework3.pdf | 21 |
| opt-minimax-games | recall | Minimax & bilevel | https://arxiv.org/abs/1901.08511 | 20 |
| opt-zeroth-order | recall | Stochastic & adaptive methods | https://arxiv.org/abs/2305.17333 | 20 |
| opt-puzzle-newton-divergence | puzzle | Newton, quasi-Newton & CG | https://web.stanford.edu/~boyd/cvxbook/ | 20 |

Every added item has a `source` field and a `links` chip to a public, stable page (course PDFs, the B&V book page, arXiv abs pages, the implicit-layers tutorial).

**Code-item tests.** Each new code item has 2 visible and 3-7 hidden tests. Expected values come from independent computations, not from the item's solution:
- opt-admm-lasso: hand-derived 1- and 2-iteration iterates ($X = I$, $\rho = 2$); a separate unscaled-dual implementation with an explicit inverse; lasso KKT conditions at convergence for two values of $\rho$; the $\lambda \ge \|X^\top y\|_\infty$ zero solution.
- opt-water-filling: hand KKT solutions; bisection on the water level; KKT multipliers; comparison against 3,000 random feasible allocations.
- opt-gda-extragradient: the methods written as explicit linear maps on $z = (x, y)$ (matrix powers); the exact $\sqrt{1 + \eta^2\sigma^2}$ growth of GDA; qualitative divergence/boundedness/convergence of the four methods.
- opt-sinkhorn: the plain-domain scaling iteration; exact column marginals; the LP optimum by brute force over permutations ($\varepsilon = 10^{-3}$); invariance to adding a constant to $C$.
- opt-svt-matrix-completion: SVT via the eigendecomposition of $Y^\top Y$; prox optimality against random perturbations; exact recovery of a rank-2 matrix from 60% of entries; the soft-impute fixed-point equation.

**Planted bugs (all caught):**

| item | planted bug | failing tests |
|---|---|---|
| opt-admm-lasso | threshold $\lambda$ instead of $\lambda/\rho$ | 4 of 6 |
| opt-admm-lasso | dual update sign flipped | 5 of 6 |
| opt-admm-lasso | $\alpha$ step ignores $w$ | 4 of 6 |
| opt-water-filling | no clipping of negative allocations | 3 of 7 |
| opt-water-filling | cumulative sum over unsorted $\alpha$ | 2 of 7 |
| opt-water-filling | off-by-one in the level formula | 7 of 7 |
| opt-gda-extragradient | EG steps from the look-ahead point | 3 of 9 |
| opt-gda-extragradient | OGDA correction sign | 2 of 9 |
| opt-gda-extragradient | alternating update uses stale $x$ | 2 of 9 |
| opt-sinkhorn | $Ku$ instead of $K^\top u$ | 5 of 6 |
| opt-sinkhorn | $u$/$v$ update order swapped | 3 of 6 |
| opt-sinkhorn | log-sum-exp without the max shift | 1 of 6 |
| opt-svt-matrix-completion | singular values not clipped at 0 | 5 of 7 |
| opt-svt-matrix-completion | entrywise soft-thresholding instead of SVT | 4 of 7 |
| opt-svt-matrix-completion | unobserved entries of $Y$ leak in | 2 of 7 |
| opt-svt-matrix-completion | fill mask inverted | 2 of 7 |

Mutation testing found two weak spots, both fixed before merging:
- Sinkhorn: the unstabilized log-sum-exp passed at first, because every row had one small cost. The new hidden shift-invariance test ($C + 5$ at $\varepsilon = 10^{-3}$) fails without the max shift.
- Water-filling: removing the lower interval check was *not* a bug. When $k$ is scanned upward that bound holds automatically, and the answer now says so. A realistic mutation replaced it: cumulative sums over the unsorted array.

## Edited kept items

| id | change |
|---|---|
| opt-gd-quadratic-iters | merge target: kappa = 100 iteration counts appended to the answer |
| opt-cg-krylov | merge target: identity-plus-rank-3 example appended to "Clustering" |

All other kept items were re-checked against the sources: the heavy-ball stability range $0 < \eta\lambda < 2(1+\beta)$, Polyak's tuning, FISTA's first two iterates, the Frank-Wolfe bound $2LD^2/(k+2)$, the Reddi et al. counterexample constants, the $g(\lambda) = -1/(4\lambda)$ Slater counterexample, the Hedge bound, the PL example $x^2 + 3\sin^2x$, the AlgoPerf Shampoo claim and the SGD noise-floor algebra. No errors were found.

## Concepts that were missing (now filled)

- **Min-max optimization** (GANs, adversarial training, Lagrangian games). Nothing in the app covered GDA cycling or extragradient/optimism. Now covered by opt-gda-extragradient and opt-minimax-games.
- **Bilevel / differentiating through optimization** (hypergradients, DEQ, OptNet, influence functions). Now covered by opt-implicit-differentiation.
- **Splitting methods**: ADMM was only mentioned in prose. Now covered by opt-admm-lasso.
- **Convex conjugates / Fenchel duality**, a 10-725 staple with direct ML uses (LSE and entropy, f-divergences). Now covered by opt-fenchel-conjugate. Convexity & smoothness previously had only 2 items.
- **Optimal transport / Sinkhorn**, which appeared only in vision prose. Now covered by opt-sinkhorn.
- **Low-rank / nuclear-norm methods**. Now covered by opt-svt-matrix-completion.
- **KKT worked to a closed form** (water-filling), and **global behaviour of Newton** (the divergence puzzle).
- **Derivative-free optimization** (ES, MeZO). Now covered by opt-zeroth-order.
- Not added: Gauss-Newton/LM and trust regions (N = 3, and the Newton concept is already the largest), and SVRG code (N = 2 with the existing intuition item).

## Cross-track duplicates and ownership notes

- **math**:
  - math-gd-conditioning was already removed by the math pass as a duplicate of opt-gd-quadratic-iters, opt-puzzle-optimal-step-rate and opt-puzzle-heavy-ball-rate. Consistent with this pass.
  - math-kkt-conditions is the app's only *general* KKT statement. Optimization owns KKT, but no optimization item duplicates it: ours are LP/QP-specific or applied (opt-lp-kkt-certificate, opt-lp-qp-duals, opt-water-filling). Recommendation: leave it in math, or move it to optimization in a later pass with its id unchanged.
  - math-newton-1d overlaps opt-newton-quasi-natural in prose only.
- **dl**: opt-adagrad-rmsprop implements an update rule, which the ownership list gives to dl. dl has no AdaGrad/RMSProp item (its report notes it was left here), so there is no duplicate and the item stays.
- **rl**: rl-trpo-natural-gradient and opt-newton-quasi-natural both describe the natural gradient. rl owns TRPO; this track keeps the optimization view (no change).
- **vision**: DINOv2's Sinkhorn-Knopp centering and bundle adjustment's Levenberg-Marquardt are prose mentions only, and are now backed by opt-sinkhorn (and Newton/quasi-Newton).
- **systems**: sys-als-step (ALS for matrix factorization) is the nonconvex counterpart of opt-svt-matrix-completion. They use different methods, so this is not a duplicate.
- **ml**: ml-lasso-coordinate-descent, opt-ista-fista-lasso and opt-admm-lasso are three different lasso solvers, which is intentional.

## Process notes

- The first run lost its in-context research notes at a usage-limit stop. The web research for this track was redone from the downloaded 10-725 PDFs, which took about 10 minutes. Helper scripts (independent references, the mutation runner, the merge script) live in a per-track scratchpad folder, `optgr_work/`.
- 10-725 homeworks were the highest-yield source: well-posed, checkable, and closer to research use than B&V's book exercises. The research-lab gaps (min-max, implicit differentiation, OT, zeroth-order) did not appear in any course list. They came from asking what an MSR/DeepMind interviewer would probe that the syllabus omits.
