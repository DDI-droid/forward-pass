# Quality pass: `probability` track

File: `content_src/probability.py` (id prefix `prob-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02.
Validation: `python tools/build.py content_src/probability.py` reports **52 items, 13 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 44 | 52 (limit 36-59) |
| code | 11 (25%) | 13 (25%) |
| recall | 4 | 4 |
| math | 6 | 9 |
| intuition | 0 | 0 |
| puzzle | 23 (52%) | 26 (50%) |

- 41 existing items kept with ids unchanged. 3 puzzles removed, all merged into stronger items. 11 added, each scoring at least 19/25.
- 4 kept items edited:
  - prob-mle-vs-map was refocused, because it was a cross-track duplicate.
  - prob-hth-flips, prob-monty-hall and prob-birthday-23 absorbed the removed puzzles.
- New concept label **Poisson processes**: memorylessness, exponential races and size-biased sampling were a standard sub-topic with no coverage. The track now has 13 concepts, one over the spec's 5-12 guideline. The alternative was hiding Poisson-process items under "Expectation".

## Counts by concept

| concept | before | after | added | removed |
|---|---|---|---|---|
| Sampling | 3 | 5 | prob-alias-method, prob-change-of-variables | |
| Estimation | 5 | 6 | prob-fisher-cramer-rao | |
| Gaussians | 2 | 2 | | |
| Bayesian inference | 3 | 3 | | |
| Information theory | 3 | 3 | | |
| Monte Carlo | 3 | 3 | | |
| Limit theorems & moments | 2 | 4 | prob-concentration-sample-size, prob-equicorrelation-min | |
| Expectation | 8 | 7 | | prob-two-sixes-in-a-row (merged) |
| Geometric probability | 4 | 4 | | |
| Conditional probability | 4 | 4 | prob-russian-roulette | prob-bertrand-box (merged) |
| Combinatorics | 4 | 4 | prob-ballot-problem | prob-at-least-one-six (merged) |
| Markov chains & martingales | 3 | 5 | prob-markov-hitting-times, prob-knight-return-time | |
| Poisson processes (new) | - | 2 | prob-inspection-paradox, prob-exponential-race | |

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | Stanford CS109, lecture notes #28 "Probability bounds" https://web.stanford.edu/class/archive/cs/cs109/cs109.1212/lectureNotes/LN28_bounds.pdf | Markov, Chebyshev (one- and two-sided) and Jensen with worked exam-score examples |
| S2 | MIT 18.650 Fall 2016, problem set 4 https://ocw.mit.edu/courses/18-650-statistics-for-applications-fall-2016/b6bf22e01213547707d09e588819e94f_MIT18_650F16_PSet4.pdf | MLE and Fisher information for 6 families, including a non-regular one (shifted exponential); censored data and information loss |
| S3 | Deisenroth et al., *Mathematics for Machine Learning*, ch. 6 exercises and §6.7 https://mml-book.github.io/ | Change of variables / inverse transform. The 12 exercises were mostly duplicates (Bayes, conjugacy, Kalman, Gaussian identities) |
| S4 | techinterview.org, "Random walks and stopping times for quant interviews" https://www.techinterview.org/post/3233474561/random-walks-stopping-times-quant-interviews/ | 10 problems: ruin, absorption time $NM$, infinite one-sided hitting time, reflection maximum, doubling strategy |
| S5 | techinterview.org, "Probability brainteasers for quant interviews" https://www.techinterview.org/post/3233474553/probability-brainteasers-quant-interviews/ | 25 problems; about 70% already covered (N = 1). Best used as a relevance check |
| S6 | Brainstellar puzzle 1 "Rolling the bullet" https://brainstellar.com/puzzles/1 | Revolver with adjacent bullets |
| S7 | Mosteller, *Fifty Challenging Problems in Probability* (problem titles from an MAA review, book not fetched) | 16 classic titles judged from their known content; none added |
| S8 | J. D. Cook, "A knight's random walk" https://www.johndcook.com/blog/2012/05/08/a-knights-random-walk/ (and the search summary with rook/king/queen return times) | Knight return time 168 |
| S9 | Equicorrelation matrix problem https://honglizhaobob.github.io/math-problems/problems/2025-10-10-04-equicorrelation-matrix | Minimum common correlation $-1/(n-1)$ |
| S10 | J. VanderPlas, "The Waiting Time Paradox" https://jakevdp.github.io/blog/2018/09/13/waiting-time-paradox/ | Inspection paradox |
| S11 | Georgia Tech ISyE 6761 HW6 solutions https://www2.isye.gatech.edu/~sman/courses/6761/hw6f12solns.pdf (plus Rochester ECE440 HW7) | Post-office exponential race; the unequal-rate formula |
| S12 | K. Schwarz, "Darts, Dice, and Coins" https://www.keithschwarz.com/darts-dice-coins/ | Vose's alias method and its numerics |
| S13 | Wikipedia reference pages: Bertrand's ballot theorem, Hoeffding's inequality, Cramér-Rao bound, Absorbing Markov chain, 100 prisoners problem, Buffon's needle | Checking statements; link chips |

## Judge: existing items (R relevance, D depth, C clarity, N novelty across all tracks, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| prob-categorical-inverse-cdf | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| prob-reservoir-sampling | code | 4 | 3 | 5 | 5 | 5 | 22 | keep (systems deferred its candidate here) |
| prob-welford-online-variance | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| prob-chan-merge-stats | code | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| prob-gaussian-mle | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| prob-beta-binomial-update | code | 3 | 2 | 5 | 3 | 5 | 18 | keep (x: rl-beta-posterior) |
| prob-entropy-ce-kl | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| prob-bootstrap-ci | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| prob-mc-integration | code | 3 | 2 | 5 | 4 | 5 | 19 | keep |
| prob-importance-sampling | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| prob-gumbel-max | code | 4 | 3 | 5 | 5 | 5 | 22 | keep |
| prob-mle-vs-map | recall | 5 | 3 | 4 | 2 | 5 | 19 | keep, **refocused** (N 2 -> 4) |
| prob-variance-estimator-bias | math | 4 | 4 | 5 | 5 | 5 | 23 | keep |
| prob-clt-error-bars | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| prob-total-variance | math | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| prob-forward-vs-reverse-kl | recall | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| prob-bayes-base-rate | math | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| prob-conjugate-priors | recall | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| prob-is-variance-blowup | math | 3 | 5 | 4 | 3 | 5 | 20 | keep |
| prob-gaussian-kl | math | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| prob-conditional-gaussian | math | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| prob-hth-flips | puzzle | 3 | 3 | 5 | 5 | 5 | 21 | keep (merge target) |
| prob-coupon-die | puzzle | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| prob-reroll-die-game | puzzle | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| prob-max-two-uniforms | puzzle | 2 | 2 | 5 | 3 | 5 | 17 | keep (borderline) |
| prob-broken-stick-triangle | puzzle | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| prob-broken-stick-longest | puzzle | 2 | 4 | 5 | 4 | 5 | 20 | keep |
| prob-airplane-seat | puzzle | 3 | 4 | 5 | 5 | 5 | 22 | keep |
| prob-fixed-points | puzzle | 3 | 2 | 5 | 4 | 5 | 19 | keep |
| prob-derangement-limit | puzzle | 3 | 3 | 4 | 3 | 5 | 18 | keep (pairs with fixed-points; inclusion-exclusion vs linearity) |
| prob-monty-hall | puzzle | 3 | 3 | 5 | 4 | 5 | 20 | keep (merge target) |
| prob-bertrand-box | puzzle | 2 | 2 | 5 | 2 | 5 | 16 | **remove** (merged into monty-hall) |
| prob-birthday-23 | puzzle | 3 | 3 | 5 | 4 | 5 | 20 | keep (merge target) |
| prob-acute-triangle-circle | puzzle | 2 | 3 | 5 | 4 | 5 | 19 | keep |
| prob-gamblers-ruin | puzzle | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| prob-ants-triangle | puzzle | 2 | 1 | 5 | 4 | 5 | 17 | keep (borderline) |
| prob-two-sixes-in-a-row | puzzle | 3 | 3 | 5 | 2 | 5 | 18 | **remove** (N = 2: same state machine and overlap shortcut as HTH; merged) |
| prob-six-given-all-even | puzzle | 3 | 4 | 5 | 5 | 5 | 22 | keep |
| prob-at-least-one-six | puzzle | 2 | 1 | 5 | 3 | 5 | 16 | **remove** (complement-rule drill; de Méré twist merged into birthday) |
| prob-polya-urn | puzzle | 3 | 4 | 5 | 4 | 5 | 21 | keep |
| prob-expected-runs | puzzle | 2 | 2 | 5 | 3 | 5 | 17 | keep (borderline) |
| prob-uniform-sum-exceeds-one | puzzle | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| prob-first-ace | puzzle | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| prob-penney-hhh-thh | puzzle | 2 | 3 | 5 | 4 | 5 | 19 | keep |

**Existing puzzle answers re-verified** by exact computation or simulation (scratch script, $10^5$-$10^6$ samples). Every stated answer held:

| item | check | result |
|---|---|---|
| HTH | linear solve | 10 |
| 66 | linear solve | 42 |
| coupon collector | exact | 147/10 |
| reroll game | exact | 17/4, 14/3 |
| max of two uniforms | simulation | 0.667 |
| broken stick, triangle | simulation | 0.2506 |
| broken stick, longest piece | simulation | 0.6108 vs 11/18 |
| airplane seat | simulation, incl. the passenger-$k$ formula for $n = 10$ | 0.5025 |
| derangements | exact series | 0.36788 |
| Monty Hall | enumeration | 2/3 |
| birthday | exact | 0.50730 |
| acute triangle | simulation | 0.2500 |
| gambler's ruin | linear solve | 0.3 |
| ants | enumeration | 3/4 |
| six given all even | exact series | 1.5 |
| Polya urn | exact DP | 2/3 |
| runs | simulation | 5.499 |
| sum of uniforms exceeding 1 | simulation | 2.718 |
| first ace | exact | 53/5 |
| Penney: THH vs HHH | Conway's leading numbers | 7/8 |
| Penney: THTH vs HTHH | Conway's leading numbers and simulation | 9/14 (sim 0.6427) |
| pattern waits HHH, THH, THTH, HTHH | linear solve | 14, 8, 20, 18 |

## Judge: web candidates (80 collected, 11 added)

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| D01 | Markov, Chebyshev, Hoeffding; eval sample size for ±1% at 95% | S1, S13 | 5 | 4 | 4 | 5 | 5 | 23 | **add** prob-concentration-sample-size |
| D02 | Exam scores: Markov vs one-sided Chebyshev | S1 | 3 | 2 | 5 | 2 | 5 | 17 | folded into D01 |
| D03 | Jensen's inequality | S1 | 3 | 2 | 5 | 1 | 5 | 16 | dup math-convexity-jensen |
| D04 | Median-of-means for heavy tails | CS265/CS514 search results | 3 | 4 | 4 | 4 | 4 | 19 | folded into the D01 answer |
| D05 | MLE and Fisher information for Bernoulli/Poisson/Exp/Gaussian; Cramér-Rao | S2 P1 | 4 | 5 | 4 | 5 | 5 | 23 | **add** prob-fisher-cramer-rao |
| D06 | Non-regular family (support depends on the parameter) | S2 P1.5 | 3 | 4 | 4 | 4 | 5 | 20 | merged into D05 (uniform version) |
| D07 | Censored data: Fisher information lost by thresholding | S2 P3 | 3 | 4 | 3 | 4 | 4 | 18 | folded into D05 (one line) |
| D08 | Method of moments | S2 P2 | 2 | 2 | 4 | 3 | 5 | 16 | reject |
| D09 | Marginals and conditionals of a joint table | S3 6.1 | 1 | 1 | 5 | 2 | 5 | 14 | reject |
| D10 | Mixture of Gaussians: mean, mode, median | S3 6.2 | 2 | 2 | 4 | 3 | 5 | 16 | reject |
| D11 | Beta conjugate posterior | S3 6.3 | 3 | 2 | 5 | 1 | 5 | 16 | dup prob-beta-binomial-update |
| D12 | Bayes with two fruit bags | S3 6.4 | 2 | 2 | 5 | 1 | 5 | 15 | dup prob-bayes-base-rate |
| D13 | Kalman filter steps | S3 6.5 | 3 | 4 | 4 | 2 | 5 | 18 | dup prob-conditional-gaussian |
| D14 | Variance identities | S3 6.6-6.7 | 1 | 2 | 5 | 3 | 5 | 16 | reject |
| D15 | Exponential-family forms of Bernoulli/Binomial/Beta | S3 6.8-6.9 | 3 | 3 | 5 | 2 | 5 | 18 | dup prob-conjugate-priors |
| D16 | Product of Gaussians | S3 6.10 | 3 | 3 | 5 | 2 | 5 | 18 | dup |
| D17 | Iterated expectations | S3 6.11 | 3 | 2 | 5 | 1 | 5 | 16 | dup prob-total-variance |
| D18 | Linear-Gaussian marginal $y = Ax + b + w$ | S3 6.12 | 3 | 3 | 5 | 2 | 5 | 18 | dup |
| D19 | Change of variables, inverse transform, log-normal, flows' Jacobians | S3 §6.7 | 4 | 3 | 5 | 5 | 5 | 22 | **add** prob-change-of-variables |
| D20 | Hit $+N$ before $-M$ | S4 #1 | 3 | 2 | 5 | 1 | 5 | 16 | dup prob-gamblers-ruin |
| D21 | Biased-walk ruin probability | S4 #2 | 3 | 3 | 5 | 2 | 5 | 18 | dup (now a hitting-times test) |
| D22 | Who goes bankrupt first | S4 #3 | 2 | 2 | 5 | 1 | 5 | 15 | dup |
| D23 | Expected absorption time $NM$ | S4 #4 | 3 | 3 | 5 | 2 | 5 | 18 | folded into prob-markov-hitting-times (test) |
| D24 | One-sided walk: expected hitting time is infinite | S4 #5 | 3 | 3 | 5 | 4 | 5 | 20 | folded into the prob-markov-hitting-times pitfalls |
| D25 | Maximum of a walk via reflection | S4 #6 | 3 | 4 | 4 | 4 | 4 | 19 | folded into prob-ballot-problem |
| D26 | Drunk on a cliff | S4 #7 | 2 | 3 | 5 | 2 | 5 | 17 | reject |
| D27 | Double-or-nothing survival rounds | S4 #8 | 1 | 1 | 5 | 2 | 5 | 14 | reject |
| D28 | Until 5 more heads than tails: infinite | S4 #9 | 3 | 3 | 5 | 3 | 5 | 19 | folded into the prob-markov-hitting-times pitfalls |
| D29 | Doubling (martingale) betting | S4 #10 | 2 | 3 | 4 | 3 | 4 | 16 | reject |
| D30 | Expected count of "66" pairs in 100 rolls | S5 #1 | 2 | 2 | 5 | 2 | 5 | 16 | reject (indicator linearity, as in runs) |
| D31 | Wait for HH | S5 #2 | 2 | 2 | 5 | 1 | 5 | 15 | dup |
| D32 | Wait for HT | S5 #3 | 2 | 2 | 5 | 1 | 5 | 15 | dup |
| D33 | HH before HT | S5 #4 | 2 | 2 | 5 | 2 | 5 | 16 | dup penney |
| D34 | Alternate flips, first head wins | S5 #5, #24 | 2 | 2 | 5 | 3 | 5 | 17 | reject |
| D35 | Hat check | S5 #6 | 2 | 2 | 5 | 1 | 5 | 15 | dup fixed-points |
| D36 | Is the first ace in A's half of an alternate deal? | S5 #7 | 2 | 2 | 5 | 2 | 5 | 16 | reject |
| D37 | Coupon collector | S5 #9 | 3 | 2 | 5 | 1 | 5 | 16 | dup |
| D38 | Three dice summing to 18 | S5 #10 | 1 | 1 | 5 | 2 | 5 | 14 | reject |
| D39 | Position of the first ace | S5 #13 | 3 | 2 | 5 | 1 | 5 | 16 | dup |
| D40 | Card before the first ace is a king | S5 #14 | 2 | 3 | 4 | 3 | 4 | 16 | reject |
| D41 | Five-card hand with a pair | S5 #16 | 1 | 2 | 5 | 3 | 5 | 16 | reject |
| D42 | Expected colour changes in an urn sequence | S5 #17 | 2 | 2 | 5 | 2 | 5 | 16 | dup runs |
| D43 | Two-urn Bayes | S5 #18 | 2 | 2 | 5 | 1 | 5 | 15 | dup |
| D44 | Polya urn expected fraction | S5 #19 | 3 | 2 | 5 | 1 | 5 | 16 | dup |
| D45 | Recurrence of random walks in 1D/2D vs 3D | S5 #23 | 2 | 3 | 4 | 4 | 4 | 17 | reject |
| D46 | Higher-card game | S5 #25 | 1 | 1 | 5 | 3 | 5 | 15 | reject |
| D47 | Revolver with two adjacent bullets: spin or not | S6 | 2 | 3 | 5 | 4 | 5 | 19 | **add** prob-russian-roulette (replaces Bertrand's box in its concept) |
| D48 | Knight random walk: return time to a corner | S8 | 3 | 4 | 5 | 5 | 5 | 22 | **add** prob-knight-return-time |
| D49 | Cube: expected steps to the opposite corner | S8 search, quant lists | 3 | 3 | 5 | 2 | 5 | 18 | folded into prob-markov-hitting-times (test) |
| D50 | Rook/king/queen return times | S8 | 2 | 3 | 5 | 2 | 5 | 17 | folded into knight answer |
| D51 | Smallest common correlation of $n$ variables | S9 | 3 | 4 | 5 | 5 | 5 | 22 | **add** prob-equicorrelation-min |
| D52 | Correlation of min and max of two uniforms | general | 2 | 3 | 5 | 3 | 5 | 18 | reject |
| D53 | Inspection (waiting-time) paradox | S10 | 4 | 4 | 5 | 5 | 5 | 23 | **add** prob-inspection-paradox |
| D54 | Two busy tellers: probability you leave last | S11 | 3 | 3 | 5 | 5 | 5 | 21 | **add** prob-exponential-race (unequal rates, answer 4/9) |
| D55 | Alias method | S12 | 3 | 4 | 4 | 5 | 5 | 21 | **add** prob-alias-method |
| D56 | Absorbing chains: hitting times and absorption probabilities (code) | S4, S13 | 4 | 4 | 5 | 5 | 5 | 23 | **add** prob-markov-hitting-times |
| D57 | Stationary distribution by linear solve (code) | general | 3 | 3 | 5 | 2 | 5 | 18 | reject (gnn-pagerank covers stochastic-matrix power iteration; Kac covered by D48) |
| D58 | Ballot problem | S13 | 2 | 4 | 5 | 5 | 5 | 21 | **add** prob-ballot-problem |
| D59 | 100 prisoners (cycle structure) | S13 | 2 | 5 | 4 | 5 | 5 | 21 | not added (R = 2; combinatorics already at 4; size) |
| D60 | Buffon's needle | S13 | 2 | 3 | 5 | 4 | 5 | 19 | not added (geometric probability already at 4) |
| D61 | Meeting problem (7/16) | S7 style | 2 | 2 | 5 | 3 | 5 | 17 | reject |
| D62 | Mosteller: sock drawer | S7 | 1 | 2 | 5 | 3 | 5 | 16 | reject |
| D63 | Mosteller: successive wins | S7 | 2 | 3 | 5 | 4 | 5 | 19 | not added (R = 2) |
| D64 | Mosteller: flippant juror | S7 | 1 | 2 | 5 | 3 | 5 | 16 | reject |
| D65 | Mosteller: trials until first success | S7 | 2 | 1 | 5 | 1 | 5 | 14 | dup |
| D66 | Mosteller: coin in square | S7 | 1 | 2 | 5 | 3 | 5 | 16 | reject |
| D67 | Mosteller: chuck-a-luck | S7 | 1 | 2 | 5 | 3 | 5 | 16 | reject |
| D68 | Mosteller: craps | S7 | 2 | 3 | 5 | 3 | 5 | 18 | reject |
| D69 | Mosteller: prisoner's dilemma (jailer) | S7 | 2 | 3 | 5 | 2 | 5 | 17 | dup monty-hall |
| D70 | Mosteller: collecting coupons | S7 | 2 | 2 | 5 | 1 | 5 | 15 | dup |
| D71 | Mosteller: theater row | S7 | 1 | 2 | 5 | 3 | 5 | 16 | reject |
| D72 | Mosteller: twin knights | S7 | 1 | 2 | 5 | 3 | 5 | 16 | reject |
| D73 | Mosteller: birthday pairings and birthmates | S7 | 2 | 2 | 5 | 2 | 5 | 16 | dup |
| D74 | Mosteller: cliff-hanger | S7 | 2 | 3 | 5 | 2 | 5 | 17 | dup |
| D75 | Mosteller: bold vs cautious play | S7 | 2 | 4 | 4 | 4 | 4 | 18 | reject |
| D76 | Secretary problem | general | 3 | 4 | 5 | 3 | 5 | 20 | not added (optimal stopping covered by prob-reroll-die-game; size) |
| D77 | Red/black card game, optimal stopping by DP (code) | quant lists | 2 | 4 | 5 | 4 | 5 | 20 | not added (R = 2) |
| D78 | Rejection sampling of a high-dimensional ball (code) | general | 3 | 4 | 4 | 4 | 5 | 20 | not added (degeneracy in high dimension already in prob-is-variance-blowup) |
| D79 | Kelly criterion | quant lists | 2 | 3 | 5 | 5 | 5 | 20 | not added (finance-specific) |
| D80 | 1000 coins, one double-headed, 10 heads seen | quant lists | 3 | 3 | 5 | 2 | 5 | 18 | dup prob-bayes-base-rate |

## Removed items

| id | reason |
|---|---|
| prob-two-sixes-in-a-row | N = 2. It uses the same suffix-state chain and the same self-overlap shortcut as prob-hth-flips, which already mentioned "66". |
| prob-bertrand-box | Scored 16 with N = 2. The likelihood-ratio logic is identical to Monty Hall; its own answer said so. |
| prob-at-least-one-six | Scored 16: a one-line complement-rule drill. Its only interesting content (de Méré's proportional-reasoning error) is a better fit next to the birthday problem's quadratic-pairs point. |

## Merged items

| from | into | what moved |
|---|---|---|
| prob-two-sixes-in-a-row | prob-hth-flips | the general-alphabet version of the overlap rule ($1/P(\text{prefix})$), "66" = 42, and the $k$-in-a-row formula |
| prob-bertrand-box | prob-monty-hall | Bertrand's box as a second example of likelihood weighting |
| prob-at-least-one-six | prob-birthday-23 | de Méré's 4-roll vs 24-roll comparison and the union-bound explanation |
| D02, D04, D07, D23-D25, D28, D49, D50 (web) | new items | folded into the answers and tests of prob-concentration-sample-size, prob-fisher-cramer-rao, prob-markov-hitting-times, prob-ballot-problem, prob-knight-return-time |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| prob-concentration-sample-size | math | Limit theorems & moments | https://web.stanford.edu/class/archive/cs/cs109/cs109.1212/lectureNotes/LN28_bounds.pdf | 23 |
| prob-fisher-cramer-rao | math (hard) | Estimation | https://ocw.mit.edu/courses/18-650-statistics-for-applications-fall-2016/b6bf22e01213547707d09e588819e94f_MIT18_650F16_PSet4.pdf | 23 |
| prob-markov-hitting-times | code (medium) | Markov chains & martingales | https://www.techinterview.org/post/3233474561/random-walks-stopping-times-quant-interviews/ | 23 |
| prob-inspection-paradox | puzzle | Poisson processes | https://jakevdp.github.io/blog/2018/09/13/waiting-time-paradox/ | 23 |
| prob-change-of-variables | math | Sampling | https://mml-book.github.io/ (§6.7) | 22 |
| prob-knight-return-time | puzzle (hard) | Markov chains & martingales | https://www.johndcook.com/blog/2012/05/08/a-knights-random-walk/ | 22 |
| prob-equicorrelation-min | puzzle | Limit theorems & moments | https://honglizhaobob.github.io/math-problems/problems/2025-10-10-04-equicorrelation-matrix | 22 |
| prob-alias-method | code (hard) | Sampling | https://www.keithschwarz.com/darts-dice-coins/ | 21 |
| prob-exponential-race | puzzle | Poisson processes | https://www2.isye.gatech.edu/~sman/courses/6761/hw6f12solns.pdf | 21 |
| prob-ballot-problem | puzzle (hard) | Combinatorics | https://en.wikipedia.org/wiki/Bertrand%27s_ballot_theorem | 21 |
| prob-russian-roulette | puzzle (easy) | Conditional probability | https://brainstellar.com/puzzles/1 | 19 |

Every added item has a `source` field. Link chips point to stable public pages: Wikipedia, the MML book site, Schwarz's page, VanderPlas's blog, and Brainstellar. Three sources got no chip:
- J. D. Cook's blog, which returned 403 to automated fetches, so the URL could not be confirmed;
- the GitHub-pages problem note;
- the course homework PDF.

**Puzzle answers verified** by exact computation or simulation before adding:

| item | answer | check |
|---|---|---|
| knight | 168 | 63-equation first-step solve, and Kac with degree sum 336; simulation 170 ± noise |
| equicorrelation | $-1/4$ | min eigenvalue 0 at $\rho = -0.25$, negative at $-0.2501$ |
| inspection paradox | 20 | simulation, gap 19.999 and wait 10.01 |
| exponential race | 4/9 | $10^6$-sample simulation, 0.4448; expected time 2.00 |
| revolver | 3/4 | enumeration (spin gives 2/3) |
| ballot | 1/5 | enumeration of all 210 orders, 42 good |

Numbers in the new math items were also recomputed:
- Chebyshev 50,000, Hoeffding 18,445, CLT 9,604;
- log-normal mode $e^{\mu - \sigma^2}$, by numerical argmax;
- Uniform MLE MSE $2\theta^2/((n+1)(n+2))$, by simulation (0.01517 vs 0.01515).

**Code-item tests:** both new code items have 2 visible and 5 hidden tests, with expected values from independent sources.
- prob-alias-method: the implied-distribution formula computed from the tables, a separate sampler in `setup` (400k draws), zero-probability and $K = 1$ edge cases, and a 1000-category Dirichlet case.
- prob-markov-hitting-times: closed forms checked independently of the solver:
  - fair ruin $i(N-i)$ and $i/N$;
  - biased ruin $P_N = \frac{1-(q/p)^i}{1-(q/p)^N}$ with $\mathbb E[T] = (NP_N - i)/(p-q)$;
  - HTH = 10 (overlap rule);
  - cube corner to opposite corner = 10 (hand-solved by distance classes);
  - knight return = 168 (Kac);
  - target-order and one-hot checks.

**Mutation tests** (each planted bug fails at least one test):

| item | planted bug | failing tests |
|---|---|---|
| prob-alias-method | no scaling by $K$ | 0, 2, 3, 5, 6 |
| prob-alias-method | $l$ always pushed back to `large` | 2, 3, 5, 6 |
| prob-alias-method | `alias[s] = s` | 0, 2, 3, 5, 6 |
| prob-alias-method | residual $q_l - q_s$ instead of $q_l + q_s - 1$ | 0, 2, 3, 5, 6 |
| prob-markov-hitting-times | solves the transposed system | 1, 4, 5 |
| prob-markov-hitting-times | off by one step | 0-5 |
| prob-markov-hitting-times | targets not one-hot in `B` | 2, 6 |
| prob-markov-hitting-times | targets sorted (column order lost) | 2 |

## Edited kept items (concrete flaws only)

| id | flaw | fix |
|---|---|---|
| prob-mle-vs-map | Its core derivation (ridge = MAP with $\lambda = \sigma^2/\tau^2$, Laplace gives L1) duplicated ml-least-squares-gaussian-mle (N = 2; the ml pass flagged the same overlap). | Refocused on estimator theory: which loss makes the mean, median and mode Bayes-optimal; invariance (MLE and median are invariant, MAP and mean are not, with a worked Beta/logit example); priors as penalties kept brief, with a pointer to ml; Bernstein-von Mises, and why the prior never washes out in high dimension. Title, prompt, answer and key points rewritten; id unchanged. |
| prob-hth-flips, prob-monty-hall, prob-birthday-23 | (merge targets) | One paragraph each, from the removed puzzles. |

All other kept items were re-read against the added ones; no factual errors were found.

## Concepts that were missing (now filled)

- **Concentration inequalities** (Markov, Chebyshev, Hoeffding, sample sizes): theory used Hoeffding inside PAC proofs, but nothing asked for it directly. Now prob-concentration-sample-size.
- **Fisher information / Cramér-Rao / MLE asymptotics**: absent from every track except in prose (natural gradient, EWC). Now prob-fisher-cramer-rao.
- **Transformations of random variables** (change of variables, inverse transform, log-normal, Jacobians): now prob-change-of-variables.
- **Markov-chain computation**: only puzzles existed. Now prob-markov-hitting-times (code) and prob-knight-return-time (stationary distribution and Kac).
- **Poisson processes and memorylessness** (new concept): prob-inspection-paradox, prob-exponential-race.
- **Covariance structure**: prob-equicorrelation-min (PSD limits on correlation; ensemble variance floor).
- **Fast discrete sampling**: prob-alias-method.
- **Reflection principle**: prob-ballot-problem.

## Cross-track duplicates (for the other tracks' passes)

- **ml**: ml-least-squares-gaussian-mle owns "ridge = MAP". prob-mle-vs-map now only points to it.
- **rl**: rl-beta-posterior (Thompson-sampling Beta update) overlaps prob-beta-binomial-update. Probability keeps the conjugate update and predictive; rl keeps the bandit use. No action needed.
- **theory**: thy-ce-kl-perplexity re-derives $H(p,q) = H(p) + \mathrm{KL}(p\|q)$, which probability owns (prob-entropy-ce-kl). Theory's focus on perplexity and the irreducible loss is distinct; no action needed. thy-agnostic-bound / thy-pac-realizable-bound use Hoeffding, which is now stated and exercised in prob-concentration-sample-size.
- **posttraining**: post-reverse-kl-mode-seeking is the RLHF-specific case of prob-forward-vs-reverse-kl (general; probability owns KL basics). They are complementary.
- **bayes**: bay-posterior-vs-predictive mentions MAP's non-invariance in one line; prob-mle-vs-map treats it fully.
- **math**: prob-equicorrelation-min uses the eigenvalues of $\mathbf 1\mathbf 1^\top$, also used in math-psd-closure. Different questions.
- **graphs**: gnn-pagerank (stationary distribution by power iteration) is why the "stationary distribution" code candidate (D57) was rejected.

## Protocol notes

- Quant-interview lists (S4, S5) are dense with classics, but about 70% landed at N = 1 against our 23 puzzles. Their best use was confirming relevance and finding the few uncovered tools: hitting times, reflection, memorylessness.
- University material (CS109 bounds, 18.650 PSet 4, MML §6.7) produced the derivation items, which were the real gaps. This track's existing set was puzzle-heavy and light on estimation theory.
- Verifying every puzzle numerically, including the 20 existing ones, took under 5 minutes with one script and found no errors. The script also confirmed claims made inside answers (Penney 9/14, the airplane passenger-$k$ formula).
