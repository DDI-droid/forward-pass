# Quality pass: `causal` track

File: `content_src/causal.py` (id prefix `cau-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02/03.
Validation: `python tools/build.py content_src/rl.py content_src/causal.py content_src/timeseries.py` reports **98 items, 43 code items checked, 0 errors, 0 warnings** (causal: 28 items, 10 code).

## Summary

| | before | after |
|---|---|---|
| items | 21 | 28 (limit 17-28) |
| code | 8 (38%) | 10 (36%) |
| recall | 8 | 11 |
| math | 3 | 4 |
| intuition | 1 | 2 |
| puzzle | 1 | 1 |

- 20 existing items kept with ids unchanged; 1 removed (a puzzle duplicating a code item's example). 8 added, scoring 21-24/25.
- 1 factual flaw fixed (cau-do-vs-conditioning said "iff" and "sufficient condition" in the same sentence).
- Three concepts had a single item (Causal hierarchy, Causal discovery, Causality for LLM forecasting). After relabels and additions every concept has at least 2.
- Both new code items were mutation-tested: 7 planted bugs, all caught.

## Counts by concept

| concept | before | after | added | removed / relabelled |
|---|---|---|---|---|
| Potential outcomes | 2 | 2 | | |
| Graphs & d-separation | 2 | 2 | | |
| Identification | 2 | 3 | cau-manski-bounds | |
| Adjustment | 3 | 3 | cau-gformula-time-varying | cau-simpson-kidney (merged) |
| Propensity methods | 2 | 3 | cau-aipw | |
| Quasi-experiments | 3 | 4 | cau-rdd | |
| SCMs & counterfactuals (was "Counterfactuals" + "Causal hierarchy") | 2 + 1 | 3 | | 3 relabelled |
| DoWhy | 2 | 2 | | |
| Causal discovery | 1 | 2 | cau-markov-equivalence | |
| Causal ML (was "Causality for LLM forecasting") | 1 | 4 | cau-dml-orthogonal, cau-meta-learners, cau-invariance-shift | cau-llm-forecaster-consistency relabelled |

## Sources used

| # | source | what it gave |
|---|---|---|
| N1 | Brady Neal, *Introduction to Causal Inference* (course book, Dec 2020) https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf | ~40 "active reading exercises"; the source for meta-learners, doubly robust / DML, Manski and MTR/OTS bounds, linear sensitivity analysis, Markov equivalence, do-calculus proofs |
| N2 | Hernán & Robins, *Causal Inference: What If* https://www.hsph.harvard.edu/miguel-hernan/wp-content/uploads/sites/1268/2024/04/hernanrobins_WhatIf_26apr24.pdf | time-varying treatments, g-formula / IPW / MSMs (Part III), target trial emulation, selection bias |
| N3 | Cunningham, *Causal Inference: The Mixtape*, ch. 6 https://mixtape.scunning.com/06-regression_discontinuity | RDD assumptions, estimand, fuzzy RDD, density test, bandwidth guidance |
| N4 | datainterview.com causal inference interview questions (search snippets; the page returned HTTP 429) https://www.datainterview.com/blog/causal-inference-interview-questions | relevance: doubly robust, uplift / Qini, meta-learners, SUTVA, A/B vs observational |
| N5 | Papers: DML (arXiv 1608.00060), meta-learners (1706.03461), IRM (1907.02893) | statements in cau-dml-orthogonal, cau-meta-learners, cau-invariance-shift |
| N6 | DoWhy (py-why) https://github.com/py-why/dowhy | re-checked method names in the two kept DoWhy items |

All three arXiv links were checked against the arXiv API. The Mixtape and Neal URLs resolve (HTTP 200).

## Judge: existing items

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| cau-backdoor-adjust | code | 5 | 3 | 5 | 4 | 5 | 22 | keep (merge target) |
| cau-frontdoor-adjust | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| cau-ipw-ate-att | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| cau-did | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| cau-2sls | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| cau-d-separation | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| cau-ate-att-decomposition | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| cau-scm-counterfactual | code | 4 | 4 | 5 | 4 | 5 | 22 | keep, relabelled |
| cau-ladder | recall | 4 | 3 | 4 | 4 | 5 | 20 | keep, relabelled |
| cau-do-vs-conditioning | math | 5 | 3 | 4 | 4 | 4 | 20 | keep, **fixed** (K 4 -> 5) |
| cau-backdoor-frontdoor-criteria | recall | 5 | 4 | 4 | 3 | 5 | 21 | keep |
| cau-confounder-mediator-collider | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep |
| cau-identification-assumptions | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep |
| cau-counterfactual-three-steps | math | 4 | 4 | 5 | 3 | 5 | 21 | keep, relabelled (derivation twin of the SCM code item; adds the functional-form counterexample) |
| cau-dowhy-four-steps | recall | 3 | 3 | 4 | 4 | 4 | 18 | keep |
| cau-dowhy-refuters | recall | 3 | 3 | 4 | 4 | 4 | 18 | keep |
| cau-pc-algorithm | recall | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| cau-iv-late | recall | 5 | 4 | 4 | 3 | 5 | 21 | keep (concept twin of cau-2sls) |
| cau-propensity-balancing | math | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| cau-llm-forecaster-consistency | intuition | 3 | 4 | 3 | 4 | 4 | 18 | keep, relabelled |
| cau-simpson-kidney | puzzle | 4 | 2 | 5 | 2 | 5 | 18 | **remove**: N=2, same kidney-stone table, same computation and the same 0.054 answer as cau-backdoor-adjust's worked example |

## Judge: web candidates (40 collected, 8 added)

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| K01 | Naive estimator equals the associational difference | N1 | 3 | 1 | 5 | 1 | 5 | 15 | dup cau-ate-att-decomposition |
| K02 | Positivity-unconfoundedness trade-off (more covariates, less overlap) | N1 | 4 | 3 | 4 | 3 | 4 | 18 | reject |
| K03 | SUTVA = consistency + no interference | N1 | 4 | 2 | 4 | 1 | 5 | 16 | dup |
| K04 | Prove fork/collider independences | N1 | 3 | 2 | 4 | 1 | 5 | 15 | dup |
| K05 | d-separation practice questions | N1 | 4 | 3 | 5 | 1 | 5 | 18 | dup cau-d-separation |
| K06 | Interventions in SCMs and modularity | N1 | 3 | 3 | 3 | 2 | 4 | 15 | dup |
| K07 | When is a regression coefficient causal; M-bias | N1 | 4 | 3 | 4 | 2 | 5 | 18 | dup |
| K08 | Front-door proof steps | N1 | 3 | 4 | 4 | 2 | 5 | 18 | dup cau-frontdoor-adjust |
| K09 | Prove backdoor adjustment with do-calculus | N1 | 3 | 4 | 4 | 3 | 4 | 18 | reject |
| K10 | Unconfounded-children identifiability exercises | N1 | 2 | 3 | 3 | 3 | 4 | 15 | reject |
| K11 | S-, T-, X-learners, TARNet | N1, N4 | 5 | 4 | 4 | 5 | 4 | 22 | **add** cau-meta-learners |
| K12 | Why 1 - e(W) in the IPW denominator | N1 | 4 | 2 | 5 | 1 | 5 | 17 | dup cau-ipw-ate-att |
| K13 | Doubly robust / AIPW estimator | N1, N4 | 5 | 4 | 5 | 5 | 5 | 24 | **add** cau-aipw |
| K14 | Double ML: orthogonality, cross-fitting | N1, N5 | 4 | 5 | 4 | 5 | 4 | 22 | **add** cau-dml-orthogonal |
| K15 | No-assumption (Manski) bounds | N1 | 3 | 4 | 5 | 5 | 5 | 22 | **add** cau-manski-bounds (own numbers) |
| K16 | MTR / MTS / optimal-selection bounds | N1 | 2 | 4 | 4 | 3 | 4 | 17 | folded into K15 answer |
| K17 | Linear sensitivity analysis (bias = beta_u / alpha_u) | N1 | 3 | 4 | 4 | 3 | 4 | 18 | reject |
| K18 | E-value | VanderWeele & Ding 2017 | 3 | 3 | 5 | 3 | 5 | 19 | not added (size cap; named in cau-manski-bounds and cau-identification-assumptions) |
| K19 | Compliers / defiers strata; where exclusion is used | N1 | 4 | 3 | 4 | 2 | 5 | 18 | dup cau-iv-late |
| K20 | DiD identification | N1 | 4 | 3 | 4 | 1 | 5 | 17 | dup cau-did |
| K21 | Markov equivalence, CPDAG | N1 | 4 | 4 | 5 | 4 | 5 | 22 | **add** cau-markov-equivalence |
| K22 | NOTEARS acyclicity h(W) = tr(exp(W*W)) - d, as code | arXiv 1803.01422 | 3 | 4 | 4 | 5 | 4 | 20 | not added (size cap; NOTEARS named in cau-pc-algorithm) |
| K23 | LiNGAM / additive-noise orientation | N1 | 3 | 4 | 3 | 3 | 4 | 17 | reject (named in two answers) |
| K24 | Time-varying confounding: g-formula, IPW, MSMs | N2 | 4 | 5 | 4 | 5 | 4 | 22 | **add** cau-gformula-time-varying |
| K25 | Target trial emulation, immortal-time bias | N2 | 3 | 4 | 3 | 5 | 4 | 19 | not added (size cap) |
| K26 | Stabilized IP weights | N2 | 4 | 3 | 4 | 2 | 5 | 18 | dup cau-ipw-ate-att |
| K27 | Standardization (point-treatment g-formula) | N2 | 4 | 3 | 4 | 2 | 5 | 18 | dup cau-backdoor-adjust |
| K28 | Selection bias as collider bias | N2 | 4 | 3 | 4 | 2 | 5 | 18 | dup cau-confounder-mediator-collider |
| K29 | RDD: sharp/fuzzy, density test, bandwidth | N3 | 4 | 4 | 4 | 5 | 4 | 21 | **add** cau-rdd |
| K30 | Synthetic control | Mixtape | 3 | 4 | 4 | 5 | 4 | 20 | merged into cau-rdd |
| K31 | Uplift evaluation: Qini curves | N4 | 4 | 3 | 4 | 4 | 4 | 19 | merged into cau-meta-learners |
| K32 | When to run an A/B test vs an observational study | N4 | 4 | 2 | 3 | 3 | 4 | 16 | reject (systems owns experiment design) |
| K33 | SUTVA violations in networks and marketplaces | N4 | 4 | 3 | 4 | 2 | 4 | 17 | dup cau-identification-assumptions |
| K34 | Causality and distribution shift: ICP, IRM, anticausal learning | N5 | 4 | 4 | 4 | 5 | 4 | 21 | **add** cau-invariance-shift |
| K35 | Mediation: natural direct / indirect effects | Pearl Primer | 3 | 4 | 4 | 5 | 4 | 20 | not added (size cap) |
| K36 | Path coefficients in linear SEMs | Pearl Primer | 3 | 3 | 5 | 4 | 5 | 20 | not added (size cap) |
| K37 | Probability of necessity / sufficiency bounds | Pearl | 2 | 4 | 4 | 4 | 4 | 18 | reject |
| K38 | CUPED | systems | 4 | 4 | 4 | 1 | 5 | 18 | xtrack (sys-invent-cuped) |
| K39 | Nearest-neighbour propensity matching, as code | N1 | 3 | 3 | 5 | 3 | 5 | 19 | not added (size cap; overlaps IPW and balancing) |
| K40 | Causal forests / honest splitting | N4 | 3 | 4 | 3 | 4 | 3 | 17 | reject |

Six candidates scored 19-20 and fill real gaps (E-value, NOTEARS, target trial emulation, mediation, linear SEM paths, matching) but were not added: the file is at its 1.35x limit (28). Mediation (20) and NOTEARS (20) are the best next additions if the limit is raised.

## Removed items

| id | reason |
|---|---|
| cau-simpson-kidney | Scored 18 with N=2: the same kidney-stone table, the same backdoor computation and the same answer (A better by 5.4 points) as the worked example and first test of cau-backdoor-adjust. |

## Merged items

| from | into | what moved |
|---|---|---|
| cau-simpson-kidney | cau-backdoor-adjust | the raw counts per stratum, the 263-of-350 assignment imbalance, and the adjusted 0.8325 vs 0.7789 computation |
| K16 | cau-manski-bounds | monotone treatment response and selection bounds, sensitivity analysis as the middle ground |
| K30 | cau-rdd | synthetic control (weights, placebo inference, relation to parallel trends) |
| K31 | cau-meta-learners | Qini / uplift curves, policy value, binned calibration |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| cau-aipw | code | Propensity methods | https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf | 24 |
| cau-markov-equivalence | code | Causal discovery | https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf | 22 |
| cau-manski-bounds | puzzle | Identification | https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf | 22 |
| cau-dml-orthogonal | math | Causal ML | https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf (+ arXiv 1608.00060) | 22 |
| cau-meta-learners | recall | Causal ML | https://bradyneal.github.io/Introduction_to_Causal_Inference-Dec17_2020-Neal.pdf (+ arXiv 1706.03461) | 22 |
| cau-gformula-time-varying | intuition | Adjustment | https://www.hsph.harvard.edu/miguel-hernan/wp-content/uploads/sites/1268/2024/04/hernanrobins_WhatIf_26apr24.pdf | 22 |
| cau-invariance-shift | recall | Causal ML | https://arxiv.org/abs/1907.02893 | 21 |
| cau-rdd | recall | Quasi-experiments | https://mixtape.scunning.com/06-regression_discontinuity | 21 |

The What If PDF has no link chip, because it is a versioned upload rather than a stable page; it is recorded in `source`.

**Code-item tests**:
- cau-aipw: 2 visible and 3 hidden tests. Expected values come from an explicit per-unit loop with the case split on t; a perfect-outcome-model case (the estimate equals mean(mu1 - mu0) for any e); and two 40k-sample double-robustness simulations, one with correct propensities and a wrong (zero) outcome model, one with wrong propensities (0.5) and a correct outcome model, where the naive difference is confirmed to be off by more than 1.
- cau-markov-equivalence: 2 visible and 5 hidden tests. Every expected value was confirmed by brute force: enumerating all d-separation statements in both graphs with the existing cau-d-separation solution.

**Planted bugs** (all caught):

| item | planted bug | failing tests |
|---|---|---|
| cau-aipw | residual sign flipped | 0, 2, 3 |
| | e in both denominators | 0, 2, 3 |
| | pure IPW (outcome model dropped) | 0, 1, 2, 4 |
| | standard error with ddof=0 | 0, 2 |
| cau-markov-equivalence | shielded colliders counted as v-structures | 3 |
| | directed edge sets compared | 0, 2, 3, 4, 5 |
| | skeleton check skipped | 6 |

## Edited kept items

| id | flaw | fix |
|---|---|---|
| cau-do-vs-conditioning | "P(y\|do(x)) = P(y\|x) iff all backdoor paths are blocked by the empty set (sufficient condition...)": contradictory, and the "iff" is false (equality can also hold by exact cancellation). | Now: the empty set satisfying the backdoor criterion is sufficient (rule 2), not necessary; numerical coincidence through cancellation is possible. |
| cau-backdoor-adjust | merge target | answer now carries the Simpson puzzle's counts and the adjusted computation |
| cau-ladder, cau-scm-counterfactual, cau-counterfactual-three-steps | single-item concept "Causal hierarchy" | relabelled to "SCMs & counterfactuals" |
| cau-llm-forecaster-consistency | single-item concept | relabelled to "Causal ML" |

Other kept items were fact-checked (G8 adjustment sets, kidney-stone rates, the XOR counterfactual example, DoWhy method names, Predd et al. Brier dominance); no other errors.

## Concepts that were missing (now filled)

- **Doubly robust estimation**: mentioned in one sentence only. Now cau-aipw (code, with influence-function SE).
- **Causal ML / heterogeneous effects**: no CATE, DML or uplift content. Now cau-dml-orthogonal, cau-meta-learners.
- **Partial identification and bounds**: none. Now cau-manski-bounds.
- **Causal discovery** beyond PC: now cau-markov-equivalence (the identifiability limit of discovery).
- **Time-varying treatments / g-methods** (Hernán & Robins Part III): none. Now cau-gformula-time-varying.
- **Regression discontinuity and synthetic control**: none. Now cau-rdd.
- **Causality and distribution shift (IRM/ICP)**: none. Now cau-invariance-shift.
- Still thin, by size limit: mediation analysis, target trial emulation, E-values.

## Cross-track duplicates

- **systems**: A/B-test statistics and CUPED (sys-ab-ztest, sys-invent-cuped, sys-peeking) are owned by systems; K32/K38 were not added here.
- **interp**: the "Causal interventions" concept (int-activation-patching, int-causal-abstraction) uses causal language for mechanistic interpretability; it does not duplicate these items.
- **timeseries** (mine): cau-llm-forecaster-consistency's Brier-dominance argument overlaps ts-proper-scoring-rules / ts-brier-proper-proof slightly; kept, different question.
- **rl** (mine): cau-gformula-time-varying notes that its IPW weights are per-decision importance ratios (rl-is-off-policy-eval); intentional cross-reference, not a duplicate.
