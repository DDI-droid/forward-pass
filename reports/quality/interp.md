# Quality pass: `interp` track

File: `content_src/interp.py` (id prefix `int-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02/03.
Validation: `python tools/build.py content_src/interp.py` reports **44 items, 15 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 33 | 44 (limit 27-44) |
| code | 11 (33%) | 15 (34%) |
| recall | 15 | 21 |
| math | 3 | 4 |
| intuition | 2 | 2 |
| puzzle | 2 | 2 |

- 32 existing items kept with ids unchanged. 1 removed (trivial duplicate puzzle). 12 added, each scoring at least 20/25.
- **Independent tests for every kept code item.** The brief noted that some interp tests had been filled from the reference solution. Two checks were made:
  1. All 55 existing tests of the 11 kept code items were re-run against a separately written reference implementation. Each used a different method: explicit loops, finite-difference gradients, augmented least squares, dictionary-based scoring, threshold sweeps. All 55 passed, so the existing expected values are confirmed independently.
  2. Each of the 11 items gained at least one new hidden test whose expected value is a **hand calculation** (12 new tests in total). Derivations are below.

## Counts by concept

| concept | before | after | added | removed |
|---|---|---|---|---|
| Transformer circuits | 3 | 8 | int-dla-logit-diff, int-ov-copying, int-circuit-discovery, int-modadd-fourier, int-comp-score-baseline | |
| Superposition & SAEs | 5 | 6 | int-topk-sae | |
| Logit lens & probing | 4 | 5 | int-othello-world-model | |
| Causal interventions | 4 | 5 | int-ablation-self-repair | |
| Steering & latent knowledge | 3 | 4 | int-semantic-entropy | |
| Privacy & fairness | 4 | 5 | int-unlearning | |
| Alignment & oversight | 3 | 3 | int-deceptive-alignment | int-w2s-pgr |
| Foundations | 1 | 2 | int-linear-representation | |
| Attribution | 4 | 4 | | |
| Red-teaming | 2 | 2 | | |

Foundations was below the 2-item minimum before this pass. Transformer circuits, the core of mech-interp interviews, had only 3 items and no weights-based or DLA exercise.

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | ARENA 3.0 chapter 1 solutions https://github.com/callummcdougall/ARENA_3.0 (parts 1.2 intro to mech interp, 1.4 IOI, 1.5 grokking, Othello-GPT, SAEs, balanced brackets) | DLA, full OV circuit diagonal test, composition scores and their random baseline, ablation by template, Fourier exercises, Othello probe algebra |
| S2 | Neel Nanda's mech-interp glossary https://www.neelnanda.io/mechanistic-interpretability/glossary | copying score via eigenvalues, ablation types, self-repair, composition caveats |
| S3 | transformer-circuits.pub: Framework https://transformer-circuits.pub/2021/framework/index.html ; Circuit Tracing methods https://transformer-circuits.pub/2025/attribution-graphs/methods.html ; crosscoders | cross-layer transcoders, local replacement model, attribution graphs |
| S4 | SAE literature: Gao et al. https://arxiv.org/abs/2406.04093 (abstract checked) ; JumpReLU https://arxiv.org/abs/2407.14435 ; Gated https://arxiv.org/abs/2404.16014 ; absorption https://arxiv.org/abs/2409.14507 ; SAEBench https://arxiv.org/abs/2503.09532 | TopK + AuxK, SAE variants |
| S5 | Conmy et al. ACDC https://arxiv.org/abs/2304.14997 (abstract checked: 68 of 32,000 edges) ; EAP https://arxiv.org/abs/2310.10348 | circuit discovery |
| S6 | Nanda et al. progress measures https://arxiv.org/abs/2301.05217 (abstract checked) | modular addition mechanism and training phases |
| S7 | Li et al. https://arxiv.org/abs/2210.13382 ; Nanda, Lee & Wattenberg https://arxiv.org/abs/2309.00941 (abstract checked) | Othello-GPT |
| S8 | Park et al. https://arxiv.org/abs/2311.03658 ; Engels et al. https://arxiv.org/abs/2405.14860 (abstract checked) | linear representation hypothesis and circular features |
| S9 | McGrath et al., Hydra effect https://arxiv.org/abs/2307.15771 ; copy suppression https://arxiv.org/abs/2310.04625 | self-repair |
| S10 | Sleeper Agents https://arxiv.org/abs/2401.05566 ; Alignment Faking https://arxiv.org/abs/2412.14093 (both abstracts checked: 14%, 78%) ; Anthropic "probes catch sleeper agents" | deceptive alignment |
| S11 | WMDP / RMU https://arxiv.org/abs/2403.03218 (abstract checked: 3,668 questions) ; TOFU https://arxiv.org/abs/2401.06121 | unlearning |
| S12 | Kuhn et al. semantic uncertainty https://arxiv.org/abs/2302.09664 (abstract checked) | semantic entropy |
| S13 | Anthropic CoT faithfulness https://arxiv.org/abs/2505.05410 ; CoT monitoring https://arxiv.org/abs/2503.11926 ; password-locked models https://arxiv.org/abs/2405.19550 ; autointerp https://arxiv.org/abs/2410.13928 | judged; not added (see table) |

A research subagent collected 51 candidates from S1-S13. Every number that went into an added item was rechecked in this pass against the arXiv abstract. Claims the subagent marked as memory-only were either left out or stated qualitatively; examples are the RMU formulation details and the Othello probe accuracies.

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| int-logit-lens | code | 5 | 3 | 5 | 4 | 5 | 22 | keep, +2 hand tests |
| int-probe-selectivity | code | 4 | 4 | 4 | 4 | 5 | 21 | keep, +1 hand test |
| int-activation-patching | code | 5 | 4 | 4 | 4 | 5 | 22 | keep, +1 hand test |
| int-sae-forward | code | 5 | 3 | 5 | 4 | 5 | 22 | keep, +1 hand test |
| int-integrated-gradients | code | 4 | 3 | 5 | 4 | 5 | 21 | keep, +1 hand test |
| int-grad-times-input | code | 3 | 2 | 5 | 3 | 5 | 18 | keep, +1 hand test |
| int-steering-vector | code | 5 | 3 | 5 | 4 | 5 | 22 | keep, +1 hand test |
| int-head-scores | code | 4 | 3 | 5 | 4 | 5 | 21 | keep, +1 hand test |
| int-superposition-toy | code | 4 | 4 | 4 | 4 | 5 | 21 | keep, +1 hand test |
| int-mia-tpr-low-fpr | code | 3 | 3 | 5 | 5 | 5 | 21 | keep, +1 hand test |
| int-asr-cluster-bootstrap | code | 3 | 3 | 4 | 4 | 5 | 19 | keep, +2 hand tests |
| int-mech-vs-posthoc | recall | 4 | 3 | 3 | 4 | 4 | 18 | keep |
| int-residual-stream | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| int-ioi-circuit | recall | 5 | 4 | 4 | 5 | 4 | 22 | keep |
| int-superposition | recall | 5 | 4 | 4 | 3 | 5 | 21 | keep |
| int-sae-failure-modes | recall | 5 | 5 | 4 | 4 | 4 | 22 | keep |
| int-probing-pitfalls | recall | 5 | 4 | 4 | 3 | 5 | 21 | keep |
| int-patching-practice | recall | 5 | 4 | 4 | 3 | 4 | 20 | keep |
| int-attribution-patching | math | 4 | 5 | 4 | 4 | 4 | 21 | keep |
| int-causal-abstraction | recall | 4 | 5 | 4 | 5 | 4 | 22 | keep |
| int-attribution-axioms | recall | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| int-ig-product | math | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| int-steering-repe | recall | 5 | 4 | 4 | 3 | 4 | 20 | keep |
| int-ccs-elk | recall | 4 | 4 | 4 | 5 | 4 | 21 | keep |
| int-spec-gaming | recall | 5 | 4 | 4 | 5 | 4 | 22 | keep |
| int-scalable-oversight-w2s | recall | 4 | 4 | 3 | 5 | 4 | 20 | keep |
| int-redteam-taxonomy | recall | 4 | 3 | 3 | 5 | 4 | 19 | keep |
| int-privacy-memorization | recall | 3 | 4 | 4 | 4 | 4 | 19 | keep |
| int-fairness-impossibility | math | 3 | 4 | 4 | 5 | 5 | 21 | keep |
| int-invent-sae | intuition | 4 | 4 | 4 | 3 | 5 | 20 | keep (intuition twin of int-sae-forward) |
| int-invent-tuned-lens | intuition | 4 | 4 | 4 | 3 | 4 | 19 | keep (intuition twin of int-logit-lens) |
| int-canary-exposure | puzzle | 2 | 2 | 5 | 4 | 5 | 18 | keep |
| int-w2s-pgr | puzzle | 3 | 1 | 5 | 2 | 5 | 16 | **remove** |

Near-duplicate pairs kept on purpose. Each pairs an implementation with a concept or intuition question:
- int-sae-forward / int-invent-sae
- int-logit-lens / int-invent-tuned-lens
- int-steering-vector / int-steering-repe
- int-superposition-toy / int-superposition
- int-grad-times-input / int-ig-product (b)

## New hand-calculated tests on kept code items

| item | test | hand derivation |
|---|---|---|
| int-logit-lens | `resid [[3,1,2]]`, β = [0,0,5], W_U = I, k = 3 → `[[2,0,1]]` | centred [1,−1,0]/√(2/3) ≈ [1.22, −1.22, 0], + β → [1.22, −1.22, 5] |
| int-logit-lens | `[[1,1,0]]`, W_U = I, k = 3 → `[[0,1,2]]` | logits [0.71, 0.71, −1.41]; tie broken toward the lower id |
| int-probe-selectivity | X = [0,1,2], y = [0,1,1], λ = 2, test x = [0.4, 1.5] → (1.0, 0.5, 0.5) | t̄ = 1/3, w = 2/(2+λ) = 0.5, b = −1/6. Probe at 0.4 → +0.033 (positive); with λ = 0 it would be negative, so λ and the unpenalized intercept both matter. Control: w = −0.5, b = 1/6 → predictions [0, 0] vs [0, 1] |
| int-activation-patching | d = 1, heads 1 and 2, ReLU MLP, x_c = 1, x_k = −1 → (8, −4, [1/6, 1/3]) | clean r = 4 → 8; corrupt r = −4 → −4 (ReLU off); patch h0: r = −2 → −2; patch h1: r = 0 → 0 |
| int-sae-forward | X = [[1,1]], b_dec = [1,0], b_enc = [0,−.5], W_dec rows scaled 2 and 3 → ([[1, .5]], 0.35, 1) | f = ReLU([0,1] + [0,−.5]) = [0, .5]; x̂ = [1, .5]; MSE 0.25 + 0.2·0.5 |
| int-integrated-gradients | 1-D, x = 2, m = 2 → IG = 2 − tanh²1 − tanh²2 | gradients at the points 1 and 2, averaged, times Δx = 2 |
| int-grad-times-input | x = [2,−1], W = [[1,1],[1,−1]], b = [0,.5], v = [3,−1], c = 1 → ([4,−4], 0.5) | z = [1, 3.5], both active; ∇ = Wᵀv = [2, 4] |
| int-steering-vector | v = [2,0]; H = [[1,1]], w = [1,1], α = .5 → σ(2), σ(3), σ(1) | add: [2,1]; ablate: [0,1] |
| int-head-scores | 4 tokens [1,2,1,1], hand pattern → (1.3/3, 0.65) | prev: (.5 + .6 + .2)/3; induction: row 2 → A[2,1] = .6, row 3 → A[3,1] + A[3,3] = .7 |
| int-superposition-toy | W cols [1,0], [0,2], [1,0] → interference [1,0,1], dims [.5,1,.5], loss 0.25 | Ŵ₀·W = [1,0,1]; feature 1 is orthogonal; reconstruction [1, 0, 0.5] vs [1, 0, 0] |
| int-mia-tpr-low-fpr | members [3,2,2,1], non-members [2,1,0,0], FPR ≤ .25 → (0.75, 0.5) | t = 1: TPR .75 at FPR .25; t = 0: advantage 1 − .5 |
| int-asr-cluster-bootstrap | one prompt [[1,0,0,1]] → CI (0.5, 0.5) | every resample is the same row (a per-attempt bootstrap would give a wide interval) |
| int-asr-cluster-bootstrap | rows [1,1], [0,0], 4,000 resamples → CI (0, 1) | resample means 0, .5, 1 with probabilities ¼, ½, ¼ |

## Judge: web candidates (51 collected, 12 added after merging)

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Direct logit attribution per component (code) | S1 | 5 | 4 | 5 | 4 | 5 | 23 | **add** int-dla-logit-diff |
| 2 | Full OV circuit diagonal test (code) | S1 | 4 | 4 | 4 | 5 | 5 | 22 | **add** int-ov-copying |
| 3 | Copying score from OV eigenvalues (puzzle) | S2 | 4 | 3 | 5 | 4 | 5 | 21 | merged into #2 |
| 4 | Composition-score matrices (code) | S1 | 3 | 3 | 4 | 4 | 4 | 18 | reject (the glossary calls the score fuzzy) |
| 5 | Random baseline of the composition score (puzzle) | S1 | 3 | 4 | 4 | 5 | 4 | 20 | **add** int-comp-score-baseline (closed form 1/√d derived here) |
| 6 | Previous-token head from positional weights (code) | S1 | 3 | 3 | 4 | 2 | 5 | 17 | dup int-head-scores |
| 7 | Zero vs mean vs resample ablation | S2, S1 | 4 | 4 | 4 | 4 | 4 | 20 | **add** (with #9) int-ablation-self-repair |
| 8 | Ablation types on a toy MLP (code) | S2 | 3 | 3 | 4 | 3 | 5 | 18 | folded into #7 |
| 9 | Hydra effect: large DLA, small ablation effect | S9 | 5 | 4 | 4 | 4 | 4 | 21 | merged into #7 |
| 10 | Copy suppression and negative heads | S9 | 4 | 3 | 4 | 3 | 4 | 18 | folded into #7 |
| 11 | Linearize LN by least squares (code) | S1 | 2 | 3 | 4 | 4 | 3 | 16 | reject |
| 12 | Random squared-cosine baseline (puzzle) | S1 | 2 | 1 | 5 | 3 | 5 | 16 | reject (trivial) |
| 13 | Modular addition Fourier mechanism | S6, S1 | 4 | 5 | 4 | 5 | 4 | 22 | **add** int-modadd-fourier (math) |
| 14 | Real Fourier basis and key frequencies (code) | S1 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| 15 | Excluded and restricted loss (code) | S1 | 3 | 4 | 3 | 4 | 4 | 18 | folded into #13's answer |
| 16 | Othello-GPT linear world model | S7 | 4 | 4 | 4 | 5 | 4 | 21 | **add** int-othello-world-model |
| 17 | Othello probe algebra and contributions (code) | S1 | 3 | 3 | 3 | 4 | 4 | 17 | reject |
| 18 | Probe-direction flip (puzzle) | S1 | 2 | 2 | 5 | 3 | 5 | 17 | reject |
| 19 | TopK SAE plus AuxK dead-latent loss (code) | S4 | 5 | 4 | 4 | 4 | 4 | 21 | **add** int-topk-sae |
| 20 | JumpReLU straight-through gradients (puzzle) | S4 | 4 | 4 | 3 | 3 | 4 | 18 | reject (multi-valued answer; mentioned in #19) |
| 21 | Gated SAEs | S4 | 4 | 3 | 4 | 3 | 4 | 18 | reject (in int-sae-failure-modes) |
| 22 | L1 shrinkage derivation (math) | S4 | 4 | 3 | 5 | 2 | 5 | 19 | dup int-sae-failure-modes |
| 23 | SAE evaluation metrics: L0, FVU, CE recovered (code) | S4 | 4 | 3 | 5 | 3 | 4 | 19 | eligible, not added (overlaps int-sae-forward / int-sae-failure-modes; size cap) |
| 24 | Why decoder norms must be fixed (puzzle) | S3 | 3 | 2 | 4 | 1 | 5 | 15 | dup int-sae-forward |
| 25 | Feature absorption L0 (puzzle) | S4 | 4 | 3 | 4 | 3 | 4 | 18 | reject |
| 26 | SAEBench and Matryoshka SAEs | S4 | 3 | 3 | 4 | 4 | 3 | 17 | reject |
| 27 | Transcoders vs SAEs | S3 | 4 | 4 | 4 | 4 | 4 | 20 | merged into #28 |
| 28 | Cross-layer transcoders and attribution graphs | S3 | 5 | 5 | 4 | 5 | 4 | 23 | **add** (with #27, #31, #32) int-circuit-discovery |
| 29 | Graph influence and pruning (code) | S3 | 4 | 4 | 4 | 4 | 3 | 19 | eligible, not added (size cap) |
| 30 | Crosscoders and model diffing | S3 | 4 | 4 | 3 | 4 | 3 | 18 | reject |
| 31 | ACDC | S5 | 4 | 4 | 4 | 4 | 5 | 21 | merged into #28 |
| 32 | Edge attribution patching (code) | S5 | 4 | 4 | 3 | 3 | 4 | 18 | folded into #28 (node-level math is in int-attribution-patching) |
| 33 | Linear representation hypothesis and counterexamples | S8 | 4 | 4 | 4 | 4 | 4 | 20 | **add** int-linear-representation |
| 34 | Circular feature rotation by Procrustes (code) | S8 | 2 | 3 | 4 | 4 | 3 | 16 | reject |
| 35 | Inner vs outer alignment, deceptive alignment | S10 | 5 | 4 | 4 | 5 | 4 | 22 | **add** (with #36, #38) int-deceptive-alignment |
| 36 | Sleeper agents and defection probes | S10 | 5 | 4 | 4 | 5 | 4 | 22 | merged into #35 |
| 37 | Defection-probe AUROC (code) | S10 | 3 | 2 | 5 | 2 | 4 | 16 | dup (ml-roc-auc-mann-whitney, int-steering-vector) |
| 38 | Alignment faking and the compliance gap | S10 | 5 | 4 | 4 | 5 | 4 | 22 | merged into #35 |
| 39 | Password-locked models and elicitation | S13 | 4 | 4 | 4 | 4 | 3 | 19 | eligible, not added (size cap) |
| 40 | Dangerous-capability evaluations | S13 | 4 | 3 | 3 | 4 | 3 | 17 | reject |
| 41 | WMDP and RMU | S11 | 4 | 4 | 4 | 5 | 3 | 20 | **add** (with #42) int-unlearning |
| 42 | Why chance accuracy is not unlearning | S11 | 4 | 4 | 4 | 4 | 4 | 20 | merged into #41 |
| 43 | Kolmogorov–Smirnov forget quality (code) | S11 | 2 | 3 | 4 | 4 | 3 | 16 | reject |
| 44 | Semantic entropy by hand (puzzle) | S12 | 4 | 3 | 5 | 4 | 5 | 21 | used as #45's visible test |
| 45 | Semantic entropy with an entailment oracle (code) | S12 | 4 | 4 | 5 | 5 | 4 | 22 | **add** int-semantic-entropy |
| 46 | CoT faithfulness of reasoning models | S13 | 5 | 4 | 4 | 2 | 4 | 19 | xtrack (reasoning: rsn-cot-faithfulness) |
| 47 | Faithfulness score with switch correction (code) | S13 | 3 | 3 | 3 | 3 | 3 | 15 | reject |
| 48 | CoT monitoring and obfuscation | S13 | 5 | 4 | 4 | 2 | 4 | 19 | dup int-spec-gaming (obfuscation caveat) |
| 49 | Auto-interp simulate-and-score (code) | S13 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| 50 | Feature visualization | S13 | 3 | 3 | 3 | 4 | 3 | 16 | reject |
| 51 | Function vectors | S1 | 3 | 3 | 4 | 3 | 4 | 17 | reject |

## Removed items

| id | reason |
|---|---|
| int-w2s-pgr | Scored 16. One-line arithmetic, (83 − 62)/(90 − 62), on a formula already defined in int-scalable-oversight-w2s (D 1, N 2). |

## Merged items

| from (web) | into | what moved |
|---|---|---|
| #3 | int-ov-copying | eigenvalue copying score, computed through the small h×h matrix |
| #8, #9, #10 | int-ablation-self-repair | Hydra effect, copy-suppression heads, constant-neuron zero-ablation trap |
| #15 | int-modadd-fourier | restricted and excluded loss as progress measures |
| #27, #31, #32 | int-circuit-discovery | ACDC, edge attribution patching, transcoders, cross-layer transcoders and attribution graphs |
| #36, #38 | int-deceptive-alignment | Sleeper Agents, Alignment Faking, defection probes |
| #42 | int-unlearning | relearning attacks and stronger tests |
| #44 | int-semantic-entropy | the 6/3/1 cluster example as a visible test |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| int-dla-logit-diff | code | Transformer circuits | https://github.com/callummcdougall/ARENA_3.0 | 23 |
| int-circuit-discovery | recall | Transformer circuits | https://transformer-circuits.pub/2025/attribution-graphs/methods.html | 23 |
| int-ov-copying | code | Transformer circuits | https://github.com/callummcdougall/ARENA_3.0 | 22 |
| int-modadd-fourier | math | Transformer circuits | https://arxiv.org/abs/2301.05217 | 22 |
| int-deceptive-alignment | recall | Alignment & oversight | https://arxiv.org/abs/2412.14093 | 22 |
| int-semantic-entropy | code | Steering & latent knowledge | https://arxiv.org/abs/2302.09664 | 22 |
| int-topk-sae | code | Superposition & SAEs | https://arxiv.org/abs/2406.04093 | 21 |
| int-othello-world-model | recall | Logit lens & probing | https://arxiv.org/abs/2309.00941 | 21 |
| int-ablation-self-repair | recall | Causal interventions | https://www.neelnanda.io/mechanistic-interpretability/glossary | 21 |
| int-linear-representation | recall | Foundations | https://arxiv.org/abs/2405.14860 | 20 |
| int-unlearning | recall | Privacy & fairness | https://arxiv.org/abs/2403.03218 | 20 |
| int-comp-score-baseline | puzzle | Transformer circuits | https://github.com/callummcdougall/ARENA_3.0 | 20 |

Every added item has a `source` field and `links` chips (arXiv abs pages, transformer-circuits.pub, the ARENA GitHub repo, Nanda's glossary).

**Code-item tests.** Each new code item has 2 visible and 4-5 hidden tests. Expected values are independent of the solution:
- **int-dla-logit-diff:** hand case Σ = [1,2,0] → contribution 2/√(2/3 + ε); γ = [1,2,3] case → [1/3, 14/3]/σ. A separate brute-force `_true_ld` helper recomputes the full logit difference to check completeness on random inputs.
- **int-ov-copying:** hand cases (identity → (2/3, 1); W_U = −I → (0, −1); rotation → (1/3, 0); eigenvalues {2, −1} → (1/3, 1/3); 1±i → (1/3, 1/√2)). A brute-force `_brute_ov` loops over the full V×V matrix and its eigenvalues.
- **int-topk-sae:** hand cases with P = [1, 2, 3] (aux term 2.5 × 0.1), an all-negative row (L0 = 0), a large negative pre-activation, a tie, and a b_pre shift.
- **int-semantic-entropy:** hand entropies for the clusters {0.8, 0.2}, {6, 3, 1}/10 and {2, 1}/3, a non-transitive case, a one-way entailment case, and a −1000 log-prob stability case.

**Planted bugs (all caught):**
- **int-dla-logit-diff:**
  - no per-component centring: caught by 4 tests;
  - each component's own σ: caught by 4;
  - γ ignored: caught by 3.
- **int-ov-copying:**
  - eigenvalues of W_OW_V only: caught by 2;
  - argmax over columns: caught by 2;
  - |Re λ| in the denominator: initially not caught, so the 1±i test was added; now caught by 1.
- **int-topk-sae:**
  - select by |pre-activation|: caught by 1;
  - aux over all latents: caught by 2;
  - no b_pre subtraction: caught by 1;
  - no ReLU after TopK: caught by 1.
- **int-semantic-entropy:**
  - one-way entailment: initially not caught, so the one-way test was corrected; now caught by 1;
  - join a cluster via any member: caught by 1;
  - naive exp normalization: caught by 1.

## Concepts that were missing (now filled)

- **Weights-based circuit analysis.** There was no direct logit attribution, OV/QK full-circuit or composition exercise, the standard first exercises in ARENA and MATS work. Added DLA (code), OV copying (code) and the composition-score baseline (puzzle).
- **Automated circuit discovery and attribution graphs** (ACDC → EAP → transcoders / CLTs). Only node-level attribution patching was present.
- **Ablation methodology and self-repair.** Flagged by the transformers pilot (its C85).
- **Mechanism case studies beyond IOI and induction:** modular addition (Fourier) and Othello-GPT.
- **Modern SAE training:** TopK with the AuxK dead-latent loss.
- **Foundations:** the linear representation hypothesis and its counterexamples. The concept had 1 item before.
- **Safety topics absent from every track:** deceptive alignment and model organisms (Sleeper Agents, Alignment Faking), machine unlearning, and hallucination detection by semantic entropy.

## Cross-track duplicates (for the other tracks' passes)

- **dl:** `dl-grokking` explains grokking and summarizes Nanda et al.'s Fourier circuit in one sentence. int-modadd-fourier owns the mechanism derivation. Suggest dl keep the phenomenology and point to interp.
- **transformers:** `tf-induction-heads` vs int-head-scores (already noted by the pilot). Both kept; different angles.
- **reasoning:** CoT faithfulness lives in `rsn-cot-faithfulness`. Web candidate #46 (Anthropic's 2025 hint-verbalization study) belongs there, not in interp.
- **ml:** `ml-roc-auc-mann-whitney` owns AUROC computation (web candidate #37 rejected for that reason).

## Process notes

- Interrupted once by a usage limit. Both track files were backed up first, and the per-track helper scripts (independent reference implementations, extra tests, mutation runner) are in a scratchpad subfolder (`rsn_int/`). The scratch content files were deleted after the items moved into the track file.
- The independent-implementation check is cheap and decisive. It ran the 11 existing code items' 55 tests through `tools/build.run_code` with alternative implementations in about one minute and confirmed every hard-coded expected value. It also makes hand-computed tests easy to add, because each one is checked against two implementations.
