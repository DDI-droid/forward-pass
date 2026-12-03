# Quality pass: `dl` track

File: `content_src/dl.py` (id prefix `dl-`). Protocol: `QUALITY_PASS.md`, including step 0 (read `_titles.tsv` and the transformers pilot). Run date: 2026-12-02.
Validation: `python tools/build.py content_src/dl.py` reports **69 items, 29 code items checked, 0 errors, 0 warnings**. The scratch file `content_src/_scratch_dl.py` was validated the same way (13 items, 0 errors) and then deleted.

## Summary

| | before | after |
|---|---|---|
| items | 57 | 69 (limit 46-76) |
| code | 26 (46%) | 29 (42%) |
| recall | 18 | 20 |
| math | 8 | 14 |
| intuition | 4 | 4 |
| puzzle | 1 | 2 |

- 56 of 57 existing items kept, ids unchanged. 1 removed: a cross-track duplicate of a topic owned by pretraining.
- 13 added, each scoring at least 21/25: 3 code, 6 math, 3 recall, 1 puzzle.
- 2 kept items were edited for concrete flaws:
  - dl-batch-size-lr: refocused to remove a cross-track duplicate.
  - dl-sgd-momentum-nesterov: an imprecise weight-decay claim was corrected.
- The 3 Muon items moved from "Optimizers" to a new concept label "Muon", with ids unchanged. Otherwise "Optimizers" would have held 12 items.

## Counts by concept

| concept | before | after | added | removed / relabelled |
|---|---|---|---|---|
| Backprop | 6 | 7 | dl-autograd-engine | |
| Activations | 2 | 2 | | |
| Losses | 4 | 5 | dl-kd-temperature | |
| Convolutions | 6 | 7 | dl-conv2d-backward | |
| Normalization | 6 | 8 | dl-groupnorm, dl-norm-jacobian | |
| Regularization | 4 | 6 | dl-dropout-ridge, dl-early-stopping-l2 | |
| Optimizers | 10 | 9 | dl-momentum-noise, dl-adamw-saturation-puzzle | 3 Muon items relabelled |
| Muon (new label) | - | 3 | | from Optimizers |
| Schedules & batch size | 4 | 4 | | (dl-batch-size-lr refocused) |
| Init & parametrization | 3 | 5 | dl-residual-branch-scaling, dl-zero-init-symmetry | |
| Recurrent nets | 3 | 3 | | |
| Precision & memory | 3 | 2 | | dl-bf16-vs-fp16 |
| Training dynamics | 6 | 8 | dl-weight-averaging, dl-debug-training | |

Every concept has at least 2 items. The important ones (Backprop, Normalization, Optimizers, Convolutions, Training dynamics, Regularization, Init) have 5 or more.

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | Chip Huyen, ML Interviews Book, 8.3 "Training neural networks" https://huyenchip.com/ml-interviews-book/contents/8.3-training-neural-networks.html | 30 questions with sub-parts; relevance calibration. Yielded zero init, weight averaging, val < train, distill vs train-small, and weight norm |
| S2 | d2l.ai 7.3 Normalization layers, exercises https://d2l.ai/chapter_convolutional-modern/batch-norm.html | bias before BN, running stats, BN vs GN/LN at small batch, BN backward |
| S3 | d2l.ai 4.4 Numerical stability and init, exercises https://d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html | spectral bounds, ReLU/tanh symmetries, zero init, fan rules, Var vs E[h^2], tanh depth decay |
| S4 | d2l.ai Adam section, exercises https://d2l.ai/chapter_optimization/adam.html | rotation vs diagonal invariance, limit cycles/AMSGrad, rare tokens, AdamW equilibria (1/λ and η/2λ), (η, λ) parametrization |
| S5 | Hinton, Vinyals, Dean 2015 https://arxiv.org/abs/1503.02531 | T² factor and the high-temperature logit-matching limit (for the S1 distillation question) |
| S6 | d2l.ai 4.6 Dropout, exercises https://d2l.ai/chapter_multilayer-perceptrons/dropout.html | variance shift with depth, MC dropout, dropout + WD, geometric-mean exactness |
| S7 | d2l.ai Momentum section, exercises https://d2l.ai/chapter_optimization/momentum.html | velocity noise-to-signal, EMA-form equivalence, Nesterov forms, momentum across batch sizes |
| S8 | d2l.ai 11.1 The transformer block, exercises https://d2l.ai/chapter_transformers/transformer-block.html | RMSNorm scale invariance + Jacobian (pilot C49), stream variance with 0.02/sqrt(2L) (pilot C58), unrolled residual Jacobian |
| S9 | Stanford CS231n assignment 2 https://cs231n.github.io/assignments2025/assignment2/ | layer list: BN/LN, dropout, conv naive forward/backward, pooling, spatial BN/GN, RNN |
| S10 | CS231n notes, "Neural Networks Part 3" https://cs231n.github.io/neural-networks-3/ | sanity checks (initial loss log C, overfit a tiny subset), update/weight ratio ~1e-3 |
| S11 | Goodfellow, Bengio, Courville, ch. 6-8 https://www.deeplearningbook.org/contents/regularization.html | early stopping ≈ L2 (7.8), weight scaling rule (7.12), CE vs MSE, UAT vs depth |
| S12 | karpathy/micrograd https://github.com/karpathy/micrograd | scalar autograd engine as a coding exercise |
| S13 | Malladi et al. 2022 https://arxiv.org/abs/2205.10287 (PDF Definition 5.2) | exact square-root scaling rule for Adam (η·√κ, 1−β → κ(1−β), ε/√κ) |

Paper abstracts checked on arxiv.org for every new claim and link: 2205.10287, 1901.09321 (Fixup), 2003.04887 (ReZero), 2002.10444 (SkipInit / BN biases toward identity), 2203.00555 (DeepNet), 1803.05407 (SWA), 2203.05482 (model soups), 1503.02531 (KD), 1602.07868 (weight norm), 1307.1493 (dropout as adaptive regularization), 2405.18392 (Hägele et al., SWA along constant LR), 2405.13698 (Wang & Aitchison, AdamW as EMA), 1907.04164 (noisy quadratic model).

Berkeley CS182 homeworks were not reachable: the course site redirects to a current-term page without homework links, and search found no PDFs. The "Deep Learning Interviews" book was not fetched. Its autodiff and activation topics are already represented by S12 and S1.

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

N is judged against all tracks. "x:" names the overlapping item in another track.

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| dl-linear-fwd-bwd | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dl-relu-gelu-fwd-bwd | code | 3 | 2 | 5 | 4 | 5 | 19 | keep |
| dl-softmax-ce-fused | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dl-mlp-backward | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dl-grad-check | code | 3 | 2 | 5 | 2 | 5 | 17 | keep, listed (x: math-finite-diff-grad; no assigned owner) |
| dl-conv2d-forward | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dl-maxpool-fwd-bwd | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| dl-im2col | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| dl-batchnorm-forward | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dl-batchnorm-backward | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| dl-layernorm-fwd-bwd | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| dl-rmsnorm-fwd-bwd | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dl-inverted-dropout | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| dl-sgd-momentum-nesterov | code | 4 | 3 | 5 | 4 | 4 | 20 | keep, **fixed** (K 4 → 5) |
| dl-adam-step | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dl-adamw-step | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| dl-warmup-cosine-lr | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| dl-clip-grad-norm | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| dl-init-scale | code | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| dl-rnn-bptt | code | 3 | 4 | 5 | 4 | 5 | 21 | keep |
| dl-lstm-step | code | 3 | 2 | 5 | 4 | 5 | 19 | keep |
| dl-embedding-backward | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dl-label-smoothing-ce | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| dl-focal-loss | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| dl-infonce | code | 4 | 3 | 5 | 4 | 5 | 21 | keep (InfoNCE is dl-owned; x: vis-simclr-nt-xent is the method) |
| dl-newton-schulz-muon | code | 4 | 4 | 5 | 4 | 5 | 22 | keep, relabelled Muon |
| dl-vanishing-exploding | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep |
| dl-residual-jacobian | math | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| dl-bn-vs-ln | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep |
| dl-why-bn-works | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep |
| dl-he-init-derivation | math | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| dl-adam-vs-sgd | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| dl-adamw-vs-l2 | recall | 5 | 4 | 4 | 3 | 5 | 21 | keep (concept twin of dl-adamw-step) |
| dl-adam-bias-correction | math | 4 | 3 | 5 | 3 | 5 | 20 | keep |
| dl-why-warmup | recall | 5 | 4 | 4 | 4 | 4 | 21 | keep |
| dl-batch-size-lr | recall | 5 | 4 | 4 | 2 | 5 | 20 | keep, **refocused** (N 2 → 4, x: pt-critical-batch-size) |
| dl-lr-schedules-wsd | recall | 4 | 4 | 4 | 3 | 4 | 19 | keep (dl owns schedules; x: pt-wsd-annealing) |
| dl-bf16-vs-fp16 | recall | 4 | 3 | 4 | 1 | 5 | 17 | **remove** (near-identical to pt-mixed-precision; pretraining owns mixed precision) |
| dl-bf16-swamping-math | math | 3 | 3 | 5 | 3 | 5 | 19 | keep, listed (topic owned by pretraining, but no pt item has the arithmetic) |
| dl-invent-grad-checkpointing | intuition | 5 | 4 | 4 | 3 | 5 | 21 | keep (partial x: pt-activation-memory) |
| dl-grokking | recall | 4 | 3 | 4 | 5 | 4 | 20 | keep |
| dl-double-descent | recall | 4 | 3 | 4 | 2 | 5 | 18 | keep, listed (x: ml-double-descent; no assigned owner) |
| dl-lottery-ticket | recall | 4 | 4 | 4 | 5 | 4 | 21 | keep |
| dl-dropout-ensemble | recall | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| dl-label-smoothing-optimum | math | 4 | 4 | 5 | 3 | 5 | 21 | keep |
| dl-wd-effective-lr | math | 4 | 5 | 4 | 4 | 4 | 21 | keep |
| dl-invent-sam | intuition | 4 | 4 | 4 | 5 | 4 | 21 | keep |
| dl-edge-of-stability | recall | 4 | 5 | 4 | 4 | 4 | 21 | keep |
| dl-muon-steepest-descent | math | 4 | 5 | 4 | 4 | 4 | 21 | keep, relabelled Muon |
| dl-muon-which-params | recall | 4 | 4 | 4 | 3 | 4 | 19 | keep, relabelled Muon |
| dl-invent-mup | intuition | 5 | 5 | 4 | 4 | 4 | 22 | keep (dl owns parametrization; x: pt-mup) |
| dl-loss-of-plasticity | recall | 3 | 4 | 4 | 5 | 4 | 20 | keep |
| dl-dead-relu | recall | 4 | 2 | 4 | 4 | 5 | 19 | keep |
| dl-receptive-field | puzzle | 3 | 2 | 5 | 2 | 5 | 17 | keep, listed (x: vis-receptive-field-calc; no assigned owner) |
| dl-depthwise-separable | math | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dl-attention-vs-conv | recall | 4 | 3 | 4 | 3 | 4 | 18 | keep (partial x: tf-rnn-cnn-attention, vis-vit-deit-swin) |
| dl-invent-lstm-gating | intuition | 4 | 4 | 4 | 3 | 5 | 20 | keep (concept twin of dl-lstm-step) |

**Three N = 2 items kept, deviating from the "reject N ≤ 2" gate.** dl-grad-check, dl-double-descent and dl-receptive-field each have a near-twin in another track (math, ml, vision), and the ownership list in QUALITY_PASS.md assigns none of the three topics. Those passes run in parallel under the same protocol, so if each side deleted its copy the topic would disappear from the app. I kept mine and listed them under "Cross-track duplicates" for the coordinator to pick an owner. Where ownership *is* assigned, I acted on it: dl-bf16-vs-fp16 is removed (pretraining owns it), and dl-invent-mup, dl-lr-schedules-wsd and dl-batch-size-lr are kept or refocused because dl owns those topics.

Within-track near-duplicate pairs, kept on purpose (implementation vs concept): dl-adamw-step / dl-adamw-vs-l2, dl-adam-step / dl-adam-bias-correction, dl-label-smoothing-ce / dl-label-smoothing-optimum, dl-init-scale / dl-he-init-derivation, dl-lstm-step / dl-invent-lstm-gating, dl-newton-schulz-muon / dl-muon-steepest-descent.

## Judge: web candidates (90 collected, 13 added)

"dup" means a kept dl item already covers it (N = 1-2). "xtrack" means another track owns it or has it.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C01 | Overfit or underfit first? | S1 | 4 | 2 | 3 | 3 | 4 | 16 | folded into dl-debug-training |
| C02 | Write the vanilla gradient update | S1 | 3 | 1 | 5 | 1 | 5 | 15 | dup |
| C03 | Two-layer ReLU MLP forward/backward in NumPy | S1 | 5 | 3 | 5 | 1 | 5 | 19 | dup dl-mlp-backward |
| C04 | Vanilla dropout forward/backward | S1 | 4 | 2 | 5 | 1 | 5 | 17 | dup dl-inverted-dropout |
| C05 | Activation graphs, pros and cons | S1 | 3 | 2 | 3 | 3 | 5 | 16 | reject |
| C06 | Is ReLU differentiable? | S1 | 3 | 2 | 4 | 2 | 5 | 16 | dup dl-relu-gelu-fwd-bwd |
| C07 | Sigmoid derivative for vector input | S1 | 2 | 2 | 4 | 3 | 5 | 16 | reject (x: math-softmax-jacobian) |
| C08 | Motivation for skip connections | S1 | 5 | 3 | 4 | 1 | 5 | 18 | dup dl-residual-jacobian |
| C09 | Detect and prevent exploding gradients | S1 | 4 | 2 | 4 | 1 | 5 | 16 | dup dl-vanishing-exploding |
| C10 | Why RNNs are prone to vanishing/exploding | S1 | 4 | 3 | 4 | 1 | 5 | 17 | dup dl-rnn-bptt |
| C11 | How weight normalization helps | S1 | 3 | 4 | 4 | 4 | 5 | 20 | folded into dl-norm-jacobian |
| C12 | LLM validation loss below train loss | S1 | 4 | 3 | 4 | 5 | 4 | 20 | folded into dl-debug-training |
| C13 | Early-stopping criteria | S1 | 3 | 2 | 3 | 4 | 4 | 16 | superseded by C81 |
| C14 | GD vs SGD vs mini-batch SGD | S1 | 3 | 2 | 4 | 2 | 5 | 16 | reject (x: optimization) |
| C15 | Epochs (no replacement) vs sampling with replacement | S1 | 3 | 4 | 3 | 5 | 3 | 18 | reject |
| C16 | Weights fluctuate late in training: what to do | S1 | 4 | 4 | 4 | 5 | 4 | 21 | **add** dl-weight-averaging |
| C17 | LR too high/low curves; warmup | S1 | 4 | 2 | 4 | 1 | 5 | 16 | dup dl-why-warmup |
| C18 | BatchNorm vs LayerNorm | S1 | 5 | 3 | 4 | 1 | 5 | 18 | dup dl-bn-vs-ln |
| C19 | Squared L2 vs L2 norm as regularizer | S1 | 2 | 2 | 4 | 4 | 5 | 17 | reject |
| C20 | What weight decay is useful for | S1 | 4 | 3 | 4 | 1 | 5 | 17 | dup dl-wd-effective-lr |
| C21 | Why reduce the LR; exceptions | S1 | 4 | 3 | 3 | 2 | 4 | 16 | dup dl-lr-schedules-wsd |
| C22 | Batch size 1 vs full batch; LR vs batch | S1 | 5 | 3 | 4 | 2 | 5 | 19 | dup dl-batch-size-lr |
| C23 | Why AdaGrad suits sparse gradients | S1 | 3 | 3 | 4 | 2 | 5 | 17 | xtrack (opt-adagrad-rmsprop) |
| C24 | Adam vs SGD convergence and generalization | S1 | 5 | 3 | 4 | 1 | 5 | 18 | dup dl-adam-vs-sgd |
| C25 | Async vs sync SGD | S1 | 3 | 3 | 3 | 4 | 4 | 17 | xtrack (systems/pretraining) |
| C26 | Two consecutive linear layers | S1 | 2 | 2 | 4 | 4 | 5 | 17 | reject |
| C27 | Can a ReLU-only net be a linear classifier | S1 | 2 | 2 | 3 | 4 | 4 | 15 | reject |
| C28 | Smallest network for XOR | S1 | 2 | 2 | 4 | 5 | 5 | 18 | reject (trivia) |
| C29 | Why not zero-init all weights | S1, S3 | 4 | 3 | 5 | 5 | 5 | 22 | **add** dl-zero-init-symmetry |
| C30 | Sources of randomness; why stochasticity helps | S1 | 3 | 2 | 3 | 4 | 4 | 16 | reject |
| C31 | Dead neurons | S1 | 4 | 2 | 4 | 1 | 5 | 16 | dup dl-dead-relu |
| C32 | Pruning: why and what | S1 | 3 | 3 | 3 | 2 | 4 | 15 | dup dl-lottery-ticket |
| C33 | Recovering training data from checkpoints | S1 | 3 | 3 | 3 | 2 | 3 | 14 | xtrack (int-privacy-memorization) |
| C34 | Why distill rather than train the small model from scratch | S1 | 4 | 4 | 4 | 5 | 5 | 22 | **add** (with C52) dl-kd-temperature |
| C35 | A bias before BN is redundant (zero gradient) | S2 | 3 | 2 | 5 | 3 | 5 | 18 | reject |
| C36 | LR ceiling with BN (experiment) | S2 | 3 | 3 | 2 | 3 | 3 | 14 | reject |
| C37 | Running-average horizons; recomputed statistics | S2 | 3 | 3 | 4 | 3 | 4 | 17 | reject |
| C38 | Train-mode BN at eval with batch 1-2 | S2 | 3 | 3 | 4 | 2 | 5 | 17 | dup dl-batchnorm-forward |
| C39 | Small batch: BN vs GroupNorm/LayerNorm | S2 | 4 | 3 | 4 | 4 | 5 | 20 | merged into C76 |
| C40 | BN backward by hand; gradients sum to zero | S2 | 5 | 4 | 5 | 1 | 5 | 20 | dup dl-batchnorm-backward |
| C41 | Spectral-norm bound on backprop | S3 | 3 | 3 | 4 | 2 | 5 | 17 | dup dl-vanishing-exploding |
| C42 | ReLU rescaling symmetry; all-zero tanh net learns only the output bias | S3 | 4 | 3 | 4 | 4 | 5 | 20 | merged into C29 |
| C43 | Fan-in vs averaged fans over alternating widths | S3 | 3 | 4 | 4 | 2 | 5 | 18 | dup dl-he-init-derivation (telescoping argument) |
| C44 | Var vs E[h²] under ReLU; compounding error | S3 | 3 | 3 | 5 | 2 | 5 | 18 | dup dl-he-init-derivation |
| C45 | Tanh net with Xavier: mean square ~1/(2k) | S3 | 2 | 4 | 4 | 4 | 4 | 18 | reject (niche) |
| C46 | Adam: diagonal-scale invariant, not rotation invariant | S4 | 4 | 4 | 3 | 3 | 4 | 18 | reject (x: opt-adaptive-preconditioning) |
| C47 | Adam limit cycles; AMSGrad | S4 | 3 | 4 | 4 | 2 | 4 | 17 | xtrack (opt-adam-nonconvergence) |
| C48 | Frequent vs rare tokens: Adam-SGD gap | S4 | 4 | 4 | 2 | 2 | 4 | 16 | dup dl-adam-vs-sgd |
| C49 | Reddi counterexample | S4 | 3 | 4 | 4 | 1 | 5 | 17 | xtrack (optimization) |
| C50 | AdamW equilibria: 1/λ and η/(2λ) | S4 | 4 | 3 | 5 | 4 | 5 | 21 | **add** dl-adamw-saturation-puzzle |
| C51 | Search (η, λ) by η·λ; exempting parameter groups | S4 | 3 | 3 | 2 | 3 | 4 | 15 | reject |
| C52 | KD gradient, T² factor, logit-matching limit | S5 | 4 | 4 | 5 | 5 | 5 | 23 | **add** dl-kd-temperature |
| C53 | Dropout's mean-square shift compounding with depth | S6 | 3 | 3 | 4 | 2 | 5 | 17 | dup dl-inverted-dropout |
| C54 | MC dropout accuracy and calibration | S6 | 3 | 2 | 3 | 2 | 4 | 14 | xtrack (bayes) |
| C55 | Dropout + weight decay additivity (experiment) | S6 | 2 | 2 | 2 | 3 | 3 | 12 | reject |
| C56 | Weight scaling = geometric mean for one softmax layer | S6, S11 | 4 | 4 | 4 | 1 | 5 | 18 | dup dl-dropout-ensemble |
| C57 | Dropout on linear regression = data-dependent ridge | S6, Srivastava §9.1 | 4 | 4 | 5 | 5 | 5 | 23 | **add** dl-dropout-ridge |
| C58 | Momentum × LR grid vs critical damping | S7 | 3 | 3 | 2 | 2 | 4 | 14 | xtrack (optimization) |
| C59 | Velocity noise-to-signal √((1−β)/(1+β)) | S7 | 4 | 4 | 5 | 4 | 5 | 22 | **add** dl-momentum-noise |
| C60 | Nesterov library form; stability ηλ < 2(1+β) | S7 | 3 | 4 | 4 | 2 | 5 | 18 | dup (dl-sgd-momentum-nesterov, x: opt-heavy-ball-vs-nesterov) |
| C61 | EMA-form momentum α = η/(1−β) | S7 | 3 | 2 | 5 | 3 | 5 | 18 | merged into C59 |
| C62 | Momentum vs batch size (curvature-limited regime) | S7 | 4 | 4 | 3 | 4 | 4 | 19 | merged into C59 |
| C63 | RMSNorm scale invariance and Jacobian (pilot C49) | S8 | 4 | 4 | 5 | 3 | 5 | 21 | **add** dl-norm-jacobian |
| C64 | Unrolled pre-norm residual Jacobian vs post-norm | S8 | 4 | 3 | 4 | 2 | 5 | 18 | dup (dl-residual-jacobian, x: tf-preln-vs-postln) |
| C65 | QK-norm keeps attention entropy bounded | S8 | 4 | 3 | 3 | 1 | 4 | 15 | xtrack (tf-qknorm-softcap) |
| C66 | Stream variance with 0.02/√(2L) (pilot C58) | S8 | 4 | 5 | 4 | 4 | 4 | 21 | **add** dl-residual-branch-scaling |
| C67 | Rate of token collapse | S8 | 3 | 4 | 3 | 2 | 3 | 15 | xtrack (tf-ffn-kv-memory) |
| C68 | Affine/ReLU layers forward/backward | S9 | 4 | 2 | 5 | 1 | 5 | 17 | dup |
| C69 | BN forward/backward, simplified backward | S9 | 5 | 4 | 5 | 1 | 5 | 20 | dup |
| C70 | LayerNorm forward/backward | S9 | 5 | 4 | 5 | 1 | 5 | 20 | dup |
| C71 | Dropout layer | S9 | 4 | 2 | 5 | 1 | 5 | 17 | dup |
| C72 | Conv naive forward | S9 | 4 | 3 | 5 | 1 | 5 | 18 | dup dl-conv2d-forward |
| C73 | Conv naive backward | S9 | 4 | 4 | 5 | 4 | 5 | 22 | **add** dl-conv2d-backward |
| C74 | Max-pool naive forward/backward | S9 | 3 | 3 | 5 | 1 | 5 | 17 | dup |
| C75 | Spatial batch norm over (N, H, W) | S9 | 3 | 2 | 5 | 2 | 5 | 17 | folded into dl-groupnorm's answer |
| C76 | Spatial group normalization | S9 | 4 | 3 | 5 | 4 | 5 | 21 | **add** dl-groupnorm |
| C77 | Vanilla RNN step and BPTT | S9 | 3 | 4 | 5 | 1 | 5 | 18 | dup dl-rnn-bptt |
| C78 | Sanity checks: initial loss, overfit a tiny subset, update/weight ratio | S10 | 5 | 3 | 4 | 5 | 4 | 21 | **add** dl-debug-training |
| C79 | Gradient-check practice | S10 | 3 | 2 | 4 | 1 | 5 | 15 | dup dl-grad-check |
| C80 | BN vs LN at small batch / small feature dim | S9 | 4 | 3 | 4 | 2 | 5 | 18 | dup dl-bn-vs-ln |
| C81 | Early stopping ≈ L2 on a quadratic | S11 | 3 | 4 | 5 | 5 | 5 | 22 | **add** dl-early-stopping-l2 |
| C82 | Weight scaling inference rule exactness | S11 | 4 | 4 | 4 | 1 | 5 | 18 | dup dl-dropout-ensemble |
| C83 | Universal approximation vs depth | S11 | 4 | 3 | 3 | 4 | 4 | 18 | reject (open-ended) |
| C84 | CE vs MSE on a sigmoid output | S11 | 4 | 3 | 5 | 2 | 5 | 19 | reject: N gate (x: ml-logistic-loss-convexity) |
| C85 | Ill-conditioning, saddles, cliffs | S11 | 4 | 3 | 3 | 1 | 4 | 15 | xtrack (opt-saddle-points) |
| C86 | Parameter tying as a penalty | S11 | 2 | 3 | 3 | 4 | 4 | 16 | reject |
| C87 | Implement a scalar autograd engine | S12 | 4 | 4 | 4 | 5 | 5 | 22 | **add** dl-autograd-engine |
| C88 | Forward vs reverse mode cost | S12 | 4 | 3 | 4 | 1 | 5 | 17 | xtrack (math-vjp-jacobian-transpose) |
| C89 | Square-root LR scaling for Adam | S13 | 4 | 4 | 4 | 3 | 4 | 19 | merged into dl-batch-size-lr (refocus) |
| C90 | LSTM parameter count with PyTorch's two biases | S1-style | 3 | 2 | 5 | 4 | 5 | 19 | reject (trivia, no gap) |

## Removed items

| id | reason |
|---|---|
| dl-bf16-vs-fp16 | Scored 17 with N = 1. It is near-identical to pt-mixed-precision: the same bit layouts, loss scaling, master weights, fp32 reductions and the 16 bytes/param figure. QUALITY_PASS.md assigns training-time mixed precision to pretraining, and pt-mixed-precision is the stronger item since it also covers FP8. |

## Merged items

| from | into | what moved |
|---|---|---|
| C11 (weight norm) | dl-norm-jacobian | ∇_v = (g/‖v‖)(I − v̂v̂ᵀ)∇_w as the same projection as the norm Jacobian |
| C12, C01 | dl-debug-training | causes of val < train; "overfit first" as step 2 |
| C34 + C52 | dl-kd-temperature | why distill (dark knowledge) plus the T² and logit-matching math |
| C39 + C75 + C76 | dl-groupnorm | small-batch motivation; BN/LN/IN/GN as one formula over different axes |
| C29 + C42 | dl-zero-init-symmetry | the all-zero tanh net learns only the output bias |
| C59 + C61 + C62 | dl-momentum-noise | EMA-form equivalence and the curvature-limited regime |
| C89 | dl-batch-size-lr | square-root rule with the exact β and ε adjustments |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| dl-kd-temperature | math | Losses | https://huyenchip.com/ml-interviews-book/contents/8.3-training-neural-networks.html | 23 |
| dl-dropout-ridge | math | Regularization | https://jmlr.org/papers/v15/srivastava14a.html | 23 |
| dl-autograd-engine | code (medium) | Backprop | https://github.com/karpathy/micrograd | 22 |
| dl-conv2d-backward | code (hard) | Convolutions | https://cs231n.github.io/assignments2025/assignment2/ | 22 |
| dl-zero-init-symmetry | recall | Init & parametrization | https://huyenchip.com/ml-interviews-book/contents/8.3-training-neural-networks.html | 22 |
| dl-early-stopping-l2 | math | Regularization | https://www.deeplearningbook.org/contents/regularization.html | 22 |
| dl-momentum-noise | math | Optimizers | https://d2l.ai/chapter_optimization/momentum.html | 22 |
| dl-norm-jacobian | math | Normalization | https://d2l.ai/chapter_transformers/transformer-block.html | 21 |
| dl-residual-branch-scaling | math | Init & parametrization | https://d2l.ai/chapter_transformers/transformer-block.html | 21 |
| dl-groupnorm | code (medium) | Normalization | https://d2l.ai/chapter_convolutional-modern/batch-norm.html | 21 |
| dl-weight-averaging | recall | Training dynamics | https://huyenchip.com/ml-interviews-book/contents/8.3-training-neural-networks.html | 21 |
| dl-debug-training | recall | Training dynamics | https://cs231n.github.io/neural-networks-3/ | 21 |
| dl-adamw-saturation-puzzle | puzzle | Optimizers | https://d2l.ai/chapter_optimization/adam.html | 21 |

Every added item has a `source` field and paper `links` where a paper backs a claim.
- **Source chips added**: d2l pages, CS231n pages, the Goodfellow chapter, JMLR, micrograd, and Karpathy's recipe.
- **No source chip**: Chip Huyen's book. It is cited in `source` only, because its URLs have moved before; the pilot's guessed path returned a 404 and the working one is the `8.3-` path.

The two transformers-pilot candidates are covered:
- **RMSNorm/LayerNorm Jacobian**: dl-norm-jacobian. It adds the LN null space {1, x}, the 1/rms gradient scaling, the effective-LR link and weight norm.
- **Residual-branch init scaling**: dl-residual-branch-scaling. It covers GPT-2's 1/√(2L), ReZero/SkipInit, BN's implicit 1/√l downweighting, and derives Fixup's L^{-1/(2m-2)} exponent.

### Code items: tests and planted bugs

Each new code item has 2 visible and 4-5 hidden tests. Expected values come from independent computations:
- **dl-autograd-engine**: hand derivatives (cube, scalar-on-both-sides polynomial, relu/exp at a kink), central differences on a plain-float function for a shared-intermediate graph, a NumPy closed form for a tanh neuron, and a 40-fold reuse with a hand-computed gradient of 120.
- **dl-conv2d-backward**: hand cases (1×1 kernel; all-ones 3×3 with window-count dx), central differences through the separate `_conv_ref` einsum implementation for dx, dw and db (stride 2 with pad 1; rectangular kernel with pad 2), a case where the last row is never covered, and the transposed-convolution identity (dx equals the full correlation of dout with the flipped, channel-swapped kernel).
- **dl-groupnorm**: a hand-computed example, the G = 1 LayerNorm and G = C InstanceNorm special cases computed per slice, a pure-Python loop reference with arbitrary γ and β, batch independence, and a constant-input case.

Planted bugs. Every one fails at least one test; failing test indices are listed.

| item | planted bug | failing tests |
|---|---|---|
| dl-autograd-engine | naive recursive propagation without topological order | 2, 6 (hidden) |
| | `=` instead of `+=` for gradients | 0, 1 (visible), 2, 3, 4, 6 |
| | tanh derivative computed from the input, not the output | 2, 5 |
| | `__rsub__` with flipped sign | 3 |
| dl-conv2d-backward | padding not cropped from dx | 2, 3 |
| | `=` instead of `+=` for overlapping windows | 1 (visible), 2, 3, 4, 5 |
| | db averaged instead of summed over the batch | 2 |
| | stride ignored when slicing the dw patch | 2, 4 |
| dl-groupnorm | strided (interleaved) channel groups | 0 (visible), 3 |
| | statistics over spatial axes only | 0, 1 (visible), 3 |
| | unbiased variance | 0, 1 (visible), 2, 3 |
| | statistics pooled across the batch | 1 (visible), 2, 3, 4 |

Gaps worth knowing: three bugs are caught only by hidden tests. These are the autograd recursion and rsub bugs and the conv db-averaging bug, because the visible cases use N = 1 or single-use nodes. That is acceptable, since Submit runs the hidden tests.

## Edited kept items (concrete flaws only)

| id | flaw | fix |
|---|---|---|
| dl-batch-size-lr | About half the item (B_noise, the S/E hyperbola, critical batch growth) duplicated pt-critical-batch-size, and the protocol assigns critical batch size and scaling laws to pretraining. The Adam part was a one-line heuristic. | Refocused on the LR scaling rules: a derivation of linear scaling, three failure modes (with B_noise kept as the third and a pointer to the pretraining track), a one-line derivation of the Adam square-root rule (v ≈ σ²/B, so the effective LR is η√B/σ), and Malladi et al.'s exact rule (η·√κ, 1−β → κ(1−β), ε/√κ, checked in the paper's PDF). New title; key points rewritten; Malladi link added. |
| dl-sgd-momentum-nesterov | Said L2 "for SGD equals decoupled decay up to a rescaling of λ", in an item about SGD *with momentum*, where the λw term also accumulates in the buffer. | Now: exact for plain SGD; with momentum it differs slightly from SGDW. |
| dl-newton-schulz-muon, dl-muon-steepest-descent, dl-muon-which-params | "Optimizers" would have held 12 items. | Concept relabelled to "Muon"; ids unchanged. |

All other kept items were fact-checked. Spot checks: the GELU minimum (−0.17 at x ≈ −0.75); PyTorch's default Linear bound 1/√fan_in; the bf16 rounding thresholds 2^-9 and 2^-8, with ties to even; the Pascanu condition; the adaptive-EoS threshold 38/η; the μTransfer 40M → 6.7B at 7% compute; and the depthwise-separable arithmetic. No other errors were found.

## Concepts that were missing (now filled)

- **Autodiff as an implementation**: reverse mode was covered only conceptually (math-vjp-jacobian-transpose). Now dl-autograd-engine.
- **Conv backward and transposed convolution**: there was a conv forward but no backward. Now dl-conv2d-backward.
- **Normalization beyond BN/LN/RMS**: GroupNorm and InstanceNorm were absent. The norm Jacobian existed only as a side remark in code answers. Now dl-groupnorm and dl-norm-jacobian.
- **Init beyond variance preservation**: symmetry breaking and residual-branch scaling (both flagged by the pilot) were missing. Now dl-zero-init-symmetry and dl-residual-branch-scaling.
- **Regularization theory**: dropout had only the ensemble view, and early stopping was absent. Now dl-dropout-ridge and dl-early-stopping-l2.
- **Distillation loss mechanics**: absent; inference covers only serving-side distillation. Now dl-kd-temperature.
- **Weight averaging** (EMA/SWA/soups): absent from every track. Now dl-weight-averaging.
- **Practical debugging**: absent. Now dl-debug-training.
- **Momentum vs noise**: optimization covers rates only. Now dl-momentum-noise.
- **Puzzles**: 1 → 2.
- **Not added, by scope rule or N gate**: CE vs MSE (ml has it), AdaGrad (optimization has it), mixed precision (pretraining), UAT/depth (open-ended, scored 18).

## Cross-track duplicates (for the other tracks' passes)

- **pretraining** (dl owns these topics):
  - `pt-mup` is near-identical to dl-invent-mup. Init and parametrization belong to dl, so suggest pt drop it or refocus it on depth/batch transfer.
  - `pt-wsd-annealing` repeats the schedule half of dl-lr-schedules-wsd, since schedules belong to dl. Suggest pt keep only the data-annealing / mid-training half.
  - `pt-wsd-schedule` is a code twin of the same topic; harmless, but it belongs to dl's schedules.
- **pretraining** (pretraining owns these):
  - `pt-mixed-precision` is why dl-bf16-vs-fp16 was removed.
  - dl-bf16-swamping-math is a numeric exercise that no pt item has. It is kept in dl for now; the pretraining pass may want to take it over.
  - `pt-critical-batch-size`: dl-batch-size-lr was refocused so that critical batch size lives only in pt.
  - `pt-activation-memory` partially overlaps dl-invent-grad-checkpointing on selective recomputation. Both are kept: the Korthikanti memory model vs the √L checkpointing invention.
- **No assigned owner** (kept here; a coordinator should pick one):
  - `ml-double-descent` and dl-double-descent are near-identical. Suggest ml or theory ("Generalization in deep learning") own it, with dl dropping its copy afterwards.
  - `math-finite-diff-grad` and dl-grad-check are both central-difference checkers. Suggest dl own gradient checking (backprop tooling).
  - `vis-receptive-field-calc` (code, with dilation) subsumes dl-receptive-field (puzzle). Suggest vision own CNN arithmetic, and that dl replace its puzzle once a decision is made.
- **optimization**: `opt-adagrad-rmsprop` implements optimizer update rules, which the ownership list gives to dl. It was left in place.
- **Partial overlaps, all fine**:
  - dl-attention-vs-conv with tf-rnn-cnn-attention and vis-vit-deit-swin (ViT data hunger).
  - dl-kd-temperature with inf-distillation-serving (different focus; dl's answer points to inference).
  - dl-infonce with vis-simclr-nt-xent (the ownership rule puts the loss in dl and the method in vision).

## Protocol notes

1. **The N gate needs a rule for unowned cross-track twins.** If both parallel passes apply "reject N ≤ 2", both copies get deleted. I kept such items and listed them. Suggestion: the alphabetically first track keeps the item unless the ownership list says otherwise.
2. **Most useful sources**:
   - d2l exercises (S2-S4, S6-S8) gave 6 of the 13 additions or merges and produced the two pilot-flagged items directly.
   - Chip Huyen's chapter was the best relevance filter: ~70% of its questions were already covered (N = 1), and it surfaced 4 real gaps (zero init, weight averaging, val < train, distillation).
   - CS231n gave the code gaps (conv backward, GroupNorm).
3. **Dead ends**: the pilot's Chip Huyen URL pattern (`8.2.4-...`) is a 404; the working path is `8.3-training-neural-networks.html`. CS182 homework PDFs are not discoverable through the course site or search.
4. **Time**: inventory ~10 min (2,247-line file plus related items in 6 other tracks); research ~12 min (~15 fetches); writing and mutation testing ~15 min (each `build.py` run takes ~15 s); report ~8 min.
