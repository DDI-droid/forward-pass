# Quality pass: `generative` track

File: `content_src/generative.py` (id prefix `gen-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02.
Validation: `python tools/build.py content_src/generative.py` reports **24 items, 10 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items | 18 | 24 (limit 15-24) |
| code | 8 (44%) | 10 (42%) |
| recall | 6 | 8 |
| math | 3 | 5 |
| intuition | 1 | 1 |
| puzzle | 0 | 0 |

- 17 existing items kept with their ids unchanged. 1 removed (merged into another item). 7 added, each scoring 20-23/25.
- 2 kept items had concrete flaws fixed, plus 1 merge target and 1 concept relabel (no id changes).
- The track was small, and the brief's named gaps were real: normalizing flows (0 items), the score-SDE view (only inside one Tweedie answer), autoregressive image/audio models (0 items) and evaluation metrics (only name-checked inside answers). All four are now covered.
- The 1.35x size cap (24 items) was binding. Five more candidates scored 19-22 and were cut for size. They are listed below so a later pass can swap them in.

## Counts by concept

| concept | before | after | added | removed / moved |
|---|---|---|---|---|
| VAEs | 4 | 3 | | gen-invent-reparam (merged) |
| GANs | 2 | 3 | gen-gan-divergences | |
| Diffusion | 6 | 5 | | gen-eps-is-score relabelled to Score-based view |
| Score-based view (new) | - | 2 | gen-score-sde | (gen-eps-is-score moved in) |
| Guidance | 3 | 3 | | |
| Flow matching | 2 | 2 | | |
| Normalizing flows (new) | - | 2 | gen-affine-coupling, gen-invent-coupling | |
| Model families | 1 | 2 | gen-ar-models | |
| Evaluation (new) | - | 2 | gen-fid, gen-eval-metrics | |

Every concept now has at least 2 items. "Model families" had 1 before.

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | Berkeley CS294-158 *Deep Unsupervised Learning* (Spring 2024) homeworks hw1-hw4, https://github.com/rll/deepul/tree/master/homeworks (notebooks fetched raw) | hw1: histogram MLE, discretized mixture of logistics, PixelCNN mask A/B, iGPT, VQ tokens + transformer. hw2: VAE posterior collapse on 2-D data, hierarchical VAE, VQ-VAE. hw3: minimax vs non-saturating GAN, SN-GAN, VQGAN, CycleGAN. hw4: continuous-time cosine diffusion |
| S2 | MIT 6.S978 *Deep Generative Models* schedule, https://mit-6s978.github.io/schedule.html | topic list (VAE, AR, GAN, EBM/score/diffusion, flow matching, consistency models). The problem sets are Google Drive folders and were not fetched |
| S3 | Stanford CS236 site, https://deepgenerativemodels.github.io/ | syllabus topics (AR, flows, EBMs, score models). The homeworks are not public |
| S4 | Lilian Weng, "What are diffusion models?" https://lilianweng.github.io/posts/2021-07-11-diffusion-models/ | posterior $q(x_{t-1}\mid x_t,x_0)$, NCSN link, learned variance, classifier/CF guidance, distillation, consistency models, latent diffusion, ControlNet, DiT |
| S5 | Lilian Weng, "Flow-based deep generative models" https://lilianweng.github.io/posts/2018-10-13-flow-models/ | change of variables, NICE/RealNVP/Glow, MADE, MAF vs IAF trade-off table |
| S6 | Lilian Weng, "From GAN to WGAN" https://lilianweng.github.io/posts/2017-08-20-gan/ | optimal D, $2\,\mathrm{JS} - 2\log 2$, low-dimensional supports, WGAN duality and clipping |
| S7 | techinterview.org generative-AI interview guide https://www.techinterview.org/post/3233474434/ (full slug in the item source) | relevance: FID, IS and CLIP score expectations; CycleGAN vs pix2pix; when GANs still win |
| S8 | Raschka, *Machine Learning Q and AI*, ch. 9 https://sebastianraschka.com/books/ml-q-and-ai-chapters/ch09/ | families incl. EBMs and consistency models; exercises 9-1 (evaluate generated images) and 9-2 (consistency models) |

Paper ids were checked by fetching each arXiv abstract page: 1605.08803, 1705.07057, 1606.04934, 1706.08500, 1904.06991, 2011.13456, 2206.00927, 2303.01469, 1701.07875, 1704.00028, 1606.05328, 1609.03499, 2202.04200, 2404.02905, 1701.05517, 2212.09748, 2311.17042, 1606.03498, 2306.04675, 2002.09797.

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| gen-vae-reparam-kl | code | 5 | 3 | 5 | 3 | 5 | 21 | keep (merge target) |
| gen-vae-elbo-bernoulli | code | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| gen-gan-losses | code | 4 | 4 | 5 | 5 | 5 | 23 | keep |
| gen-noise-schedules | code | 3 | 3 | 5 | 4 | 4 | 19 | keep, **fixed** (K 4 -> 5) |
| gen-ddpm-forward-targets | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| gen-ddim-step | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| gen-cfg-combine | code | 4 | 2 | 5 | 3 | 5 | 19 | keep (code twin of gen-cfg-tradeoff) |
| gen-flow-matching | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| gen-family-tradeoffs | recall | 5 | 3 | 4 | 4 | 4 | 20 | keep |
| gen-eps-is-score | math | 4 | 5 | 4 | 4 | 5 | 22 | keep, relabelled to "Score-based view" |
| gen-why-predict-noise | recall | 4 | 4 | 4 | 3 | 4 | 19 | keep |
| gen-latent-diffusion | recall | 5 | 3 | 4 | 5 | 4 | 21 | keep |
| gen-score-distillation | recall | 3 | 4 | 4 | 5 | 4 | 20 | keep |
| gen-mode-collapse | recall | 4 | 3 | 4 | 4 | 4 | 19 | keep |
| gen-cfg-tradeoff | math | 4 | 5 | 4 | 4 | 4 | 21 | keep |
| gen-flow-vs-diffusion | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep |
| gen-elbo-derivation | math | 5 | 3 | 5 | 3 | 5 | 21 | keep |
| gen-invent-reparam | intuition | 4 | 3 | 4 | **2** | 5 | 18 | **remove** (N <= 2: merged into gen-vae-reparam-kl) |

Code/concept twins kept on purpose: gen-cfg-combine / gen-cfg-tradeoff, gen-flow-matching / gen-flow-vs-diffusion, gen-ddpm-forward-targets / gen-why-predict-noise (the second asks why, the first implements). New twin: gen-affine-coupling / gen-invent-coupling.

The "latent diffusion details" check from the brief: gen-latent-diffusion already covers the two stages, $f = 8$, the 0.18215 latent scale, the KL/VQ-regularized autoencoder with perceptual and adversarial losses, cross-attention text conditioning and the decoder fidelity cap. Each detail was checked against arXiv 2112.10752 and no change was needed. DiT/adaLN-Zero scored 18 (G20) and was not added.

## Judge: web candidates (41 collected, 7 added)

"dup" means an existing item already covers it. "xtrack" means another track owns it. "cut" means it scored at least 19 but lost out to higher scorers under the 24-item cap.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| G01 | Fit a softmax histogram by MLE | S1 hw1 | 2 | 1 | 5 | 3 | 5 | 16 | reject (trivial; probability track) |
| G02 | Discretized mixture-of-logistics likelihood | S1 hw1 | 3 | 4 | 4 | 4 | 4 | 19 | folded into gen-ar-models (cap) |
| G03 | PixelCNN mask A/B construction (code) | S1 hw1 | 3 | 3 | 5 | 3 | 5 | 19 | folded into gen-ar-models (cap) |
| G04 | iGPT palette tokens | S1 hw1 | 3 | 3 | 4 | 3 | 4 | 17 | folded into gen-ar-models |
| G05 | KV caching for an AR image transformer | S1 hw1 | 3 | 2 | 5 | 1 | 5 | 16 | xtrack (transformers) |
| G06 | VQ tokenizer + transformer prior | S1 hw1 | 4 | 3 | 4 | 2 | 4 | 17 | dup vis-visual-tokenization; folded into gen-ar-models |
| G07 | When are VAE latents ignored (2-D posterior collapse) | S1 hw2 | 4 | 3 | 4 | 2 | 4 | 17 | dup gen-elbo-derivation |
| G08 | Hierarchical VAE (NVAE-style learned prior) | S1 hw2 | 3 | 4 | 3 | 5 | 3 | 18 | reject |
| G09 | VQ-VAE codebook/commitment/straight-through | S1 hw2 | 4 | 3 | 4 | 1 | 5 | 17 | dup (vision owns VQ tokenizers) |
| G10 | Minimax vs non-saturating generator | S1 hw3 | 5 | 3 | 5 | 1 | 5 | 19 | dup gen-gan-losses |
| G11 | Spectral normalization | S1 hw3 | 4 | 3 | 4 | 3 | 5 | 19 | folded into gen-gan-divergences |
| G12 | VQGAN patch discriminator | S1 hw3 | 3 | 2 | 4 | 2 | 4 | 15 | dup gen-latent-diffusion |
| G13 | CycleGAN cycle consistency vs pix2pix | S1 hw3, S7 | 3 | 3 | 4 | 5 | 4 | 19 | **cut** (cap) |
| G14 | Continuous-time cosine diffusion training step | S1 hw4 | 4 | 2 | 5 | 1 | 5 | 17 | dup gen-noise-schedules / gen-ddpm-forward-targets |
| G15 | Derive $q(x_{t-1}\mid x_t, x_0)$ mean and variance | S4 | 4 | 4 | 5 | 4 | 5 | 22 | **cut** (cap; best candidate left out) |
| G16 | Learned reverse variance, $L_\text{hybrid}$ | S4 | 3 | 4 | 4 | 4 | 4 | 19 | **cut** (cap) |
| G17 | Classifier guidance | S4 | 4 | 3 | 4 | 2 | 5 | 18 | dup gen-cfg-tradeoff |
| G18 | Progressive distillation / consistency models | S4, S8 ex 9-2 | 4 | 4 | 4 | 3 | 4 | 19 | **cut** (cap; partly in gen-flow-vs-diffusion) |
| G19 | ControlNet zero-convolutions | S4 | 3 | 3 | 4 | 5 | 4 | 19 | **cut** (cap) |
| G20 | DiT and adaLN-Zero | S4 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| G21 | Score SDE: VP/VE, reverse SDE, PF-ODE | S4, S3 | 4 | 5 | 4 | 5 | 4 | 22 | **add** gen-score-sde |
| G22 | NCSN annealed Langevin | S4 | 3 | 3 | 4 | 2 | 4 | 16 | folded into gen-score-sde (Langevin itself is in bay-langevin-sgld) |
| G23a | Affine coupling: forward, inverse, log-det (code) | S5, S3 | 4 | 4 | 5 | 5 | 5 | 23 | **add** gen-affine-coupling |
| G23b | Invent a flow layer; MAF vs IAF | S5 | 4 | 4 | 4 | 3 | 5 | 20 | **add** gen-invent-coupling |
| G24 | Glow 1×1 conv log-det | S5 | 2 | 3 | 5 | 3 | 5 | 18 | folded into gen-affine-coupling answer |
| G25 | FFJORD / Hutchinson trace | S5 | 3 | 4 | 3 | 3 | 4 | 17 | folded into gen-invent-coupling |
| G26 | Optimal D, JS, disjoint supports, WGAN | S6 | 5 | 4 | 5 | 4 | 5 | 23 | **add** gen-gan-divergences |
| G27 | WGAN Lipschitz: clipping vs GP vs SN | S6 | 4 | 3 | 4 | 3 | 4 | 18 | merged into G26 |
| G28 | Feature matching / minibatch discrimination | S6 | 3 | 2 | 4 | 2 | 4 | 15 | dup gen-mode-collapse |
| G29 | Compute FID (code) | S7 | 5 | 3 | 5 | 5 | 5 | 23 | **add** gen-fid |
| G30 | IS strengths and limits | S7 | 4 | 3 | 4 | 4 | 4 | 19 | merged into gen-eval-metrics |
| G31 | CLIP score for text-to-image | S7 | 4 | 2 | 4 | 4 | 4 | 18 | merged into gen-eval-metrics |
| G32 | Why are VAE samples blurry | S7 | 5 | 2 | 4 | 1 | 5 | 17 | dup gen-family-tradeoffs |
| G33 | Reparameterization trick | S7 | 5 | 2 | 5 | 1 | 5 | 18 | dup gen-vae-reparam-kl |
| G34 | Latent vs pixel diffusion cost | S7 | 5 | 2 | 5 | 1 | 5 | 18 | dup gen-latent-diffusion |
| G35 | When GANs still beat diffusion | S7 | 3 | 2 | 3 | 2 | 4 | 14 | dup gen-family-tradeoffs |
| G36 | How to evaluate generated images (incl. precision/recall) | S8 ex 9-1, S7 | 5 | 4 | 4 | 4 | 4 | 21 | **add** gen-eval-metrics |
| G37 | AR image/audio models, blind spot, parallel decoding | S1 hw1, S2, S8 | 4 | 4 | 4 | 5 | 4 | 21 | **add** gen-ar-models |
| G38 | EBMs and contrastive divergence | S2, S3, S8 | 2 | 3 | 3 | 5 | 4 | 17 | reject (rarely asked; MCMC in bayes) |
| G39 | IWAE bound | S3 (VAE topic; no handout available) | 3 | 4 | 4 | 4 | 4 | 19 | **cut** (cap) |
| G40 | Bits/dim vs sample quality | S8 | 3 | 3 | 4 | 3 | 4 | 17 | folded into gen-eval-metrics |
| G41 | CycleGAN / pix2pix with paired vs unpaired data | S7 | 3 | 2 | 4 | 4 | 4 | 17 | merged into G13 |

## Removed items

| id | reason |
|---|---|
| gen-invent-reparam | Scored 18 with N = 2. Its core (rewrite $z = \mu + \sigma\epsilon$, pathwise vs REINFORCE) is already in gen-vae-reparam-kl's answer, and the variance comparison is worked numerically in `bay-reparam-vs-score-variance`. The unique part (discrete latents: Gumbel-softmax, straight-through, REINFORCE with control variates) was moved into gen-vae-reparam-kl. |

## Merged items

| from | into | what moved |
|---|---|---|
| gen-invent-reparam | gen-vae-reparam-kl | pathwise vs score-function variance argument, reparameterizability requirements, discrete-latent alternatives |
| G27, G11 (web) | gen-gan-divergences | Lipschitz enforcement (clipping, gradient penalty, spectral norm) |
| G02, G03, G04, G06 (web) | gen-ar-models | discretized logistic mixture, mask A/B, iGPT palette, VQ token priors |
| G30, G31, G40 (web) | gen-eval-metrics | IS limits, CLIP score, bits/dim vs sample quality |
| G24, G25 (web) | gen-affine-coupling, gen-invent-coupling | Glow 1×1 convs, continuous flows with the Hutchinson trace |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| gen-gan-divergences | math | GANs | https://lilianweng.github.io/posts/2017-08-20-gan/ | 23 |
| gen-affine-coupling | code (medium) | Normalizing flows | https://lilianweng.github.io/posts/2018-10-13-flow-models/ | 23 |
| gen-fid | code (medium) | Evaluation | techinterview.org generative-AI guide (S7) | 23 |
| gen-score-sde | math (hard) | Score-based view | https://lilianweng.github.io/posts/2021-07-11-diffusion-models/ | 22 |
| gen-ar-models | recall | Model families | https://github.com/rll/deepul/blob/master/homeworks/hw1/hw1.ipynb | 21 |
| gen-eval-metrics | recall | Evaluation | https://sebastianraschka.com/books/ml-q-and-ai-chapters/ch09/ | 21 |
| gen-invent-coupling | intuition | Normalizing flows | https://lilianweng.github.io/posts/2018-10-13-flow-models/ | 20 |

Every added item has a `source` field. Link chips point to arXiv abstracts and Lilian Weng's posts, all stable pages. The techinterview and Raschka pages appear only as `source`, with no link chip.

**Code-item tests and mutation testing.** Both new code items have 2 visible and 4-5 hidden tests. Expected values come from independent computations:
- **gen-affine-coupling**: a hand-computed example; a scalar-loop reference layer; a central-finite-difference Jacobian whose `log|det|` checks `log_det` and `log_prob`; and round trips in both directions.
- **gen-fid**: a hand-computed 1-D case ($16 + (\sqrt2 - \sqrt8)^2 = 18$), the pure-shift identity $\lVert c\rVert^2$, and a separate reference that takes symmetric square roots via `eigh` ($\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2}$) instead of the solution's eigenvalues of $\Sigma_1\Sigma_2$.

Planted bugs (every one fails at least one test):

| item | planted bug | failing tests |
|---|---|---|
| gen-affine-coupling | log-det sums tanh before masking | 2, 4, 6 |
| gen-affine-coupling | inverse divides by $e^s$ before subtracting $t$ | 1, 5 |
| gen-affine-coupling | conditioner sees the full $x$ | 1-5 |
| gen-affine-coupling | log-prob missing the $-\frac D2\log 2\pi$ normalizer | 4 |
| gen-fid | $\mathrm{tr}(\Sigma_a^{1/2}\Sigma_b^{1/2})$ (only right when the covariances commute) | 2, 4 |
| gen-fid | biased covariance (ddof = 0) | 0, 2, 4 |
| gen-fid | elementwise `sqrt` of $\Sigma_a\Sigma_b$ | 1-4 |

## Edited kept items (concrete flaws only)

| id | flaw | fix |
|---|---|---|
| gen-noise-schedules | Answer said the cosine schedule makes "log-SNR fall roughly linearly in the middle". Nichol & Dhariwal (2102.09672) design it so that $\bar\alpha_t$ has a linear drop-off in the middle and changes little near the ends; log-SNR is not linear there. | Reworded to the paper's claim. |
| gen-vae-reparam-kl | (merge target) | Answer gained the pathwise vs REINFORCE argument and the discrete-latent alternatives from the removed item. |
| gen-eps-is-score | (relabel) | Concept "Diffusion" -> "Score-based view", next to the new gen-score-sde. Id unchanged. |

All other kept items were checked against their cited papers (DDPM, DDIM, CFG and guidance rescale, LDM, DreamFusion, SD3, Arjovsky & Bottou's $\mathrm{KL} - 2\,\mathrm{JS}$ result for the non-saturating loss). No other errors were found.

## Concepts that were missing (now filled)

- **Normalizing flows**: none before. Now gen-affine-coupling (code: forward, inverse, log-det, likelihood) and gen-invent-coupling (change of variables, coupling vs MAF/IAF, limits, continuous flows).
- **Score-based SDE view**: only implicit in gen-eps-is-score before. Now gen-score-sde covers VP/VE SDEs, the reverse-time SDE, the probability-flow ODE, likelihoods, and how DDPM and DDIM fit as discretizations.
- **Autoregressive image/audio models**: none before. Now gen-ar-models covers PixelCNN masks and blind spot, discretized logistic mixtures, WaveNet, VQ/RVQ token priors, MaskGIT and VAR.
- **Evaluation metrics (FID, IS, precision/recall)**: only mentioned in passing before. Now gen-fid (code) and gen-eval-metrics (recall).
- **GAN theory**: optimal discriminator, JS and WGAN were only one sentence in gen-gan-losses. Now gen-gan-divergences.
- **Still missing, cut for the size cap**:
  - DDPM posterior derivation (G15, 22)
  - CycleGAN (G13, 19)
  - learned reverse variance (G16, 19)
  - distillation and consistency models (G18, 19)
  - ControlNet (G19, 19)
  - IWAE (G39, 19)

  If the cap is relaxed, add G15 first, then G18.

## Cross-track duplicates (for the other tracks' passes)

- `bay-reparam-vs-score-variance` (bayes) overlaps the reparameterization content. This track keeps the VAE-specific code item; bayes owns the estimator-variance calculation. No action needed.
- `prob-gaussian-kl` (probability) derives the VAE KL term; gen-vae-reparam-kl implements it. This is a code/derivation pair across tracks, so no action is needed.
- `math-convexity-jensen` (math) part (b) derives the ELBO by Jensen, which overlaps gen-elbo-derivation. VAEs are owned by generative; the math pass could drop part (b) or keep it as a one-line application.
- `ml-em-elbo-coordinate-ascent` (ml) and `bay-elbo-gaussian` (bayes) use the same ELBO identity in EM/VI settings. Different focus, so no action is needed.
- `bay-langevin-sgld` (bayes) owns Langevin dynamics; gen-score-sde and gen-eps-is-score refer to it in prose only.
- `vis-visual-tokenization` (vision) owns VQ tokenizers; gen-ar-models refers to them only as the input to AR priors.
