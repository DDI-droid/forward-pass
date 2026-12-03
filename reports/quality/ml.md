# Quality pass: `ml` track (classical ML)

File: `content_src/ml.py` (id prefix `ml-`). Protocol: `QUALITY_PASS.md`. Run date: 2026-12-02.
Validation: `python tools/build.py content_src/ml.py` reports **66 items, 25 code items checked, 0 errors, 0 warnings**.
New items were drafted in `content_src/_scratch_ml.py`, validated there (19 items, 0 errors), then merged. The scratch file is deleted.

## Summary

| | before | after |
|---|---|---|
| items | 50 | 66 (limit 40-67) |
| code | 21 (42%) | 25 (38%) |
| recall | 13 | 18 |
| math | 8 | 12 |
| intuition | 4 | 5 |
| puzzle | 4 | 6 |

- 47 existing items kept with their ids unchanged. 3 removed (2 exact duplicates inside the track, 1 duplicate of theory-owned items). 19 added, each scoring at least 20/25.
- 2 kept items edited for concrete flaws: `ml-double-descent` (near-duplicate of `dl-double-descent`, now a derivation; type changed recall -> math) and `ml-puzzle-vc-rectangles` (absorbed facts from the removed VC recall).
- Concepts relabelled (ids unchanged): "Trees & ensembles" (8 items, 11 with additions) split into "Decision trees" and "Ensembles & boosting"; "Clustering & EM" -> "Clustering & latent variables" (it now holds the HMM item); "PCA" -> "Dimensionality reduction" (it now holds t-SNE/UMAP). New concept: "Features & imperfect data".
- Code share fell from 42% to 38%, because most real gaps (feature selection, missing data, pruning, soft margin, naive Bayes assumptions) are conceptual. Each of the 4 new code items fills a gap that has no other code item: LOOCV, kernel perceptron, XGBoost gain, HMM.

## Counts by concept

| concept | before | after | added | removed / moved |
|---|---|---|---|---|
| Linear models | 6 | 8 | ml-glm-exponential-family, ml-perceptron-mistake-bound | |
| Regularization | 5 | 5 | | |
| Generalization | 6 | 4 | | ml-vc-dimension-generalization, ml-puzzle-hypercube-neighborhood |
| Kernels & SVMs | 5 | 8 | ml-kernel-perceptron, ml-kernel-closure, ml-soft-margin-svm | |
| Decision trees (new label) | - | 4 | ml-xgboost-split-gain, ml-tree-pruning, ml-puzzle-ccp-alpha | ml-decision-stump-split moved in |
| Ensembles & boosting (was Trees & ensembles) | 8 | 7 | | ml-decision-stump-split moved out |
| Clustering & latent variables (was Clustering & EM) | 4 | 5 | ml-hmm-viterbi | |
| Dimensionality reduction (was PCA) | 2 | 3 | ml-tsne-umap | |
| Nearest neighbors & Bayes | 3 | 5 | ml-naive-bayes-assumptions, ml-puzzle-nb-duplicate-feature | |
| Metrics & calibration | 7 | 7 | ml-puzzle-f1-random-baseline | ml-puzzle-auc-by-hand |
| Validation & data | 4 | 6 | ml-loocv-ridge-shortcut, ml-learning-curves | |
| Features & imperfect data (new) | - | 4 | ml-feature-selection, ml-missing-data, ml-invent-pu-learning, ml-puzzle-mean-imputation | |

Every concept has at least 3 items. The important ones (linear models, kernels/SVMs, ensembles, metrics, validation) have 6-8.

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | Chip Huyen, ML Interviews 8.1.2 https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html | 14 classical-ML question groups: feature selection, naive Bayes, k-means/GMM, kNN, SVM, gradient boosting; relevance calibration |
| S2 | Chip Huyen 7.2 https://huyenchip.com/ml-interviews-book/contents/7.2-sampling-and-creating-training-data.html | 28 data questions: missing values (>30% missing, selection bias), imbalance, leakage, duplicates |
| S3 | Chip Huyen 7.3 https://huyenchip.com/ml-interviews-book/contents/7.3-objective-functions,-metrics,-and-evaluation.html | 28 questions: bias/variance diagnosis, CV, F1 under 99:1 imbalance, log loss vs MSE |
| S4 | Chip Huyen 7.1 https://huyenchip.com/ml-interviews-book/contents/7.1-basics.html | 23 basics (ERM, parametric vs non-parametric, ensembling, L1 sparsity); mostly duplicates |
| S5 | Raschka, *Machine Learning Q and AI*, ch. 28 (the k in k-fold) https://sebastianraschka.com/books/ml-q-and-ai-chapters/ch28/ and ch. 24 (Poisson vs ordinal regression) | LOOCV trade-offs (folded into the LOOCV item); Poisson regression framing |
| S6 | Stanford CS229 PS1 (summer 2019) https://cs229.stanford.edu/summer2019/ps1.pdf | positive-only labels, Poisson regression, GLM convexity, GDA vs LR |
| S7 | Stanford CS229 PS2 https://cs229.stanford.edu/summer2019/ps2.pdf | constructing kernels, kernelized perceptron, spam naive Bayes, Bayesian regularization |
| S8 | Stanford CS229 PS3 https://cs229.stanford.edu/summer2019/ps3.pdf | k-means compression, semi-supervised EM, PCA, ICA (all rejected or duplicates) |
| S9 | CMU 10-701 S26 midterm review https://www.cs.cmu.edu/~10701-s26/recs/midterm_practice_sol.pdf | trees with error rate vs information gain, kNN LOOCV, Var(w_hat), MLE/MAP |
| S10 | CMU 10-701 F10 midterm solutions https://www.cs.cmu.edu/~aarti/Class/10701/exams/midterm2010f_sol.pdf | squared-slack SVM dual, SVM LOO error <= #SV/n, boosting, Bayes-optimal classifier |
| S11 | CMU 10-701 S11 midterm solutions https://www.cs.cmu.edu/~tom/10701_sp11/midterm_sol.pdf | naive Bayes with a duplicated feature (error rises), NB vs LR |
| S12 | CMU 10-701 midterm solutions (Xing/Bar-Joseph) https://www.cs.cmu.edu/~epxing/Class/10701/files/midterm_solutions.pdf | bias/variance effect table, NB smoothing, semi-supervised section |
| S13 | CMU 10-601 S25 exam 1 practice solutions https://www.cs.cmu.edu/~mgormley/courses/10601-s25/handout/exam1_practice_solutions.pdf | perceptron (mistake bound depends only on R and margin), pruning with validation data |
| S14 | ESL book site https://hastie.su.domains/ElemStatLearn/ | §7.10 LOOCV/GCV shortcut, §7.10.2 wrong-way CV, §9.2 cost-complexity pruning |
| S15 | XGBoost docs, Introduction to boosted trees https://xgboost.readthedocs.io/en/stable/tutorials/model.html | second-order leaf weight and split gain |
| S16 | scikit-learn tree docs https://scikit-learn.org/stable/modules/tree.html | exact cost-complexity formulas (fetched and checked), NaN handling in trees |
| S17 | Distill, How to use t-SNE effectively https://distill.pub/2016/misread-tsne/ | what t-SNE plots do and do not show |
| S18 | Jurafsky & Martin SLP3 Appendix A https://web.stanford.edu/~jurafsky/slp3/A.pdf | HMM forward/Viterbi reference |

Papers whose arXiv ids were checked against the abs page title before linking: 1903.08560 (Hastie et al., ridgeless least squares), 1903.07571 (Belkin, Hsu & Xu, weak features), 1703.00593 (nnPU), 1802.03426 (UMAP), 1603.02754 (XGBoost).

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

| id | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|
| ml-linreg-normal-equation | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| ml-linreg-gradient-descent | code | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| ml-ridge-closed-form | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| ml-lasso-coordinate-descent | code | 4 | 4 | 5 | 5 | 5 | 23 | keep |
| ml-logistic-regression-gd | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| ml-softmax-regression-step | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| ml-knn-classify | code | 3 | 2 | 5 | 4 | 5 | 19 | keep |
| ml-gaussian-naive-bayes | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| ml-kmeans-lloyd | code | 4 | 3 | 5 | 4 | 5 | 21 | keep (relabelled) |
| ml-gmm-em-step | code | 4 | 4 | 5 | 4 | 5 | 22 | keep (relabelled) |
| ml-pca-svd | code | 4 | 3 | 5 | 4 | 5 | 21 | keep (relabelled) |
| ml-decision-stump-split | code | 4 | 3 | 5 | 4 | 5 | 21 | keep (moved to Decision trees) |
| ml-adaboost-round | code | 3 | 3 | 5 | 3 | 5 | 19 | keep (code twin of ml-adaboost-exponential-loss) |
| ml-gradient-boosting-stumps | code | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| ml-pegasos-svm | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| ml-rbf-kernel-matrix | code | 3 | 2 | 5 | 4 | 5 | 19 | keep |
| ml-precision-recall-f1 | code | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| ml-roc-auc-mann-whitney | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| ml-log-loss-clipping | code | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| ml-stratified-kfold | code | 2 | 2 | 5 | 4 | 5 | 18 | keep |
| ml-standardize-train-stats | code | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| ml-least-squares-gaussian-mle | math | 4 | 3 | 5 | 3 | 5 | 20 | keep (N=3: overlaps prob-mle-vs-map) |
| ml-logistic-loss-convexity | math | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| ml-lda-vs-logistic | recall | 4 | 4 | 4 | 5 | 4 | 21 | keep |
| ml-ridge-svd-shrinkage | math | 4 | 4 | 5 | 3 | 5 | 21 | keep (N=3: math-ridge-closed-form has the SVD factor) |
| ml-l1-vs-l2 | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| ml-invent-elastic-net | intuition | 3 | 4 | 4 | 4 | 4 | 19 | keep |
| ml-bias-variance-derivation | math | 5 | 4 | 5 | 5 | 5 | 24 | keep |
| ml-curse-of-dimensionality | recall | 4 | 3 | 4 | 4 | 5 | 20 | keep |
| ml-double-descent | recall | 4 | 4 | 4 | 1 | 5 | 18 | **refocused** (N=1: near-identical key points to dl-double-descent). Now a math derivation for min-norm least squares; rescored 4/5/4/4/4 = 21 |
| ml-vc-dimension-generalization | recall | 4 | 3 | 4 | 2 | 5 | 18 | **remove** (theory owns VC; covered by thy-fundamental-theorem + thy-rethinking-generalization) |
| ml-svm-margin-dual | math | 5 | 4 | 4 | 5 | 5 | 23 | keep |
| ml-invent-kernel-trick | intuition | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| ml-kernel-ridge-vs-gp | recall | 3 | 4 | 4 | 3 | 5 | 19 | keep (N=3: bayes GP items) |
| ml-bagging-vs-boosting | recall | 5 | 3 | 4 | 4 | 5 | 21 | keep (relabelled) |
| ml-invent-random-forest | intuition | 4 | 4 | 4 | 3 | 5 | 20 | keep (shares the rho sigma^2 formula with bagging-vs-boosting) |
| ml-invent-gradient-boosting | intuition | 4 | 4 | 4 | 3 | 5 | 20 | keep |
| ml-adaboost-exponential-loss | math | 3 | 4 | 5 | 3 | 5 | 20 | keep |
| ml-em-elbo-coordinate-ascent | math | 4 | 5 | 4 | 3 | 5 | 21 | keep (N=3: ELBO identity also in gen-elbo-derivation) |
| ml-kmeans-objective-plusplus | recall | 4 | 3 | 4 | 4 | 5 | 20 | keep |
| ml-pca-variance-reconstruction | math | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| ml-auc-meaning | recall | 5 | 3 | 4 | 3 | 5 | 20 | keep |
| ml-pr-vs-roc-imbalance | recall | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| ml-calibration-platt-isotonic | recall | 4 | 4 | 4 | 4 | 4 | 20 | keep |
| ml-class-imbalance | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| ml-leakage-cv-pitfalls | recall | 5 | 4 | 4 | 5 | 5 | 23 | keep |
| ml-puzzle-auc-by-hand | puzzle | 3 | 1 | 5 | 1 | 5 | 15 | **remove** (it is literally the worked example of ml-roc-auc-mann-whitney) |
| ml-puzzle-oob-fraction | puzzle | 3 | 2 | 5 | 4 | 5 | 19 | keep |
| ml-puzzle-hypercube-neighborhood | puzzle | 3 | 1 | 5 | 2 | 5 | 16 | **remove** (its number, 0.63, is a key point of ml-curse-of-dimensionality) |
| ml-puzzle-vc-rectangles | puzzle | 3 | 3 | 5 | 4 | 5 | 20 | keep, **merge target** (VC is theory-owned; see cross-track) |

All kept items were fact-checked; no factual errors were found. Checks included the k-means++ $8(\ln k+2)$ bound, NP-hardness for $k=2$, the elastic-net grouping bound, the Gaussian-NB boundary $6-\ln2/10$, the prior-shift odds formula, the precision example (15.4%), Pegasos's $\tilde O(1/\lambda T)$, the RFF spectral density $\mathcal N(0,2\gamma I)$, and the Murphy Brier decomposition.

Pairs kept on purpose (implementation + concept): adaboost-round / adaboost-exponential-loss, gradient-boosting-stumps / invent-gradient-boosting, kmeans-lloyd / kmeans-objective-plusplus, gmm-em-step / em-elbo-coordinate-ascent, roc-auc-mann-whitney / auc-meaning, pca-svd / pca-variance-reconstruction, plus the new kernel-perceptron / perceptron-mistake-bound.

## Judge: web candidates (84 collected, 19 added)

"dup" means a kept item already covers it (N = 1). "xtrack" means another track owns it.

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C01 | Assumptions of linear regression | S1 | 3 | 2 | 4 | 3 | 5 | 17 | reject |
| C02 | No feature scaling in logistic regression | S1 | 3 | 2 | 4 | 2 | 5 | 16 | reject (in standardize answer) |
| C03 | Algorithms for a fraud-detection prototype | S1 | 2 | 2 | 2 | 2 | 3 | 11 | reject |
| C04 | Why feature selection; filter/wrapper/embedded pros and cons | S1 | 4 | 3 | 4 | 5 | 5 | 21 | **add** ml-feature-selection |
| C05 | Using all features vs a subset: train/test error | S2 | 3 | 2 | 4 | 3 | 5 | 17 | folded into C04 |
| C06 | Choosing k for k-means; evaluating with/without labels | S1 | 3 | 3 | 4 | 4 | 5 | 19 | merged into C77 (cut) |
| C07 | k-NN: choosing k, effect on bias/variance | S1 | 3 | 2 | 5 | 2 | 5 | 17 | dup (knn, bias-variance) |
| C08 | k-means vs GMM, when to choose | S1 | 4 | 3 | 4 | 2 | 5 | 18 | dup (kmeans-objective-plusplus) |
| C09 | Bagging vs boosting; use in deep learning | S1 | 4 | 3 | 4 | 1 | 5 | 17 | dup |
| C10 | User-item vs item-item CF; cold start | S1 | 4 | 3 | 4 | 4 | 4 | 19 | xtrack (systems: sys-als-step, sys-design-recsys) |
| C11 | Is feature scaling needed for kernel methods | S1 | 3 | 2 | 4 | 2 | 5 | 16 | reject |
| C12 | Why naive Bayes is naive; NB on four tweets with smoothing | S1, S12 | 4 | 3 | 4 | 4 | 5 | 20 | **add** ml-naive-bayes-assumptions |
| C13 | Gradient boosting: what and where it works | S1 | 4 | 2 | 4 | 1 | 5 | 16 | dup |
| C14 | Vanilla SVM on pictured datasets | S1 | 3 | 2 | 2 | 2 | 4 | 13 | reject |
| C15 | Two features with >30% missing; missing data and selection bias | S2 | 4 | 4 | 4 | 5 | 5 | 22 | **add** ml-missing-data |
| C16 | Mean imputation attenuates correlation (quantified) | S2 (derived) | 3 | 3 | 5 | 4 | 5 | 20 | **add** ml-puzzle-mean-imputation |
| C17 | Are train and test from the same distribution (adversarial validation) | S2, Raschka ch.29 | 4 | 3 | 4 | 2 | 5 | 18 | xtrack (systems: sys-shift-monitoring) |
| C18 | Identify and handle outliers | S2 | 3 | 2 | 3 | 4 | 4 | 16 | reject |
| C19 | Remove duplicates? Every point duplicated in train | S2 | 3 | 3 | 4 | 3 | 4 | 17 | reject (leakage answer covers it) |
| C20 | Class imbalance effects; 1% lesion detector with many FNs | S2 | 5 | 3 | 4 | 1 | 5 | 18 | dup (ml-class-imbalance) |
| C21 | Oversample then split: good test, bad production | S2 | 4 | 3 | 4 | 1 | 5 | 17 | dup |
| C22 | Random split of time-ordered spam data leaks | S2 | 4 | 3 | 4 | 1 | 5 | 17 | dup (leakage) |
| C23 | Causes and detection of feature leakage | S2 | 5 | 3 | 4 | 1 | 5 | 18 | dup |
| C24 | Data sparsity effects | S2 | 2 | 2 | 3 | 3 | 4 | 14 | reject |
| C25 | Recognize high bias/variance; loss curves; what to do | S3 | 4 | 3 | 4 | 4 | 5 | 20 | **add** ml-learning-curves |
| C26 | CV methods; why little CV in deep learning | S3 | 3 | 2 | 4 | 3 | 5 | 17 | reject |
| C27 | 99.99%-accurate cancer model | S3 | 4 | 2 | 4 | 1 | 5 | 16 | dup |
| C28 | P/R/F1 from a given confusion matrix | S3 | 2 | 1 | 5 | 2 | 5 | 15 | reject (code item covers) |
| C29 | F1 of always-majority and coin-flip classifiers at 99:1 | S3 | 3 | 3 | 5 | 4 | 5 | 20 | **add** ml-puzzle-f1-random-baseline |
| C30 | Log loss vs MSE for logistic regression | S3 | 4 | 3 | 5 | 1 | 5 | 18 | dup (logistic-loss-convexity) |
| C31 | RMSE vs MAE | S3 | 3 | 2 | 4 | 2 | 5 | 16 | xtrack (timeseries: ts-point-metrics) |
| C32 | NLL equals cross-entropy (binary) | S3 | 3 | 1 | 5 | 1 | 5 | 15 | xtrack (probability) |
| C33 | MPE vs MAP | S3 | 2 | 3 | 3 | 4 | 3 | 15 | reject |
| C34 | Parametric vs non-parametric | S4 | 3 | 2 | 4 | 4 | 5 | 18 | reject |
| C35 | Why ensembling independent models helps | S4 | 4 | 3 | 4 | 1 | 5 | 17 | dup (rho sigma^2) |
| C36 | L1 sparsity vs L2 | S4 | 5 | 3 | 4 | 1 | 5 | 18 | dup |
| C37 | ERM: what is the risk, why "empirical" | S4 | 3 | 2 | 4 | 2 | 5 | 16 | xtrack (theory) |
| C38 | Large k in k-fold: bias, variance, compute; LOOCV with accuracy | S5 | 3 | 3 | 4 | 4 | 4 | 18 | folded into C39 |
| C39 | LOOCV for linear smoothers in one fit (Sherman-Morrison, GCV) | S14, S5 | 3 | 4 | 5 | 5 | 5 | 22 | **add** ml-loocv-ridge-shortcut (code) |
| C40 | Poisson vs ordinal regression | S5 | 2 | 2 | 4 | 4 | 4 | 16 | folded into C43 |
| C41 | GDA vs logistic regression | S6 | 4 | 4 | 4 | 1 | 5 | 18 | dup (lda-vs-logistic) |
| C42 | Positive-only labels: P(t=1/x) = P(y=1/x)/alpha | S6 | 4 | 4 | 5 | 5 | 5 | 23 | **add** ml-invent-pu-learning |
| C43 | Poisson regression as a GLM; canonical response | S6 | 3 | 4 | 5 | 5 | 5 | 22 | **add** ml-glm-exponential-family |
| C44 | Convexity of GLM NLL (Hessian = Var) | S6 | 3 | 4 | 5 | 4 | 5 | 21 | merged into C43 |
| C45 | "Linear in what?" feature maps | S6 | 2 | 2 | 4 | 3 | 5 | 16 | reject |
| C46 | Logistic regression fails to converge on separable data | S7 | 4 | 3 | 4 | 1 | 5 | 17 | dup |
| C47 | Spam NB with Laplace smoothing, most indicative tokens (code) | S7 | 3 | 3 | 5 | 4 | 5 | 20 | cut for size (NB now has code + recall + puzzle) |
| C48 | Constructing kernels: closure properties | S7 | 3 | 4 | 5 | 4 | 5 | 21 | **add** ml-kernel-closure |
| C49 | Kernelizing the perceptron | S7 | 3 | 3 | 5 | 5 | 5 | 21 | **add** ml-kernel-perceptron (code) |
| C50 | Bayesian interpretation of regularization | S7 | 4 | 3 | 5 | 1 | 5 | 18 | dup |
| C51 | KL divergence and maximum likelihood | S8 | 4 | 3 | 5 | 1 | 5 | 18 | xtrack (probability) |
| C52 | k-means image compression factor | S8 | 2 | 2 | 5 | 2 | 5 | 16 | reject |
| C53 | Semi-supervised EM | S8, S12 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| C54 | PCA minimizes projection distance | S8 | 4 | 3 | 5 | 1 | 5 | 18 | dup |
| C55 | ICA: Gaussian sources unidentifiable; Laplace-source update | S8 | 2 | 4 | 4 | 5 | 4 | 19 | reject (low R) |
| C56 | Tree split by error rate vs information gain (OR function) | S9 | 3 | 3 | 5 | 2 | 5 | 18 | dup (stump answer) |
| C57 | Runtime of multiway threshold search | S9 | 2 | 2 | 4 | 3 | 4 | 15 | reject |
| C58 | 1-NN <= 2x Bayes error only asymptotically | S9 | 3 | 2 | 5 | 1 | 5 | 16 | dup (knn answer) |
| C59 | Weighted 2-NN / LOOCV error of 3-NN on a figure | S9 | 2 | 2 | 3 | 2 | 5 | 14 | reject |
| C60 | Difference features add nothing to linear regression | S9 | 3 | 2 | 5 | 3 | 5 | 18 | reject |
| C61 | Derive Var(w_hat) = sigma^2 (X^T X)^-1 | S9 | 3 | 2 | 5 | 2 | 5 | 17 | dup (least-squares-gaussian-mle) |
| C62 | A prior always exists making MAP = MLE | S9 | 2 | 2 | 4 | 3 | 4 | 15 | reject |
| C63 | Bayes-optimal classifier under asymmetric loss | S10 | 3 | 3 | 4 | 3 | 5 | 18 | reject (cost threshold in class-imbalance) |
| C64 | Squared-slack SVM: xi >= 0 redundant, dual with K + I/C | S10 | 3 | 4 | 5 | 4 | 4 | 20 | merged into C66 |
| C65 | SVM leave-one-out error <= #SV/n | S10 | 3 | 4 | 5 | 4 | 5 | 21 | merged into C66 |
| C66 | Soft-margin SVM: hinge equivalence, C, support-vector types, SVM vs LR | S10, S1 | 5 | 4 | 4 | 4 | 5 | 22 | **add** ml-soft-margin-svm |
| C67 | Why weak learners in boosting; AdaBoost rounds | S10 | 3 | 3 | 4 | 2 | 5 | 17 | dup |
| C68 | Naive Bayes with a duplicated feature: error rises | S11 | 4 | 4 | 5 | 5 | 5 | 23 | **add** ml-puzzle-nb-duplicate-feature (own numbers) |
| C69 | NB with infinite data still errs (Bayes error) | S11 | 2 | 2 | 5 | 2 | 5 | 16 | folded into C68 |
| C70 | Bayes-net parameter counts and independence | S11 | 2 | 3 | 4 | 4 | 4 | 17 | reject (graphical models out of scope) |
| C71 | Train/test accuracy vs tree size: where to prune | S11 | 3 | 2 | 4 | 3 | 5 | 17 | folded into C73 |
| C72 | Bias/variance effect table (regularization, k, pruning, dropout, non-SVs) | S12 | 3 | 2 | 5 | 3 | 5 | 18 | reject (facts used in C66) |
| C73 | Pre- vs post-pruning, cost-complexity weakest link, choosing alpha | S13, S14, S16 | 4 | 4 | 4 | 5 | 5 | 22 | **add** ml-tree-pruning |
| C74 | Compute weakest-link alpha breakpoints on a small tree | S16 (derived) | 3 | 3 | 5 | 4 | 5 | 20 | **add** ml-puzzle-ccp-alpha |
| C75 | Perceptron convergence (Novikoff) bound | S13 | 4 | 4 | 5 | 5 | 5 | 23 | **add** ml-perceptron-mistake-bound |
| C76 | Batch perceptron trace by hand | S13 | 2 | 1 | 5 | 2 | 5 | 15 | reject (kernel-perceptron tests do this) |
| C77 | Clustering beyond k-means (hierarchical, DBSCAN, spectral) + choosing/evaluating k | S1 | 3 | 3 | 4 | 5 | 5 | 20 | cut for size (limit 67); best next addition |
| C78 | Wrong way to do CV (feature selection before CV) | S14 | 5 | 3 | 5 | 1 | 5 | 19 | dup (leakage) |
| C79 | XGBoost leaf weight and split gain from 2nd-order expansion | S15 | 4 | 4 | 5 | 4 | 5 | 22 | **add** ml-xgboost-split-gain (code) |
| C80 | HMM forward algorithm and Viterbi | S18 | 3 | 4 | 5 | 5 | 5 | 22 | **add** ml-hmm-viterbi (code) |
| C81 | PCA vs t-SNE vs UMAP; reading embedding plots | S17 | 4 | 4 | 4 | 5 | 4 | 21 | **add** ml-tsne-umap |
| C82 | Collinearity and VIF | S1 (linreg assumptions) | 3 | 3 | 5 | 3 | 5 | 19 | reject (ridge-svd covers ill-conditioning) |
| C83 | Isolation forest / anomaly detection | S2 (outliers) | 2 | 3 | 4 | 5 | 4 | 18 | reject |
| C84 | Ridgeless least-squares risk: bias/variance across p = n | arXiv 1903.08560 | 4 | 5 | 4 | 4 | 4 | 21 | used to **refocus** ml-double-descent |

## Removed items

| id | reason |
|---|---|
| ml-puzzle-auc-by-hand | Scored 15. Same scores (0.9, 0.6, 0.4 vs 0.7, 0.4, 0.2 -> 13/18) as the worked example and visible test of ml-roc-auc-mann-whitney (N = 1). Nothing to merge: the code item already contains the hand calculation. |
| ml-puzzle-hypercube-neighborhood | Scored 16. Its answer (edge $0.01^{1/10}=0.63$) is a key point of ml-curse-of-dimensionality (N = 2, gate). |
| ml-vc-dimension-generalization | Scored 18 with N = 2. Theory owns VC/PAC; thy-fundamental-theorem (Sauer-Shelah, sample complexity) and thy-rethinking-generalization (random labels, vacuous bounds) cover it better. The two facts unique to it went into ml-puzzle-vc-rectangles. |

No learner progress was lost: `data/progress.json` has no entries for the three removed ids.

## Merged items

| from | into | what moved |
|---|---|---|
| ml-vc-dimension-generalization | ml-puzzle-vc-rectangles | halfspaces have VC $= d+1$ (Radon), and $\mathrm{sign}(\sin\omega x)$ shows VC is not parameter count |
| C38 (Raschka ch.28) | ml-loocv-ridge-shortcut | choosing $k$ in $k$-fold, LOOCV with accuracy |
| C44, C40 | ml-glm-exponential-family | GLM convexity ($a''=\mathrm{Var}$), Poisson vs ordinal note |
| C64, C65, C72 | ml-soft-margin-svm | squared-hinge dual, LOO <= #SV/n, removing non-SVs changes nothing |
| C69 | ml-puzzle-nb-duplicate-feature | single-feature NB attains the Bayes error |
| C71 | ml-tree-pruning | validation-based (reduced-error) pruning |

## Edited kept items (concrete flaws only)

| id | flaw | fix |
|---|---|---|
| ml-double-descent | Near-duplicate of dl-double-descent: four of five key points matched (peak at threshold, ill-conditioned interpolant, label noise and ridge, epoch/sample-wise). | Refocused on the exact finite-sample derivation for isotropic least squares: OLS variance $\sigma^2p/(n-p-1)$; min-norm bias $\|\beta\|^2(1-n/p)$ and variance $\sigma^2n/(p-n-1)$; asymptotic forms; misspecification (weak-features model). Type recall -> math, difficulty medium -> hard, title updated, two arXiv links added. The prompt sends the deep-net picture to dl. Derivation checked by hand (inverse-Wishart means, random-projection bias). |
| ml-puzzle-vc-rectangles | Merge target | Answer gained the halfspace/Radon and $\sin(\omega x)$ facts. |
| 13 items | Concept relabels | Trees & ensembles -> Decision trees (1) / Ensembles & boosting (7); Clustering & EM -> Clustering & latent variables (4); PCA -> Dimensionality reduction (2). Ids unchanged. |

## Added items

| id | type | concept | source | score |
|---|---|---|---|---|
| ml-invent-pu-learning | intuition (hard) | Features & imperfect data | https://cs229.stanford.edu/summer2019/ps1.pdf | 23 |
| ml-perceptron-mistake-bound | math | Linear models | https://www.cs.cmu.edu/~mgormley/courses/10601-s25/handout/exam1_practice_solutions.pdf | 23 |
| ml-puzzle-nb-duplicate-feature | puzzle | Nearest neighbors & Bayes | https://www.cs.cmu.edu/~tom/10701_sp11/midterm_sol.pdf | 23 |
| ml-missing-data | recall | Features & imperfect data | https://huyenchip.com/ml-interviews-book/contents/7.2-sampling-and-creating-training-data.html | 22 |
| ml-soft-margin-svm | recall | Kernels & SVMs | https://www.cs.cmu.edu/~aarti/Class/10701/exams/midterm2010f_sol.pdf | 22 |
| ml-tree-pruning | recall | Decision trees | https://scikit-learn.org/stable/modules/tree.html#minimal-cost-complexity-pruning | 22 |
| ml-glm-exponential-family | math | Linear models | https://cs229.stanford.edu/summer2019/ps1.pdf | 22 |
| ml-loocv-ridge-shortcut | code | Validation & data | https://hastie.su.domains/ElemStatLearn/ | 22 |
| ml-xgboost-split-gain | code | Decision trees | https://xgboost.readthedocs.io/en/stable/tutorials/model.html | 22 |
| ml-hmm-viterbi | code | Clustering & latent variables | https://web.stanford.edu/~jurafsky/slp3/A.pdf | 22 |
| ml-feature-selection | recall | Features & imperfect data | https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html | 21 |
| ml-kernel-closure | math | Kernels & SVMs | https://cs229.stanford.edu/summer2019/ps2.pdf | 21 |
| ml-kernel-perceptron | code | Kernels & SVMs | https://cs229.stanford.edu/summer2019/ps2.pdf | 21 |
| ml-tsne-umap | recall | Dimensionality reduction | https://distill.pub/2016/misread-tsne/ | 21 |
| ml-naive-bayes-assumptions | recall | Nearest neighbors & Bayes | https://huyenchip.com/ml-interviews-book/contents/8.1.2-questions.html | 20 |
| ml-learning-curves | recall | Validation & data | https://huyenchip.com/ml-interviews-book/contents/7.3-objective-functions,-metrics,-and-evaluation.html | 20 |
| ml-puzzle-f1-random-baseline | puzzle | Metrics & calibration | https://huyenchip.com/ml-interviews-book/contents/7.3-objective-functions,-metrics,-and-evaluation.html | 20 |
| ml-puzzle-mean-imputation | puzzle | Features & imperfect data | https://huyenchip.com/ml-interviews-book/contents/7.2-sampling-and-creating-training-data.html | 20 |
| ml-puzzle-ccp-alpha | puzzle | Decision trees | https://scikit-learn.org/stable/modules/tree.html#minimal-cost-complexity-pruning | 20 |

Every added item has a `source` field. The 15 non-puzzle items also carry `links` chips to the source; every source is an official course, docs or book page. Puzzles carry only `source`, following the existing puzzle style. Exam and problem-set questions were restated; the NB-duplicate puzzle uses new numbers, so the answer is 0.35, not the exam's 0.30.

**Code-item tests.** Each new code item has 2 visible and 3-5 hidden tests. Expected values come from independent computations:
- ml-loocv-ridge-shortcut: brute-force refitting $n$ times, and a hand-computed 3-point case ($r = 2/7, 8/11, -1/2$).
- ml-kernel-perceptron: a separate primal perceptron implementation (linear kernel), the $(R/\gamma)^2$ bound with a known separator, hand-traced XOR and 3-point cases (including counts of 3 and 4), and a convergence check on RBF rings.
- ml-xgboost-split-gain: ternary-search minimization of each leaf's quadratic (not the closed form), the SSE-reduction equivalence at $h=1,\lambda=0$, and the hand case (gain $4/15$).
- ml-hmm-viterbi: brute-force enumeration over all $K^T$ paths, hand cases ($0.084$, $0.19$; $T=1$), and path-log-prob consistency on a 600-step sequence.

**Mutation tests** (planted bugs, each must fail at least one test):

| item | planted bug | failing tests |
|---|---|---|
| ml-loocv-ridge-shortcut | training residuals (no $1/(1-H_{ii})$) | 0, 1, 2, 3 |
| | divide by $1+H_{ii}$ | 0, 1, 2, 3 |
| | leverages computed without $\lambda$ | 0, 2, 3 |
| ml-kernel-perceptron | score 0 treated as correct | 0, 1, 2, 3, 4, 6 |
| | $y_j$ dropped from the score | 1, 2, 4 |
| | $\alpha_i$ set to 1 instead of incremented | 6 (this bug first passed everything; a hidden test with repeated mistakes was added) |
| ml-xgboost-split-gain | $\lambda$ missing from the parent term | 0, 2, 4 |
| | missing $\frac12$ | 0, 1, 2, 3, 4 |
| | leaf-weight sign flipped | 0, 2 |
| | $\gamma$ ignored | 1, 2 |
| ml-hmm-viterbi | transition matrix transposed | 2, 3 |
| | forward pass uses max | 0, 2, 3 |
| | probability space (underflow) | 4 |
| | transitions ignored in Viterbi | 0, 2, 3, 4 |

## Concepts that were missing (now filled)

- **Feature selection**: only mentioned inside the leakage item. Now ml-feature-selection.
- **Missing data**: absent from the whole app. Now ml-missing-data and ml-puzzle-mean-imputation.
- **Decision-tree pruning**: only mentioned in passing. Now ml-tree-pruning and ml-puzzle-ccp-alpha. Trees became their own concept with ml-xgboost-split-gain.
- **SVM soft margin**: only the last paragraph of the hard-margin dual item. Now ml-soft-margin-svm (hinge equivalence, $C$, SV categories, LOO bound, SVM vs LR).
- **Naive Bayes assumptions**: only the Gaussian NB code existed. Now ml-naive-bayes-assumptions and ml-puzzle-nb-duplicate-feature.
- **Class-imbalance metrics**: already strong (pr-vs-roc, class-imbalance, auc-meaning). Added the chance-level F1 baseline puzzle.
- **GLMs / Poisson regression; the perceptron; kernel validity rules**: absent. Now ml-glm-exponential-family, ml-perceptron-mistake-bound and ml-kernel-perceptron, and ml-kernel-closure.
- **Second-order boosting (XGBoost)**: one sentence before; now a code item.
- **Sequence latent-variable models (HMM)**: absent from every track. Now ml-hmm-viterbi.
- **Nonlinear dimensionality reduction (t-SNE/UMAP)**: absent. Now ml-tsne-umap.
- **Diagnosing bias vs variance in practice, efficient LOOCV**: ml-learning-curves and ml-loocv-ridge-shortcut.
- **Weak/positive-only labels**: ml-invent-pu-learning.
- Not added:
  - by scope rule: recommender basics (systems), adversarial validation (systems), VC/PAC (theory).
  - by score or size: clustering beyond k-means (C77, 20), multinomial NB code (C47, 20), ICA (C55, 19), semi-supervised EM (C53, 18), collinearity/VIF (C82, 19).

## Cross-track duplicates (for the other tracks' passes)

- **dl**: `dl-double-descent` and the old `ml-double-descent` asked the same thing. Resolved on the ml side: ml now holds the least-squares derivation, and dl keeps the phenomenon (model-, epoch- and sample-wise).
- **theory** (owns VC/PAC):
  - The removed ml-vc-dimension-generalization was covered by `thy-fundamental-theorem` and `thy-rethinking-generalization`.
  - `ml-puzzle-vc-rectangles` is a VC exercise kept here because no theory item covers it. Recommendation for the theory pass: adopt it (or an equivalent), plus the halfspace $d+1$ / Radon fact, then ml can drop it.
  - `thy-implicit-bias-max-margin` overlaps the separability paragraph of ml-logistic-loss-convexity (prose only).
- **probability**: `prob-mle-vs-map` overlaps ml-least-squares-gaussian-mle on "ridge = MAP, $\lambda=\sigma^2/\tau^2$, Laplace -> L1". The ml item keeps the linear-model derivation (OLS = Gaussian MLE, biased $\hat\sigma^2$, Laplace noise -> LAD, Gauss-Markov).
- **math**:
  - `math-ridge-closed-form` has the SVD shrinkage factor as one key point; ml-ridge-svd-shrinkage owns the SVD, degrees-of-freedom and PCR treatment.
  - `math-min-norm-implicit-bias` covers the min-norm solution that the refocused ml-double-descent uses (different question).
- **optimization**: `opt-newton-logistic` (IRLS code) is referenced in prose by ml-logistic-loss-convexity and ml-glm-exponential-family. `opt-ista-fista-lasso` is a different algorithm from ml-lasso-coordinate-descent.
- **bayes**:
  - `bay-gp-posterior` and `bay-gp-kernels` vs ml-kernel-ridge-vs-gp: ml keeps only the KRR = GP-mean bridge.
  - `bay-temperature-scaling` (code) vs ml-calibration-platt-isotonic: ml keeps the method comparison.
  - `bay-ensemble-variance` is unrelated to ml's bagging items.
- **generative**: `gen-elbo-derivation` shares the ELBO identity with ml-em-elbo-coordinate-ascent, which is about EM monotonicity.
- **timeseries**: `ts-brier-ece` and `ts-proper-scoring-rules` overlap the scoring-rule prose in ml-log-loss-clipping and ml-calibration-platt-isotonic.
- **interp**: `int-fairness-impossibility` reuses the precision-prevalence identity of ml-pr-vs-roc-imbalance, for a different purpose.
- **systems**:
  - `sys-shift-monitoring` owns adversarial validation (C17).
  - `sys-als-step` and `sys-design-recsys` own recommender basics (C10).

## Protocol notes

- **Most useful sources.** CS229 problem sets gave 5 of 19 additions: PU learning, GLM, kernel closure, kernel perceptron, and the spam-NB idea. CMU 10-701/10-601 exams gave 3 (NB duplicate feature, soft-margin/LOO bound, perceptron). Both are well posed, so C and K are high. Chip Huyen's chapters 7-8 were the best relevance signal and surfaced the missing data-centric topics (missing values, feature selection, learning curves, F1 baselines). About 60% of their questions were already covered (N = 1). Raschka's *ML Q and AI* had little classical-ML content (ch. 24 and 28 only).
- **Size limit was binding.** Two candidates scoring 20 (clustering beyond k-means, multinomial NB code) were cut to stay under 1.35x. The track could absorb them if the limit is relaxed.
- **Mutation testing caught a weak test set again.** "Flag instead of count" in the kernel perceptron passed every original test, because no example was a mistake twice. A hand-traced case with counts 3 and 4 fixed it.
- **Type change on a kept id** (ml-double-descent, recall -> math): both types use `key_points`, so grading and progress keyed by id still work. The protocol does not say whether this is allowed; I treated it as a content fix.