"""Track (path part) metadata. Order here is the order of the learning path."""

TRACKS = [
    {"id": "math", "title": "Math & Linear Algebra", "blurb": "Vectors, matrices, decompositions, calculus and optimization you lean on everywhere."},
    {"id": "probability", "title": "Probability & Puzzles", "blurb": "Distributions, estimators, expectations, and the classic interview puzzles."},
    {"id": "optimization", "title": "Optimization", "blurb": "Convexity, convergence rates, acceleration, duality, proximal and second-order methods, non-convex landscapes."},
    {"id": "ml", "title": "Classical ML", "blurb": "Regression, trees, kernels, clustering, PCA, EM, metrics, bias-variance."},
    {"id": "theory", "title": "Learning & Information Theory", "blurb": "PAC, VC and Rademacher bounds, implicit bias, entropy, mutual information, compression."},
    {"id": "bayes", "title": "Bayesian & Probabilistic ML", "blurb": "Variational inference, MCMC, Gaussian processes, uncertainty and calibration."},
    {"id": "dl", "title": "Deep Learning Core", "blurb": "Backprop by hand, layers, normalization, initialization, optimizers, training dynamics."},
    {"id": "vision", "title": "Vision, Multimodal & SSL", "blurb": "ResNets and ViTs, contrastive and masked self-supervision, CLIP, vision-language models, detection."},
    {"id": "transformers", "title": "Transformers & Architectures", "blurb": "Attention and its variants, positional schemes, MoE, SSMs and linear attention."},
    {"id": "pretraining", "title": "Pretraining & Scaling", "blurb": "Tokenization, data, objectives, scaling laws, compute accounting, mixed precision, parallelism."},
    {"id": "posttraining", "title": "Post-training & Alignment", "blurb": "SFT, reward models, RLHF with PPO, DPO and friends, GRPO, RLVR, PEFT."},
    {"id": "inference", "title": "Inference & Efficiency", "blurb": "KV cache, batching, paged attention, speculative decoding, quantization, serving math."},
    {"id": "reasoning", "title": "Reasoning & Agents", "blurb": "CoT, self-consistency, search, verifiers and PRMs, tool use, RAG, multi-hop, agent benchmarks."},
    {"id": "interp", "title": "Interpretability & Safety", "blurb": "Probing, logit lens, activation patching, SAEs and superposition, attribution, steering, red-teaming."},
    {"id": "rl", "title": "Reinforcement Learning", "blurb": "MDPs, dynamic programming, TD and Q-learning, policy gradients, actor-critic, PPO, MCTS."},
    {"id": "generative", "title": "Generative Models", "blurb": "VAEs, GANs, diffusion and flow matching, guidance."},
    {"id": "graphs", "title": "Graphs & GNNs", "blurb": "Graph algorithms for ML, spectral view, message passing, GCN and GAT."},
    {"id": "causal", "title": "Causal Inference", "blurb": "SCMs, do-calculus, adjustment, propensity methods, IV, counterfactuals."},
    {"id": "timeseries", "title": "Time Series & Forecasting", "blurb": "Baselines, metrics, probabilistic forecasts, foundation models for time series."},
    {"id": "systems", "title": "ML Systems & Design", "blurb": "Design rounds, retrieval and vector search, recommenders, distributed training comms, experiment statistics."},
    {"id": "dsa", "title": "Coding Interview (DSA)", "blurb": "LeetCode-style patterns: DP, graphs, trees, two pointers, heaps, intervals, and more."},
]

TRACK_IDS = [t["id"] for t in TRACKS]
TYPES = ["code", "recall", "math", "intuition", "puzzle"]
DIFFICULTIES = ["easy", "medium", "hard"]
