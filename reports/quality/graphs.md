# Quality pass: `graphs` track

Files: `content_src/graphs.py` (16 items, prefix `gnn-`) and `content_src/graphs_more.py` (prefix `gnn2-`). The two files were judged as one set; every item stayed in its file, and new items went into graphs_more.py. Protocol: `QUALITY_PASS.md`. Run: 2026-12-02 to 2026-12-03, resumed once after a usage-limit stop.
Validation: `python tools/build.py content_src/graphs.py content_src/graphs_more.py` reports **37 items, 18 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after |
|---|---|---|
| items (both files) | 32 | 37 |
| graphs.py | 16 | 16 (limit 13-21) |
| graphs_more.py | 16 | 21 (limit 13-21, at the cap) |
| code | 15 (47%) | 18 (49%) |
| recall | 12 | 13 |
| math | 2 | 3 |
| intuition | 1 | 1 |
| puzzle | 2 | 2 |

- 29 existing items kept with ids unchanged.
- 3 removed, all near-duplicates (N = 2) merged into a better item.
- 8 added, each scoring at least 20/25: 3 code, 2 recall, 1 math, 1 intuition, 1 puzzle.
- Concept "Depth pathologies" relabelled to **Failure modes**; it now also holds heterophily and the effective-resistance puzzle. Ids are unchanged.
- The cap on graphs_more.py (21) bound the additions. Three more candidates scored at least 19 but were left out: LightGCN, modularity/Louvain and temporal GNNs (TGN). They are listed for the next pass.

## Counts by concept

| concept | before | after | added | removed |
|---|---|---|---|---|
| Spectral view | 5 | 5 | | |
| Message passing | 5 | 6 | gnn2-egnn-equivariance | |
| Graph algorithms | 2 | 3 | gnn2-spectral-bipartition | |
| Expressivity | 3 | 3 | | |
| Failure modes (was "Depth pathologies") | 2 | 4 | gnn2-heterophily, gnn2-commute-time-puzzle | |
| Link prediction | **1** | 2 | gnn2-link-heuristics | |
| Graph transformers | **1** | 2 | gnn2-rw-structural-enc | |
| Node embeddings | 4 | 4 | gnn2-graph-ssl | gnn2-node2vec-pq |
| Knowledge graphs | 2 | 2 | | |
| Heterogeneous graphs | 3 | 2 | | gnn2-invent-basis-decomp |
| Scalability | 3 | 2 | | gnn2-fanout-puzzle |
| Algorithmic reasoning | **1** | 2 | gnn2-invent-bfs-gnn | |

Three concepts were below the 2-item minimum before the pass (bold). All concepts now have at least 2 items; the core ones (spectral view, message passing, failure modes, node embeddings) have 4-6.

## Sources used

The web research was split: a sub-agent swept CS224W, Hamilton's book and the PyG docs and returned 53 candidates with URLs. Every candidate below was then re-judged here.

| # | source | what it gave |
|---|---|---|
| S1 | Stanford CS224W Autumn 2026 HW1-HW3 https://web.stanford.edu/class/cs224w/homework/CS224W_Aut2627_HW1.pdf (and HW2, HW3) | GNN as random walk, BFS with a GNN, MF view of embeddings, struc2vec, WL proof, spectral GIN, TransE/RotatE, graph transformers, LightGCN/APPNP |
| S2 | CS224W Fall 2023 HW3 https://snap.stanford.edu/class/cs224w-2023/homework/CS_224W_Fall_2023_HW3.pdf | GraphRNN, recsys Recall@K |
| S3 | CS224W slides 05, 07, 11, 18 (web.stanford.edu/class/cs224w/slides/) | splits and feature augmentation, P-GNN and ID-GNN, BPR/PinSAGE, GraphRNN |
| S4 | CS224W 2021 colabs (gdl.readthedocs mirror) https://gdl.readthedocs.io/en/latest/ipynbs/cs224w_2021_fall/CS224W_Colab_1.html | implementation tasks: PyG GraphSAGE/GAT, OGB molhiv, heterogeneous typing |
| S5 | Hamilton, *Graph Representation Learning* https://www.cs.mcgill.ca/~wlh/grl_book/files/GRL_Book.pdf | overlap heuristics, Katz/LHN, RatioCut/NCut, NetMF, pooling, DGI, VGAE, generative models |
| S6 | UW CSE547 21sp HW3 https://courses.cs.washington.edu/courses/cse547/21sp/homeworks/hw3.pdf | NCut relaxation proof, spectral clustering algorithm, Louvain modularity gain |
| S7 | PyG docs (TopKPooling, dense_diff_pool, RandomLinkSplit, SGConv, GAE, DeepGraphInfomax) https://pytorch-geometric.readthedocs.io/ | topics and operator definitions |
| S8 | Papers (abs pages checked): H2GCN 2006.11468, Platonov et al. 2302.11640, Ma et al. 2106.06134, DGI 1809.10341, GRACE 2006.04131, GraphCL 2010.13902, VGAE 1611.07308, EGNN 2102.09844, LSPE 2110.07875, GPS 2205.12454, Black et al. 2302.06835, Spielman-Srivastava 0803.0929, Chen et al. 2002.04025 | research-grade topics and facts for the new items |

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

| id | file | type | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|---|---|
| gnn-sym-norm-adj | graphs | code | 4 | 2 | 5 | 3 | 5 | 19 | keep |
| gnn-gcn-layer | graphs | code | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| gnn-sage-mean | graphs | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| gnn-gat-coefficients | graphs | code | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| gnn-pagerank | graphs | code | 4 | 3 | 5 | 5 | 5 | 22 | keep |
| gnn-laplacian-energy | graphs | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| gnn-label-propagation | graphs | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| gnn-wl-test | graphs | code | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| gnn-spectral-vs-spatial | graphs | recall | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| gnn-gcn-from-chebyshev | graphs | math | 3 | 4 | 5 | 4 | 5 | 21 | keep |
| gnn-oversmoothing | graphs | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep (concept relabelled) |
| gnn-oversquashing | graphs | recall | 4 | 5 | 4 | 4 | 4 | 21 | keep (concept relabelled) |
| gnn-wl-gin-expressivity | graphs | recall | 5 | 5 | 4 | 3 | 5 | 22 | keep |
| gnn-link-prediction | graphs | recall | 4 | 4 | 4 | 5 | 5 | 22 | keep |
| gnn-graph-transformers | graphs | recall | 4 | 4 | 4 | 5 | 4 | 21 | keep |
| gnn-trace-a3-triangles | graphs | puzzle | 3 | 2 | 5 | 4 | 5 | 19 | keep |
| gnn2-walk-skipgram | more | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| gnn2-node2vec-probs | more | code | 4 | 3 | 5 | 4 | 5 | 21 | keep (absorbed gnn2-node2vec-pq) |
| gnn2-transe-margin | more | code | 3 | 3 | 5 | 4 | 5 | 20 | keep |
| gnn2-rgcn-layer | more | code | 3 | 3 | 5 | 4 | 5 | 20 | keep (absorbed gnn2-invent-basis-decomp) |
| gnn2-gin-readout | more | code | 4 | 4 | 5 | 3 | 5 | 21 | keep |
| gnn2-edge-mp | more | code | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| gnn2-neighbor-sampling | more | code | 3 | 3 | 5 | 4 | 5 | 20 | keep (absorbed gnn2-fanout-puzzle) |
| gnn2-shallow-vs-gnn | more | recall | 5 | 4 | 4 | 4 | 5 | 22 | keep |
| gnn2-node2vec-pq | more | recall | 3 | 2 | 5 | 2 | 5 | 17 | **remove** (N = 2) |
| gnn2-kg-embeddings | more | recall | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| gnn2-heterogeneous | more | recall | 3 | 3 | 4 | 4 | 4 | 18 | keep |
| gnn2-invent-basis-decomp | more | intuition | 2 | 3 | 4 | 2 | 5 | 16 | **remove** (N = 2) |
| gnn2-scalability | more | recall | 4 | 4 | 4 | 4 | 5 | 21 | keep |
| gnn2-equivariance | more | math | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| gnn2-algorithmic-reasoning | more | recall | 3 | 4 | 3 | 5 | 4 | 19 | keep |
| gnn2-fanout-puzzle | more | puzzle | 3 | 2 | 5 | 2 | 5 | 17 | **remove** (N = 2) |

Implementation/concept pairs kept on purpose (N = 3 each): gnn-wl-test / gnn-wl-gin-expressivity / gnn2-gin-readout; gnn-sym-norm-adj / gnn-gcn-layer / gnn-gcn-from-chebyshev; gnn2-transe-margin / gnn2-kg-embeddings; gnn2-rgcn-layer / gnn2-heterogeneous.

## Judge: web candidates (54 collected, 8 added)

| # | candidate (restated) | source | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|---|
| G01 | Mean aggregation is one random-walk step | S1 HW1 | 3 | 3 | 4 | 2 | 5 | 17 | dup gnn-oversmoothing |
| G02 | Prove repeated mean aggregation converges to the stationary distribution | S1 HW1 | 3 | 4 | 4 | 2 | 5 | 18 | dup gnn-oversmoothing |
| G03 | Message/aggregate/update that make a GNN execute BFS | S1 HW1 | 3 | 4 | 4 | 4 | 5 | 20 | **add** gnn2-invent-bfs-gnn |
| G04 | Computation-tree depth at which two nodes can differ | S1 HW1 | 3 | 2 | 3 | 2 | 4 | 14 | reject (figure-dependent) |
| G05 | Decoders and objectives of the MF view of shallow embeddings | S1 HW1 | 3 | 3 | 4 | 2 | 5 | 17 | dup gnn2-shallow-vs-gnn |
| G06 | node2vec vs struc2vec on two disjoint cliques | S1 HW1 | 2 | 3 | 4 | 3 | 4 | 16 | folded into gnn2-node2vec-probs (struc2vec caveat) |
| G07 | Neighbourhoods equal under mean and max but not sum | S1 HW1 | 3 | 2 | 5 | 1 | 5 | 16 | dup gnn2-gin-readout |
| G08 | Prove MPNNs are at most 1-WL | S1 HW1 | 4 | 4 | 4 | 2 | 5 | 19 | dup gnn-wl-gin-expressivity (N = 2) |
| G09 | GIN in the adjacency eigenbasis | S1 HW2 | 2 | 4 | 3 | 4 | 4 | 17 | reject |
| G10 | Cospectral graphs and WL-initialized features | S1 HW2 | 2 | 4 | 3 | 3 | 4 | 16 | reject |
| G11 | TransE collapses (no negatives, no margin, no norm constraint) | S1 HW2 | 2 | 3 | 4 | 2 | 5 | 16 | dup gnn2-transe-margin |
| G12 | TransE vs RotatE relation patterns | S1 HW2 | 4 | 3 | 4 | 1 | 5 | 17 | dup gnn2-kg-embeddings |
| G13 | Neighbour-masked attention is GAT-like; dense vs sparse cost | S1 HW3 | 3 | 3 | 4 | 3 | 5 | 18 | reject |
| G14 | Laplacian PEs, sign/basis ambiguity | S1 HW3 | 4 | 4 | 4 | 1 | 4 | 17 | dup gnn-graph-transformers |
| G15 | Graphormer distance-bias radius | S1 HW3 | 3 | 3 | 3 | 2 | 4 | 15 | dup gnn-graph-transformers |
| G16 | LightGCN layer averaging and implicit self-loop | S1 HW3, S3 | 3 | 3 | 4 | 5 | 5 | 20 | not added (file cap; next pass) |
| G17 | APPNP closed form and matching LightGCN weights | S1 HW3 | 3 | 4 | 4 | 3 | 5 | 19 | not added (N = 3, APPNP in gnn-pagerank) |
| G18 | Recall@2 from 1-D user/item embeddings | S2 | 2 | 2 | 3 | 3 | 4 | 14 | reject |
| G19 | Relational-database schema and entity graphs | S1 HW3 | 2 | 3 | 3 | 4 | 4 | 16 | reject |
| G20 | GraphRNN with BFS ordering | S2, S3 | 2 | 3 | 3 | 4 | 4 | 16 | reject |
| G21 | Karate-club statistics and one PageRank step | S4 | 2 | 1 | 4 | 2 | 4 | 13 | reject |
| G22 | nn.Embedding edge classifier | S4 | 2 | 2 | 4 | 1 | 4 | 13 | dup |
| G23 | Count edges from edge_index | S4 | 1 | 1 | 5 | 2 | 5 | 14 | reject |
| G24 | molhiv pooling and masked BCE | S4 | 2 | 2 | 3 | 2 | 4 | 13 | reject |
| G25 | Multi-head GAT with scatter softmax | S4 | 4 | 3 | 4 | 1 | 5 | 17 | dup gnn-gat-coefficients |
| G26 | GraphSAGE lin_l/lin_r form | S4 | 4 | 3 | 4 | 1 | 5 | 17 | dup gnn-sage-mean |
| G27 | Typing the karate club as a heterogeneous graph | S4 | 1 | 1 | 4 | 2 | 4 | 12 | reject |
| G28 | HAN semantic attention in code | S4 | 3 | 3 | 4 | 3 | 4 | 17 | reject (gnn2-heterogeneous) |
| G29 | Transductive vs inductive splits; message vs supervision edges | S3, S7 | 4 | 3 | 4 | 2 | 5 | 18 | dup gnn-link-prediction |
| G30 | Constant features cannot tell a 3-cycle from a 4-cycle | S3 | 3 | 3 | 5 | 2 | 5 | 18 | dup gnn-wl-test |
| G31 | Position-aware GNNs (anchor sets) | S3 | 3 | 4 | 4 | 3 | 4 | 18 | reject |
| G32 | Identity-aware GNN (root colouring) | S3 | 3 | 4 | 4 | 3 | 4 | 18 | reject |
| G33 | 1-WL-equivalent graphs with different triangle counts | Chen et al. 2002.04025 | 3 | 3 | 5 | 2 | 5 | 18 | dup; used as the RWSE example |
| G34 | BPR loss and PinSAGE hard negatives | S3 | 3 | 3 | 4 | 4 | 4 | 18 | reject |
| G35 | NGCF vs LightGCN vs MF | S3 | 3 | 3 | 4 | 4 | 4 | 18 | reject (with G16) |
| G36 | Code CN, Jaccard, Adamic-Adar, resource allocation | S5 sec. 2.2 | 4 | 3 | 5 | 5 | 5 | 22 | **add** gnn2-link-heuristics |
| G37 | Katz closed form, convergence, degree bias, LHN | S5 sec. 2.2 | 3 | 4 | 4 | 4 | 5 | 20 | folded into gnn2-link-heuristics |
| G38 | RatioCut/NCut as Rayleigh quotients | S5 sec. 2.3, S6 | 4 | 4 | 4 | 4 | 5 | 21 | folded into gnn2-spectral-bipartition |
| G39 | Code 2-way normalized spectral clustering | S6 | 4 | 4 | 5 | 4 | 5 | 22 | **add** gnn2-spectral-bipartition |
| G40 | Modularity and the Louvain move gain | S6 | 3 | 3 | 4 | 5 | 5 | 20 | not added (file cap; next pass) |
| G41 | NetMF: the matrix DeepWalk factorizes | S5 sec. 3.3 | 3 | 4 | 3 | 1 | 5 | 16 | dup gnn2-walk-skipgram |
| G42 | Pooling: sum/mean, set2set, DiffPool, TopK/SAG | S5 sec. 5.5 | 3 | 4 | 4 | 4 | 4 | 19 | not added (file cap) |
| G43 | Code one DiffPool and one TopK step | S7 | 2 | 3 | 4 | 4 | 4 | 17 | reject |
| G44 | VGAE: encoder heads, reparameterization, KL | S5 sec. 9.1, S7 | 3 | 4 | 4 | 3 | 4 | 18 | folded into gnn2-graph-ssl |
| G45 | Deep Graph Infomax: loss and corruption | S5 sec. 6.1, S7 | 4 | 4 | 4 | 5 | 4 | 21 | **add** gnn2-graph-ssl |
| G46 | GraphCL / GRACE views, augmentations, negatives | GraphCL 2010.13902 | 4 | 4 | 4 | 5 | 4 | 21 | merged into gnn2-graph-ssl |
| G47 | SGC: precompute S^K X, then logistic regression | S7 | 3 | 2 | 5 | 2 | 5 | 17 | dup gnn2-scalability |
| G48 | Homophily ratio; why GCN fails; H2GCN designs | H2GCN 2006.11468 | 4 | 4 | 4 | 5 | 4 | 21 | **add** gnn2-heterophily |
| G49 | EGNN layer and its E(n) equivariance | EGNN 2102.09844 | 4 | 4 | 4 | 5 | 4 | 21 | **add** gnn2-egnn-equivariance |
| G50 | TGN memory, messages, leakage | TGN 2006.10637 | 3 | 3 | 4 | 5 | 4 | 19 | not added (file cap; temporal graphs remain a gap) |
| G51 | Effective resistance, commute time, over-squashing | 0803.0929, 2302.06835 | 3 | 4 | 5 | 5 | 5 | 22 | **add** gnn2-commute-time-puzzle |
| G52 | Erdős-Rényi vs SBM vs preferential attachment | S5 ch. 8 | 2 | 2 | 4 | 4 | 5 | 17 | reject |
| G53 | When degree normalization hurts expressivity | S5 sec. 5.2 | 3 | 3 | 4 | 2 | 5 | 17 | dup gnn-wl-gin-expressivity |
| G54 | Random-walk structural encodings | LSPE 2110.07875, GPS 2205.12454 | 3 | 3 | 5 | 4 | 5 | 20 | **add** gnn2-rw-structural-enc |

Choosing among the 20-pointers at the file cap: G03 and G54 were preferred over G16 (LightGCN) and G40 (modularity) because they lift Algorithmic reasoning and Graph transformers from 1 item to the required 2.

## Removed items

| id | reason |
|---|---|
| gnn2-node2vec-pq | N = 2. Its content (return/in-out factors, BFS vs DFS, structural equivalence vs homophily, the p = q = 1 DeepWalk case, alias-table cost) was already in gnn2-node2vec-probs's answer. Only the Les Misérables example and the struc2vec caveat were unique, and both moved there. |
| gnn2-fanout-puzzle | N = 2. The same $B\prod s_\ell$ computation-tree count is worked in gnn2-neighbor-sampling's answer ($B = 1024$). Its $B = 512$ numbers (141,312 nodes, 140,800 edges, ~1.4M with a third hop) moved there. |
| gnn2-invent-basis-decomp | N = 2, R = 2. Basis and block-diagonal decomposition, with the parameter formula, are in gnn2-rgcn-layer's answer and exercised by its hidden test. The 40M vs 1.23M scale check and the CompGCN alternative moved there. |

## Merged items

| from | into | what moved |
|---|---|---|
| gnn2-node2vec-pq | gnn2-node2vec-probs | Les Misérables ($q = 0.5$ communities, $q = 2$ roles); the struc2vec caveat |
| gnn2-fanout-puzzle | gnn2-neighbor-sampling | the $B = 512$, fanouts (25, 10) count and the 3-hop blow-up |
| gnn2-invent-basis-decomp | gnn2-rgcn-layer | the 1,000-relation scale check and the CompGCN alternative |
| G06, G33, G37, G38, G44, G46 (web) | new items | struc2vec, 1-WL vs triangles (RWSE example), Katz/LHN, NCut relaxation, VGAE, GraphCL/GRACE |

## Added items (all in graphs_more.py)

| id | type | concept | source | score |
|---|---|---|---|---|
| gnn2-link-heuristics | code | Link prediction | https://www.cs.mcgill.ca/~wlh/grl_book/files/GRL_Book.pdf | 22 |
| gnn2-spectral-bipartition | code | Graph algorithms | https://courses.cs.washington.edu/courses/cse547/21sp/homeworks/hw3.pdf | 22 |
| gnn2-commute-time-puzzle | puzzle | Failure modes | https://arxiv.org/abs/2302.06835 | 22 |
| gnn2-heterophily | recall | Failure modes | https://arxiv.org/abs/2006.11468 | 21 |
| gnn2-graph-ssl | recall | Node embeddings | https://www.cs.mcgill.ca/~wlh/grl_book/files/GRL_Book.pdf | 21 |
| gnn2-egnn-equivariance | math | Message passing | https://arxiv.org/abs/2102.09844 | 21 |
| gnn2-rw-structural-enc | code | Graph transformers | https://arxiv.org/abs/2110.07875 | 20 |
| gnn2-invent-bfs-gnn | intuition | Algorithmic reasoning | https://web.stanford.edu/class/cs224w/homework/CS224W_Aut2627_HW1.pdf | 20 |

Every added item has a `source` field and at least one `links` chip to a public page: the book landing page, course PDFs, or arXiv abs pages.

graphs_more.py gained two module-level setup helpers, `_RAISES` and `_ADJ` (an adjacency builder). They are used only by the new items' test setups.

**Code-item tests.** Each new code item has 2 visible and 4-6 hidden tests. Expected values come from independent computations:
- gnn2-link-heuristics: set-based neighbour computations; Katz by a truncated power series (300 terms) against the closed-form inverse; both `ValueError` paths.
- gnn2-rw-structural-enc: brute-force enumeration of closed walks with transition probabilities (unweighted, weighted, isolated node); a permutation-equivariance test; the two-triangles vs $C_6$ example, which 1-WL cannot separate.
- gnn2-spectral-bipartition: brute-force minimum NCut over all bipartitions (barbell, path, planted blocks); the split from a non-symmetric `eig` of the random-walk matrix $D^{-1}A$ on a graph where normalized and unnormalized Laplacians disagree.

**Planted bugs (all caught):**

| item | planted bug | failing tests |
|---|---|---|
| gnn2-link-heuristics | Adamic-Adar uses $1/d$ (no log) | 1 of 8 |
| gnn2-link-heuristics | Jaccard denominator $\lvert N(u)\rvert + \lvert N(v)\rvert$ | 1 of 8 |
| gnn2-link-heuristics | Katz without the $\beta < 1/\lambda_{\max}$ check | 1 of 8 |
| gnn2-rw-structural-enc | walk counts $A^k$ instead of probabilities | 5 of 6 |
| gnn2-rw-structural-enc | off-by-one (includes $k = 0$) | 5 of 6 |
| gnn2-rw-structural-enc | no isolated-node guard (NaN) | 1 of 6 |
| gnn2-spectral-bipartition | trivial (smallest) eigenvector | 6 of 6 |
| gnn2-spectral-bipartition | RatioCut denominators $\lvert S\rvert$ | 4 of 6 |
| gnn2-spectral-bipartition | no canonical sign flip | 3 of 6 |
| gnn2-spectral-bipartition | unnormalized Laplacian | 1 of 6 |

Mutation testing caught one weak test set. The unnormalized-Laplacian mutation passed every symmetric example at first. A 7-node graph where the two relaxations split differently was found by search and added as a hidden test. Its expected labels come from a separate eigensolver on $D^{-1}A$.

Two "mutations" turned out not to be bugs. $\mathrm{diag}((D^{-1/2}AD^{-1/2})^k)$ equals $\mathrm{diag}((D^{-1}A)^k)$, and dropping the $D^{-1/2}$ rescale does not change signs. Both facts are now stated in the answers instead of being tested.

## Edited kept items

| id | change |
|---|---|
| gnn-oversmoothing, gnn-oversquashing | concept relabelled "Depth pathologies" -> "Failure modes" (ids unchanged) |
| gnn2-node2vec-probs | merge target (see above) |
| gnn2-neighbor-sampling | merge target |
| gnn2-rgcn-layer | merge target |

The kept items were fact-checked. That covered the spectrum of $\hat A$ in $(-1, 1]$ and $[0, 2]$ without self-loops, the PageRank rate $d$, the harmonic solution of label propagation, the KG relation-pattern table (against RotatE), the NetMF formula and the diamond-graph trace. No errors were found.

## Concepts that were missing (now filled)

- **Classical link-prediction heuristics and Katz** existed only as prose in gnn-link-prediction, and Link prediction had 1 item. Now covered by gnn2-link-heuristics.
- **Spectral clustering / normalized cut** (the classic graph-ML interview topic): the Fiedler vector was mentioned in a sentence only. Now covered by gnn2-spectral-bipartition.
- **Heterophily**: no item covered it. Now covered by gnn2-heterophily, which includes the 2023 benchmark-leakage caveat.
- **Self-supervised graph learning** (GAE/VGAE, DGI, GRACE, GraphCL) was absent. Now covered by gnn2-graph-ssl.
- **Geometric / E(n)-equivariant GNNs** (molecules, proteins) were absent. Now covered by gnn2-egnn-equivariance.
- **Structural encodings beyond LapPE**, and an expressivity bridge (RWSE separates graphs that 1-WL does not). Now covered by gnn2-rw-structural-enc.
- **Effective resistance and commute time** as the measure behind over-squashing. Now covered by gnn2-commute-time-puzzle.
- **Algorithmic alignment worked concretely** (BFS / Bellman-Ford aggregators and extrapolation). Now covered by gnn2-invent-bfs-gnn.
- **Still missing, deferred by the file cap**:
  - GNN recommenders (LightGCN, BPR, PinSAGE), score 20;
  - modularity and community detection, score 20;
  - temporal graphs (TGN/TGAT), score 19;
  - hierarchical pooling (DiffPool/TopK), score 19.

  A third graphs file, or a higher cap for this track, would let these in.

## Cross-track duplicates and ownership notes

- **dsa**: the dsa-b-* graph problems (BFS/DFS, Dijkstra, topological sort, union-find) are coding exercises. gnn2-invent-bfs-gnn is about GNN aggregator alignment with BFS and Bellman-Ford, not implementing them, so this is not a duplicate.
- **systems**: sys-hnsw-search (proximity-graph search), sys-two-tower-logq and sys-als-step (recsys) do not overlap any graph item. If LightGCN is added later, it should reference sys-als-step rather than repeat MF.
- **optimization**: opt-sinkhorn and opt-svt-matrix-completion are matrix-level relatives of graph topics (OT, low rank), with no duplication.
- **causal**: cau-d-separation and cau-pc-algorithm use graphs in the causal sense only.
- **vision**: contrastive SSL in vision is separate from gnn2-graph-ssl; the InfoNCE loss itself belongs to dl and is only referenced.

## Process notes

- The graph-domain research ran as a parallel sub-agent. That saved wall-clock time, but its candidates still had to be re-scored by hand: its "duplicates" flags were mostly right, and its "gap" flags over-counted (VGAE, SGC and P-GNN were partly covered).
- CS224W homeworks were the best source for well-posed, checkable questions. Hamilton's book was best for the classical layer (heuristics, spectral methods, SSL). Papers were needed for 2021-2023 material: heterophily benchmark leakage, EGNN, RWSE.
