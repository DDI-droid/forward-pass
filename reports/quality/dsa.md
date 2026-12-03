# Quality pass: `dsa` track

Files: `content_src/dsa_core.py` (ids `dsa-a-`) and `content_src/dsa_dp_graphs.py` (ids `dsa-b-`), judged as one set. Protocol: `QUALITY_PASS.md`. Run dates: 2026-12-02 to 2026-12-03. The run hit a usage limit after the drafts were finished and mutation-tested, then resumed for the merge, a second batch of two items, and this report.
Validation: `python tools/build.py content_src/dsa_core.py content_src/dsa_dp_graphs.py` reports **118 items, 118 code items checked, 0 errors, 0 warnings**.

## Summary

| | before | after | size limit |
|---|---|---|---|
| dsa_core.py | 49 | 66 | 39-66 |
| dsa_dp_graphs.py | 47 | 52 | 38-63 |
| total | 96 | 118 | |
| type | code 96 (100%) | code 118 (100%) | DSA is code-only by spec |

- 89 existing items kept with ids unchanged. 7 removed, every one by the N <= 2 duplicate gate; 2 of them were merged into their better twin's answer. 29 added (19 core, 10 graphs/DP), every one scoring at least 21/25.
- Relabels (ids unchanged): `dsa-a-lru-cache` moved to the new concept **Design**. `dsa-b-coin-change`, `dsa-b-coin-change-ii`, `dsa-b-partition-equal-subset-sum` and `dsa-b-knapsack-01` moved to the new concept **DP: knapsack**, from DP: 1-D and DP: 2-D, because **DP: 1-D** would otherwise have held 9 items.
- Two kept answers gained merged content; no factual errors were found in the kept items.

## Counts by concept (pattern coverage check: 3-8 per core pattern)

| concept | before | after | added | removed / moved |
|---|---|---|---|---|
| Arrays & hashing | 5 | 7 | dsa-a-first-missing-positive, dsa-a-majority-elements |  |
| Two pointers | 3 | 4 | dsa-a-next-permutation |  |
| Sliding window | 3 | 5 | dsa-a-char-replacement, dsa-a-k-distinct-subarrays |  |
| Stack | 4 | 6 | dsa-a-sum-subarray-minimums, dsa-a-basic-calculator |  |
| Binary search | 3 | 4 | dsa-a-search-range |  |
| Linked list | 4 | 4 | dsa-a-copy-random-list | dsa-a-lru-cache → Design |
| Trees | 8 | 7 | dsa-a-build-tree-pre-in | dsa-a-max-depth, dsa-a-invert-tree |
| Tries | 3 | 3 |  |  |
| Heaps | 3 | 3 |  |  |
| Intervals | 4 | 4 |  |  |
| Greedy | 3 | 5 | dsa-a-max-circular-subarray, dsa-a-valid-paren-wildcard |  |
| Bit manipulation | 3 | 3 |  |  |
| Math & matrix | 3 | 3 |  |  |
| Backtracking | 6 | 6 |  |  |
| Graphs: BFS/DFS | 7 | 7 | dsa-b-grid-obstacle-elimination | dsa-b-surrounded-regions |
| Graphs: topological sort | 3 | 4 | dsa-b-parallel-courses-iii, dsa-b-eventual-safe-states | dsa-b-course-schedule |
| Graphs: shortest paths | 4 | 5 | dsa-b-count-shortest-paths, dsa-b-zero-one-bfs-grid | dsa-b-path-minimum-effort |
| Graphs: union-find & MST | 4 | 4 | dsa-b-evaluate-division | dsa-b-number-of-provinces |
| DP: 1-D | 10 | 6 |  | dsa-b-climbing-stairs; coin-change, coin-change-ii, partition-equal-subset-sum → DP: knapsack |
| DP: 2-D | 8 | 7 |  | dsa-b-knapsack-01 → DP: knapsack |
| DP: intervals & advanced | 5 | 7 | dsa-b-partition-k-subsets, dsa-b-job-scheduling |  |
| Design | - | 3 | dsa-a-lfu-cache, dsa-a-randomized-set |  |
| Prefix sums & range queries | - | 3 | dsa-a-subarray-sum-k, dsa-a-shortest-subarray-at-least-k, dsa-a-count-smaller-after-self |  |
| String matching | - | 2 | dsa-a-kmp-search, dsa-a-longest-dup-substring |  |
| DP: knapsack | - | 4 |  |  |
| Graphs: advanced DFS | - | 2 | dsa-b-critical-connections, dsa-b-reconstruct-itinerary |  |

Every concept has at least 2 items, and every core pattern has 3-7. The two 2-item concepts (String matching, Graphs: advanced DFS) are specialist topics, not core patterns. Patterns named in the brief, and where they now live:
- **monotonic stack/queue**: dsa-a-daily-temperatures, dsa-a-largest-rectangle, dsa-a-sliding-window-max, dsa-a-sum-subarray-minimums (contribution counting), dsa-a-shortest-subarray-at-least-k (deque over prefix sums);
- **prefix sums + hashing**: dsa-a-subarray-sum-k (answer covers LC 525/974/523 and submatrix sums), dsa-a-product-except-self;
- **top-k / quickselect**: dsa-a-top-k-frequent, dsa-a-kth-largest (heap, quickselect, 3-way partition), dsa-a-majority-elements (heavy hitters);
- **Fenwick / segment tree**: dsa-a-count-smaller-after-self (BIT; the answer names the merge-sort and segment-tree alternatives);
- **KMP / rolling hash**: dsa-a-kmp-search, dsa-a-longest-dup-substring;
- **topological sort variants**: dsa-b-course-schedule-ii (order and cycle), dsa-b-alien-dictionary (graph from constraints), dsa-b-parallel-courses-iii (critical path), dsa-b-eventual-safe-states (reverse Kahn);
- **Dijkstra variants**: dsa-b-network-delay-time (plain), dsa-b-cheapest-flights-k-stops (hop limit), dsa-b-swim-in-rising-water (bottleneck), dsa-b-count-shortest-paths (counting), dsa-b-zero-one-bfs-grid (0-1 BFS), plus state-augmented BFS in dsa-b-grid-obstacle-elimination;
- **bitmask DP**: dsa-b-tsp-bitmask, dsa-b-partition-k-subsets;
- **LFU cache and design**: dsa-a-lru-cache, dsa-a-lfu-cache, dsa-a-randomized-set (plus dsa-a-min-stack, dsa-a-median-stream, dsa-a-trie, dsa-a-word-dictionary in their pattern concepts).

## Sources used

| # | source | what it gave |
|---|---|---|
| S1 | NeetCode 150, https://neetcode.io/practice (read from the mirrored table at https://github.com/envico801/Neetcode-150-and-Blind-75, which also marks the Blind 75) | 152 problems by category; coverage before/after below |
| S2 | Blind 75 (the `[Blind]` marks in S1) | 76 problems |
| S3 | Grind 169, https://www.techinterviewhandbook.org/grind75?mode=all&grouping=topics (page is client-rendered; read from the mirror gist https://gist.github.com/underscoDe/f129cc07dc4732cab0730f451451dea8) | 167 problems by topic |
| S4 | LeetCode company frequency, https://github.com/liquidslr/leetcode-company-wise-problems (Google, Meta, Amazon, Microsoft `5. All.csv`) | frequency ranks used for R, and the source of every gap candidate not on S1-S3. All 31 LeetCode slugs used in new links were verified against this data. |

List coverage (problems linked from the files). Before → after: NeetCode 150 85 → 86, Blind 75 49 → 48, Grind 169 67 → 73. Blind dips by one because the duplicate gate removed four Blind easy problems (Climbing Stairs, Course Schedule, Max Depth, Invert Tree) whose ideas live on in kept items. Three Blind problems were added: Longest Repeating Character Replacement, Construct Tree from Traversals, Maximum Subarray.

## Judge: existing items (R relevance, D depth, C clarity, N novelty, K correctness confidence)

R for coding items is anchored on S4 frequency and list membership. D asks whether implementing the item teaches a mechanism. C and K were scored on the same footing as prose items, per the pilot's calibration rule (two-line easy problems get C 5, but not D).

| id | R | D | C | N | K | total | decision |
|---|---|---|---|---|---|---|---|
| dsa-a-two-sum | 5 | 2 | 5 | 5 | 5 | 22 | keep |
| dsa-a-group-anagrams | 5 | 2 | 5 | 5 | 5 | 22 | keep |
| dsa-a-top-k-frequent | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-a-product-except-self | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| dsa-a-longest-consecutive | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| dsa-a-three-sum | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| dsa-a-container-water | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dsa-a-trapping-rain-water | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| dsa-a-longest-substring-no-repeat | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| dsa-a-min-window-substring | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| dsa-a-sliding-window-max | 5 | 4 | 5 | 5 | 5 | 24 | keep |
| dsa-a-valid-parentheses | 5 | 1 | 5 | 4 | 5 | 20 | keep |
| dsa-a-daily-temperatures | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dsa-a-largest-rectangle | 5 | 5 | 5 | 4 | 5 | 24 | keep |
| dsa-a-min-stack | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| dsa-a-search-rotated | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| dsa-a-koko-bananas | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| dsa-a-median-two-sorted | 4 | 5 | 4 | 5 | 5 | 23 | keep |
| dsa-a-reverse-list | 5 | 2 | 5 | 3 | 5 | 20 | keep |
| dsa-a-merge-k-lists | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-a-lru-cache | 5 | 4 | 5 | 5 | 5 | 24 | keep, relabelled to Design |
| dsa-a-cycle-start | 4 | 4 | 5 | 5 | 5 | 23 | keep |
| dsa-a-max-depth | 3 | 1 | 5 | 2 | 5 | 16 | **remove** (N<=2) |
| dsa-a-invert-tree | 3 | 1 | 5 | 2 | 5 | 16 | **remove** (N<=2) |
| dsa-a-level-order | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| dsa-a-validate-bst | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| dsa-a-lca | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| dsa-a-diameter | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dsa-a-max-path-sum | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| dsa-a-serialize-tree | 5 | 4 | 5 | 5 | 5 | 24 | keep |
| dsa-a-trie | 4 | 3 | 5 | 5 | 5 | 22 | keep |
| dsa-a-word-search-ii | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| dsa-a-word-dictionary | 4 | 3 | 5 | 3 | 5 | 20 | keep |
| dsa-a-kth-largest | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| dsa-a-median-stream | 5 | 4 | 5 | 5 | 5 | 24 | keep |
| dsa-a-task-scheduler | 4 | 4 | 5 | 4 | 4 | 21 | keep |
| dsa-a-merge-intervals | 5 | 2 | 5 | 5 | 5 | 22 | keep |
| dsa-a-insert-interval | 4 | 2 | 5 | 3 | 5 | 19 | keep |
| dsa-a-non-overlapping | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dsa-a-meeting-rooms-ii | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-a-jump-game | 4 | 2 | 5 | 3 | 5 | 19 | keep |
| dsa-a-jump-game-ii | 4 | 3 | 5 | 3 | 5 | 20 | keep |
| dsa-a-gas-station | 4 | 4 | 5 | 5 | 5 | 23 | keep |
| dsa-a-single-number | 4 | 1 | 5 | 3 | 5 | 18 | keep |
| dsa-a-counting-bits | 3 | 2 | 5 | 3 | 5 | 18 | keep |
| dsa-a-single-number-ii | 3 | 4 | 5 | 4 | 5 | 21 | keep |
| dsa-a-rotate-image | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| dsa-a-spiral-matrix | 4 | 2 | 5 | 4 | 5 | 20 | keep |
| dsa-a-pow | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dsa-b-subsets | 5 | 2 | 5 | 5 | 5 | 22 | keep |
| dsa-b-permutations-unique | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dsa-b-combination-sum | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-b-n-queens-count | 4 | 4 | 5 | 5 | 5 | 23 | keep |
| dsa-b-word-search | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-b-palindrome-partitioning | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dsa-b-number-of-islands | 5 | 2 | 5 | 5 | 5 | 22 | keep |
| dsa-b-rotting-oranges | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-b-pacific-atlantic | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dsa-b-surrounded-regions | 4 | 3 | 5 | 2 | 5 | 19 | **remove** (N<=2) |
| dsa-b-word-ladder | 5 | 4 | 5 | 5 | 5 | 24 | keep |
| dsa-b-clone-graph | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-b-is-bipartite | 4 | 3 | 5 | 5 | 5 | 22 | keep |
| dsa-b-course-schedule | 5 | 3 | 5 | 1 | 5 | 19 | **remove** (N<=2, merged) |
| dsa-b-course-schedule-ii | 5 | 3 | 5 | 4 | 5 | 22 | keep (merge target) |
| dsa-b-alien-dictionary | 5 | 4 | 5 | 5 | 4 | 23 | keep |
| dsa-b-network-delay-time | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-b-cheapest-flights-k-stops | 5 | 4 | 5 | 5 | 5 | 24 | keep |
| dsa-b-path-minimum-effort | 4 | 4 | 5 | 2 | 5 | 20 | **remove** (N<=2, merged) |
| dsa-b-swim-in-rising-water | 4 | 4 | 5 | 4 | 5 | 22 | keep (merge target) |
| dsa-b-redundant-connection | 4 | 3 | 5 | 4 | 5 | 21 | keep |
| dsa-b-number-of-provinces | 4 | 2 | 5 | 2 | 5 | 18 | **remove** (N<=2) |
| dsa-b-min-cost-connect-points | 4 | 3 | 5 | 5 | 5 | 22 | keep |
| dsa-b-accounts-merge | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-b-climbing-stairs | 4 | 1 | 5 | 2 | 5 | 17 | **remove** (N<=2) |
| dsa-b-house-robber | 5 | 2 | 5 | 4 | 5 | 21 | keep |
| dsa-b-house-robber-ii | 4 | 2 | 5 | 3 | 5 | 19 | keep |
| dsa-b-coin-change | 5 | 3 | 5 | 5 | 5 | 23 | keep, relabelled to DP: knapsack |
| dsa-b-coin-change-ii | 4 | 3 | 5 | 4 | 5 | 21 | keep, relabelled to DP: knapsack |
| dsa-b-longest-increasing-subsequence | 5 | 4 | 5 | 5 | 5 | 24 | keep |
| dsa-b-word-break | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-b-decode-ways | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-b-partition-equal-subset-sum | 5 | 3 | 5 | 3 | 5 | 21 | keep, relabelled to DP: knapsack |
| dsa-b-maximum-product-subarray | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-b-longest-palindromic-substring | 5 | 3 | 5 | 4 | 5 | 22 | keep |
| dsa-b-unique-paths | 4 | 2 | 5 | 3 | 5 | 19 | keep |
| dsa-b-longest-common-subsequence | 5 | 3 | 5 | 5 | 5 | 23 | keep |
| dsa-b-edit-distance | 5 | 4 | 5 | 4 | 5 | 23 | keep |
| dsa-b-knapsack-01 | 4 | 3 | 5 | 3 | 5 | 20 | keep, relabelled to DP: knapsack |
| dsa-b-interleaving-string | 3 | 3 | 5 | 3 | 5 | 19 | keep |
| dsa-b-distinct-subsequences | 3 | 4 | 5 | 3 | 5 | 20 | keep |
| dsa-b-regex-matching | 4 | 5 | 4 | 4 | 5 | 22 | keep |
| dsa-b-burst-balloons | 4 | 5 | 5 | 4 | 5 | 23 | keep |
| dsa-b-min-cost-cut-stick | 3 | 4 | 5 | 3 | 5 | 20 | keep |
| dsa-b-longest-increasing-path-matrix | 4 | 4 | 5 | 4 | 5 | 22 | keep |
| dsa-b-stock-cooldown | 4 | 4 | 5 | 5 | 5 | 23 | keep |
| dsa-b-tsp-bitmask | 3 | 5 | 5 | 5 | 5 | 23 | keep |

Near-duplicate pairs kept on purpose, each with a distinct teaching point:
- jump-game / jump-game-ii: reachability prefix vs BFS layers.
- coin-change / coin-change-ii: min vs count, and loop order.
- knapsack-01 / partition-equal-subset-sum: value max and 'at most vs exactly' vs boolean bitset.
- burst-balloons / min-cost-cut-stick: last-burst inversion vs sorted cut endpoints.
- single-number / single-number-ii: XOR vs mod-3 bit counting.
- house-robber / house-robber-ii: circular split.

## Judge: web candidates (152 rows covering about 176 problems; 29 added)

Lists: N = NeetCode 150, B = Blind 75, G = Grind 169, F = S4 frequency data only. Rows grouping several easy problems share one score. "dup" means N <= 2 against a kept item, rejected by the gate regardless of total.

| candidate | lists | R | D | C | N | K | total | verdict |
|---|---|---|---|---|---|---|---|---|
| Contains Duplicate (217) | N B G | 4 | 1 | 5 | 2 | 5 | 17 | reject: set membership, covered by two-sum |
| Valid Anagram (242) | N B G | 4 | 1 | 5 | 1 | 5 | 16 | dup dsa-a-group-anagrams |
| Encode and Decode Strings (271) | N B G | 3 | 2 | 5 | 3 | 5 | 18 | reject: length-prefix framing; delimiting covered by dsa-a-serialize-tree |
| Valid Sudoku (36) | N G | 3 | 2 | 5 | 3 | 5 | 18 | reject: bookkeeping only |
| Majority Element (169) | G F | 5 | 2 | 5 | 4 | 5 | 21 | merged into dsa-a-majority-elements (its k = 2 case) |
| Majority Element II (229) | F | 4 | 4 | 5 | 4 | 5 | 22 | **add** dsa-a-majority-elements |
| First Missing Positive (41) | G F | 4 | 4 | 5 | 5 | 5 | 23 | **add** dsa-a-first-missing-positive |
| Valid Palindrome (125) | N B G | 4 | 1 | 5 | 2 | 5 | 17 | reject: trivial two pointers |
| Two Sum II, sorted (167) | N | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-a-three-sum inner loop |
| 3Sum Closest (16) | G | 4 | 2 | 5 | 1 | 5 | 17 | dup dsa-a-three-sum |
| Move Zeroes (283) | G | 4 | 1 | 5 | 2 | 5 | 17 | reject: trivial |
| Squares of a Sorted Array (977) | G | 3 | 1 | 5 | 2 | 5 | 16 | reject: trivial |
| Sort Colors (75) | G F | 4 | 3 | 5 | 3 | 5 | 20 | reject: Dutch-flag partition already in dsa-a-kth-largest's quickselect pitfall |
| Rotate Array (189) | G | 3 | 2 | 5 | 3 | 5 | 18 | reject |
| Next Permutation (31) | G F | 5 | 4 | 5 | 5 | 5 | 24 | **add** dsa-a-next-permutation |
| Set Matrix Zeroes (73) | N B G | 4 | 3 | 5 | 3 | 5 | 20 | reject: in-place marker trick, as in dsa-a-first-missing-positive |
| Product / prefix: Range Sum Query 2D (304) | F | 3 | 2 | 5 | 3 | 5 | 18 | reject: folded into dsa-a-subarray-sum-k answer (submatrix sums) |
| Subarray Sum Equals K (560) | G F | 5 | 4 | 5 | 5 | 5 | 24 | **add** dsa-a-subarray-sum-k |
| Contiguous Array (525) | G | 4 | 3 | 5 | 2 | 5 | 19 | merged into dsa-a-subarray-sum-k answer |
| Continuous Subarray Sum (523) / Subarray Sums Divisible by K (974) | F | 4 | 3 | 5 | 2 | 5 | 19 | merged into dsa-a-subarray-sum-k answer |
| Path Sum III (437) | G | 4 | 3 | 5 | 3 | 5 | 20 | reject: dsa-a-subarray-sum-k pattern on a root-to-node path |
| Shortest Subarray with Sum at Least K (862) | F | 4 | 5 | 5 | 5 | 5 | 24 | **add** dsa-a-shortest-subarray-at-least-k |
| Count of Smaller Numbers After Self (315) | F | 4 | 5 | 5 | 5 | 5 | 24 | **add** dsa-a-count-smaller-after-self |
| Reverse Pairs (493) | F | 3 | 4 | 5 | 2 | 5 | 19 | dup: merge-sort counting named in dsa-a-count-smaller-after-self |
| Range Sum Query Mutable (307, segment tree) | F | 3 | 3 | 5 | 3 | 5 | 19 | reject: Fenwick item covers point update + prefix query; segment tree named in its answer |
| Evaluate Reverse Polish Notation (150) | N G | 4 | 2 | 5 | 2 | 5 | 18 | merged into dsa-a-basic-calculator answer |
| Basic Calculator (224) + Basic Calculator II (227) | G | 5 | 4 | 5 | 5 | 5 | 24 | **add** dsa-a-basic-calculator (one item covering both) |
| Decode String (394) | G | 4 | 3 | 5 | 3 | 5 | 20 | reject: nested parsing covered by dsa-a-basic-calculator |
| Generate Parentheses (22) | N G | 5 | 2 | 5 | 3 | 5 | 20 | reject: pruned include/exclude recursion; backtracking already has 6 items |
| Car Fleet (853) | N | 3 | 3 | 5 | 3 | 4 | 18 | reject |
| Sum of Subarray Minimums (907) | F | 4 | 5 | 5 | 4 | 5 | 23 | **add** dsa-a-sum-subarray-minimums |
| Remove K Digits (402) | F | 4 | 4 | 5 | 3 | 5 | 21 | reject: monotonic stack already used by 3 items + the deque; lexicographic twist only |
| Next Greater Element II (503) | F | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-a-daily-temperatures |
| Online Stock Span (901) | F | 3 | 2 | 5 | 2 | 5 | 17 | dup dsa-a-daily-temperatures |
| Maximal Rectangle (85) | F | 4 | 4 | 5 | 2 | 5 | 20 | dup: one dsa-a-largest-rectangle per row |
| Longest Valid Parentheses (32) | G | 4 | 4 | 5 | 3 | 5 | 21 | reject: index stack with sentinel, as in dsa-a-largest-rectangle |
| Asteroid Collision (735) | G | 4 | 2 | 5 | 3 | 5 | 19 | reject: stack simulation |
| Implement Queue using Stacks (232) | G | 3 | 2 | 5 | 3 | 5 | 18 | reject: easy; amortized argument appears in stack/deque answers |
| Backspace String Compare (844) | G | 3 | 2 | 5 | 2 | 5 | 17 | reject |
| Maximum Frequency Stack (895) | G | 3 | 4 | 5 | 3 | 5 | 20 | reject: per-frequency buckets covered by dsa-a-lfu-cache |
| 132 Pattern (456) | F | 3 | 4 | 5 | 3 | 4 | 19 | reject |
| Remove Duplicate Letters (316) | F | 3 | 4 | 5 | 2 | 5 | 19 | dup of the remove-k-digits monotonic greedy |
| Best Time to Buy and Sell Stock (121) | N B G | 5 | 1 | 5 | 3 | 5 | 19 | reject: running minimum (D = 1); Kadane item and dsa-b-stock-cooldown cover the family |
| Longest Repeating Character Replacement (424) | N B G | 5 | 4 | 5 | 4 | 5 | 23 | **add** dsa-a-char-replacement |
| Permutation in String (567) / Find All Anagrams (438) | N G | 4 | 2 | 5 | 3 | 5 | 19 | reject: fixed window of counts, covered by dsa-a-min-window-substring |
| Subarrays with K Different Integers (992) | F | 4 | 5 | 5 | 5 | 5 | 24 | **add** dsa-a-k-distinct-subarrays |
| Max Consecutive Ones III (1004) | F | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-a-char-replacement |
| Minimum Size Subarray Sum (209) | F | 4 | 2 | 5 | 2 | 5 | 18 | dup (positive-only window; general case is dsa-a-shortest-subarray-at-least-k) |
| Binary Search (704) / First Bad Version (278) | N G | 4 | 1 | 5 | 2 | 5 | 17 | dup dsa-a-search-range (lower bound) |
| Search a 2D Matrix (74) | N G | 4 | 2 | 5 | 2 | 5 | 18 | dup: index mapping onto 1-D search |
| Find Minimum in Rotated Sorted Array (153) | N B G | 4 | 3 | 5 | 2 | 5 | 19 | dup dsa-a-search-rotated (pivot search in its answer) |
| Time Based Key-Value Store (981) | N G | 4 | 3 | 5 | 3 | 5 | 20 | reject: dict + bisect, both covered (dsa-a-search-range) |
| Find First and Last Position (34) | F | 4 | 3 | 5 | 4 | 5 | 21 | **add** dsa-a-search-range |
| Find Peak Element (162) | F | 4 | 3 | 5 | 3 | 5 | 20 | reject: predicate binary search, covered by dsa-a-search-range + dsa-a-koko-bananas |
| Split Array Largest Sum (410) | F | 4 | 4 | 5 | 3 | 5 | 21 | reject: binary search on the answer = dsa-a-koko-bananas |
| Find K Closest Elements (658) | G | 4 | 3 | 5 | 3 | 5 | 20 | reject: binary search on window start |
| Merge Two Sorted Lists (21) | N B G | 4 | 1 | 5 | 2 | 5 | 17 | dup dsa-a-merge-k-lists |
| Reorder List (143) | N B G | 4 | 3 | 5 | 3 | 5 | 20 | reject: middle + reverse + merge, each covered |
| Remove Nth Node From End (19) | N B G | 4 | 2 | 5 | 3 | 5 | 19 | reject: gap pointers, low depth |
| Copy List with Random Pointer (138) | N | 5 | 4 | 5 | 5 | 5 | 24 | **add** dsa-a-copy-random-list |
| Add Two Numbers (2) | N G | 5 | 2 | 5 | 3 | 5 | 20 | reject: digit carry; very frequent but D = 2 |
| Linked List Cycle (141) | N B G | 4 | 1 | 5 | 1 | 5 | 16 | dup dsa-a-cycle-start |
| Find the Duplicate Number (287) | N G | 4 | 4 | 5 | 3 | 5 | 21 | reject: same Floyd argument as dsa-a-cycle-start |
| Reverse Nodes in k-Group (25) | N G | 4 | 4 | 5 | 3 | 5 | 21 | reject: named in dsa-a-reverse-list answer; pointer reversal covered |
| Middle of the List (876) / Palindrome List (234) / Swap Pairs (24) / Odd Even List (328) | G | 3 | 2 | 5 | 2 | 5 | 17 | reject: easy pointer drills |
| Sort List (148) | G | 4 | 3 | 5 | 3 | 5 | 20 | reject: merge step covered by dsa-a-merge-k-lists |
| LFU Cache (460) | F | 4 | 5 | 5 | 4 | 5 | 23 | **add** dsa-a-lfu-cache |
| Insert Delete GetRandom O(1) (380) | G | 5 | 3 | 5 | 5 | 5 | 23 | **add** dsa-a-randomized-set |
| Design Twitter (355) | N | 3 | 3 | 4 | 3 | 4 | 17 | reject: k-way merge of feeds = dsa-a-merge-k-lists |
| Design Hit Counter (362) | G | 3 | 2 | 4 | 3 | 5 | 17 | reject: timestamp window; rate limiting owned by systems (sys-token-bucket) |
| Design In-Memory File System (588) | G | 3 | 2 | 4 | 3 | 4 | 16 | reject: trie bookkeeping |
| Balanced Binary Tree (110) | N G | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-a-diameter (height recursion) |
| Same Tree (100) / Symmetric Tree (101) | N B G | 3 | 1 | 5 | 2 | 5 | 16 | reject: trivial recursion |
| Subtree of Another Tree (572) | N B G | 4 | 2 | 5 | 3 | 5 | 19 | reject |
| LCA of a BST (235) | N B G | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-a-lca |
| Binary Tree Right Side View (199) / Zigzag (103) | N G | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-a-level-order (variants named in its answer) |
| Count Good Nodes (1448) | N | 3 | 2 | 5 | 2 | 5 | 17 | reject |
| Kth Smallest in a BST (230) | N B G | 4 | 2 | 5 | 3 | 5 | 19 | reject: inorder walk, as in dsa-a-validate-bst |
| Construct Tree from Preorder + Inorder (105) | N B G | 5 | 4 | 5 | 5 | 5 | 24 | **add** dsa-a-build-tree-pre-in |
| Serialize and Deserialize BST (449) | N | 3 | 3 | 5 | 2 | 5 | 18 | dup dsa-a-serialize-tree |
| Path Sum II (113) | G | 4 | 2 | 5 | 3 | 5 | 19 | reject |
| Maximum Width of Binary Tree (662) | G | 3 | 3 | 5 | 3 | 4 | 18 | reject |
| All Nodes Distance K (863) | G | 4 | 3 | 5 | 3 | 5 | 20 | reject: parent map + BFS, both covered |
| Convert Sorted Array to BST (108) / Inorder Successor (285) | G | 3 | 1 | 5 | 2 | 5 | 16 | reject |
| Longest Common Prefix (14) | G | 4 | 1 | 5 | 2 | 5 | 17 | reject: covered by dsa-a-trie |
| Palindrome Pairs (336) | G | 3 | 4 | 4 | 3 | 4 | 18 | reject |
| Kth Largest in a Stream (703) / Last Stone Weight (1046) | N | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-a-kth-largest (size-k heap) |
| K Closest Points to Origin (973) | N G | 5 | 2 | 5 | 2 | 5 | 19 | dup dsa-a-kth-largest (heap / quickselect) |
| Top K Frequent Words (692) | G | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-a-top-k-frequent |
| Smallest Range Covering K Lists (632) | G | 4 | 4 | 5 | 3 | 5 | 21 | reject: k-way merge frontier of dsa-a-merge-k-lists |
| Find K Pairs with Smallest Sums (373) | F | 3 | 4 | 5 | 3 | 5 | 20 | reject: lazy heap frontier, as above |
| IPO (502) | F | 3 | 4 | 5 | 3 | 5 | 20 | reject: two-heap greedy (dsa-a-median-stream, dsa-a-task-scheduler) |
| Reorganize String (767) | F | 4 | 3 | 5 | 2 | 5 | 19 | dup dsa-a-task-scheduler |
| Meeting Rooms (252) | N B G | 3 | 1 | 5 | 1 | 5 | 15 | dup dsa-a-meeting-rooms-ii |
| Employee Free Time (759) | G | 3 | 3 | 5 | 2 | 5 | 18 | dup dsa-a-merge-intervals |
| Minimum Interval to Include Each Query (1851) | N | 3 | 4 | 5 | 4 | 5 | 21 | not added: core file at its 66-item cap; lowest-frequency gap candidate (offline queries) |
| Maximum Subarray (53) | N B G | 5 | 3 | 5 | 5 | 5 | 23 | **add** as dsa-a-max-circular-subarray (Kadane, circular) |
| Hand of Straights (846) | N | 3 | 3 | 5 | 3 | 5 | 19 | reject |
| Merge Triplets (1899) | N | 2 | 2 | 5 | 3 | 5 | 17 | reject |
| Partition Labels (763) | N | 4 | 2 | 5 | 3 | 5 | 19 | reject: interval merging in disguise |
| Valid Parenthesis String (678) | N | 4 | 4 | 5 | 4 | 5 | 22 | **add** dsa-a-valid-paren-wildcard |
| Candy (135) | F | 3 | 4 | 5 | 3 | 5 | 20 | reject: two-pass constraints, as in dsa-a-trapping-rain-water |
| Number of 1 Bits (191) / Reverse Bits (190) / Missing Number (268) | N B G | 3 | 1 | 5 | 2 | 5 | 16 | reject: one-liners covered in bit items' answers |
| Sum of Two Integers (371) | N B | 3 | 3 | 4 | 4 | 4 | 18 | reject: Python masking is the whole difficulty |
| Reverse Integer (7) / Plus One (66) / Happy Number (202) / Add Binary (67) / Roman to Integer (13) / Palindrome Number (9) | N G | 2 | 1 | 5 | 2 | 5 | 15 | reject: trivial |
| Multiply Strings (43) | N | 3 | 3 | 5 | 3 | 5 | 19 | reject: low relevance |
| Detect Squares (2013) | N | 2 | 3 | 4 | 4 | 4 | 17 | reject |
| String to Integer (8) / Largest Number (179) | G | 3 | 3 | 5 | 3 | 4 | 18 | reject: parsing / comparator trivia |
| Random Pick with Weight (528) | G | 4 | 3 | 5 | 1 | 5 | 18 | xtrack: inverse-CDF sampling owned by probability (prob-categorical-inverse-cdf) |
| Find the Index of the First Occurrence (28) via KMP | F | 3 | 4 | 5 | 5 | 5 | 22 | **add** dsa-a-kmp-search |
| Shortest Palindrome (214) | F | 3 | 4 | 5 | 3 | 5 | 20 | merged into dsa-a-kmp-search answer |
| Longest Duplicate Substring (1044) | F | 3 | 5 | 5 | 5 | 4 | 22 | **add** dsa-a-longest-dup-substring |
| Repeated DNA Sequences (187) | F | 3 | 2 | 5 | 2 | 5 | 17 | dup rolling hash |
| Permutations (46) | N G | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-b-permutations-unique |
| Subsets II (90) / Combination Sum II (40) | N | 4 | 3 | 5 | 2 | 5 | 19 | dup: dedup rule of dsa-b-permutations-unique |
| Letter Combinations of a Phone Number (17) | N G | 4 | 1 | 5 | 2 | 5 | 17 | reject |
| N-Queens (51) | N G | 4 | 4 | 5 | 2 | 5 | 20 | dup dsa-b-n-queens-count |
| Sudoku Solver (37) | G | 4 | 4 | 5 | 3 | 4 | 20 | reject: bitmask constraint backtracking, as in dsa-b-n-queens-count |
| Max Area of Island (695) / Flood Fill (733) | N G | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-b-number-of-islands |
| Walls and Gates (286) / 01 Matrix (542) | N G | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-b-rotting-oranges (multi-source BFS) |
| Graph Valid Tree (261) | N B G | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-b-redundant-connection |
| Number of Connected Components (323) | N B G | 4 | 2 | 5 | 2 | 5 | 18 | dup (same as the removed dsa-b-number-of-provinces) |
| Making a Large Island (827) | F | 4 | 3 | 5 | 3 | 5 | 20 | reject: component labelling, as in islands |
| Number of Islands II (305) | F | 3 | 4 | 5 | 3 | 5 | 20 | reject: online union-find named in dsa-b-number-of-islands |
| Minimum Height Trees (310) | G | 3 | 4 | 5 | 3 | 4 | 19 | reject: leaf trimming = Kahn on an undirected tree |
| Shortest Path to Get Food (1730) / Minimum Knight Moves (1197) | G | 3 | 2 | 5 | 2 | 5 | 17 | dup plain grid BFS |
| Bus Routes (815) | G | 4 | 4 | 5 | 3 | 5 | 21 | reject: implicit-graph BFS, as in dsa-b-word-ladder |
| Parallel Courses III (2050) | F | 3 | 4 | 5 | 5 | 5 | 22 | **add** dsa-b-parallel-courses-iii |
| Find Eventual Safe States (802) | F | 4 | 3 | 5 | 4 | 5 | 21 | **add** dsa-b-eventual-safe-states |
| Number of Ways to Arrive at Destination (1976) | F | 4 | 4 | 5 | 5 | 5 | 23 | **add** dsa-b-count-shortest-paths |
| Min Cost to Make a Valid Path in a Grid (1368, 0-1 BFS) | F | 3 | 4 | 5 | 5 | 5 | 22 | **add** dsa-b-zero-one-bfs-grid |
| Minimum Obstacle Removal (2290) | F | 3 | 3 | 5 | 2 | 5 | 18 | dup 0-1 BFS |
| Path with Maximum Probability (1514) | F | 3 | 3 | 5 | 2 | 5 | 18 | dup Dijkstra |
| Find the City (1334, Floyd-Warshall) | F | 3 | 3 | 5 | 3 | 5 | 19 | reject: Floyd named as baseline in dsa-b-network-delay-time |
| Shortest Path with Obstacles Elimination (1293) | F | 4 | 4 | 5 | 5 | 5 | 23 | **add** dsa-b-grid-obstacle-elimination |
| Shortest Path Visiting All Nodes (847) | F | 3 | 4 | 5 | 3 | 5 | 20 | reject: (node, mask) state = TSP state + state BFS |
| Critical Connections in a Network (1192) | F | 3 | 5 | 5 | 5 | 5 | 23 | **add** dsa-b-critical-connections |
| Reconstruct Itinerary (332) | N | 3 | 4 | 5 | 5 | 4 | 21 | **add** dsa-b-reconstruct-itinerary |
| Evaluate Division (399) | F | 4 | 4 | 5 | 5 | 5 | 23 | **add** dsa-b-evaluate-division |
| Trapping Rain Water II (407) | F | 3 | 5 | 4 | 3 | 4 | 19 | reject: heap boundary growth, as in dsa-b-swim-in-rising-water |
| Min Cost Climbing Stairs (746) | N | 3 | 1 | 5 | 2 | 5 | 16 | reject |
| Palindromic Substrings (647) | N B | 4 | 2 | 5 | 2 | 5 | 18 | dup dsa-b-longest-palindromic-substring |
| Longest Palindromic Subsequence (516) | F | 4 | 3 | 5 | 2 | 5 | 19 | dup: LCS of s and reverse(s) |
| Target Sum (494) | N | 4 | 3 | 5 | 2 | 5 | 19 | dup: subset-sum counting (knapsack items) |
| Combination Sum IV (377) | G | 3 | 2 | 5 | 2 | 5 | 17 | dup: loop-order swap explained in dsa-b-coin-change-ii |
| Maximal Square (221) | G | 4 | 3 | 5 | 3 | 5 | 20 | reject: 2-D DP already has 7 items |
| Word Break II (140) | F | 4 | 3 | 5 | 2 | 5 | 19 | dup dsa-b-word-break + backtracking |
| Wildcard Matching (44) | F | 4 | 4 | 5 | 2 | 5 | 20 | dup dsa-b-regex-matching |
| Best Time to Buy and Sell Stock III/IV (123, 188) | F | 4 | 4 | 5 | 3 | 5 | 21 | reject: state machine of dsa-b-stock-cooldown with a transaction index |
| Russian Doll Envelopes (354) | F | 4 | 4 | 5 | 3 | 5 | 21 | reject: LIS after a sort with tie-break |
| Maximum Profit in Job Scheduling (1235) | G F | 5 | 4 | 5 | 5 | 5 | 24 | **add** dsa-b-job-scheduling |
| Partition to K Equal Sum Subsets (698) | F | 4 | 4 | 5 | 4 | 5 | 22 | **add** dsa-b-partition-k-subsets |

Candidates scoring 19-21 with N = 3 were not added: their pattern already has a kept or new item, so they fill no gap. That rule is the main brake against padding in a track whose lists overlap heavily. One candidate scored 21 with N = 4 and still was not added: Minimum Interval to Include Each Query. The core file reached its 66-item cap with the two higher-scoring round-2 items, and this one is the lowest-frequency gap candidate (S4 rank ~1280).

## Removed items

| id | score | reason |
|---|---|---|
| dsa-a-max-depth | 16 | D 1; its height recursion is the core of dsa-a-diameter and dsa-a-max-path-sum (N = 2). |
| dsa-a-invert-tree | 16 | D 1; any tree recursion covers it, and serialize/diameter exercise the same traversal (N = 2). |
| dsa-b-surrounded-regions | 19 | N = 2: border-seeded flood fill, the same insight as dsa-b-pacific-atlantic. |
| dsa-b-course-schedule | 19 | N = 1: dsa-b-course-schedule-ii returns [] on a cycle, so it already decides cycle existence (the same 2000-chain test lives there). Merged. |
| dsa-b-path-minimum-effort | 20 | N = 2: same bottleneck Dijkstra as dsa-b-swim-in-rising-water (edge- vs node-weighted). Merged. |
| dsa-b-number-of-provinces | 18 | N = 2: connected components, covered by number-of-islands (DFS) and redundant-connection (union-find). |
| dsa-b-climbing-stairs | 17 | D 1; the two-term recurrence is house-robber's and decode-ways' (N = 2). The matrix-power remark is minor. |

The removed helper `_mirror_vals` (used only by the invert-tree tests) was deleted from dsa_core.py; no other helper became unused.

## Merged items

| from | into | what moved |
|---|---|---|
| dsa-b-course-schedule | dsa-b-course-schedule-ii | its pitfall: a two-state visited flag reports a diamond as a cycle, so use three colours; plus a note that Course Schedule I is the same algorithm with a boolean answer |
| dsa-b-path-minimum-effort | dsa-b-swim-in-rising-water | an 'edge-weighted twin' paragraph: Dijkstra keyed by `max(e, abs(dh))`, and the MST minimax property (Kruskal until the corners connect) |
| web: Contiguous Array, Subarray Sums Divisible by K, Continuous Subarray Sum, submatrix sums | dsa-a-subarray-sum-k | the 'Same pattern' paragraph |
| web: Evaluate RPN, Decode String | dsa-a-basic-calculator | stack / shunting-yard alternatives in the answer |
| web: Shortest Palindrome, period via prefix function | dsa-a-kmp-search | 'Uses' paragraph |
| web: Majority Element (169) | dsa-a-majority-elements | the $k = 2$ case and Misra-Gries generalisation |
| web: Maximum Subarray (53) | dsa-a-max-circular-subarray | plain Kadane is the first half of the answer |

## Added items

| id | difficulty | concept | source | score |
|---|---|---|---|---|
| dsa-a-subarray-sum-k | medium | Prefix sums & range queries | S3 Grind 169 | 24 |
| dsa-a-shortest-subarray-at-least-k | hard | Prefix sums & range queries | S4 frequency | 24 |
| dsa-a-count-smaller-after-self | hard | Prefix sums & range queries | S4 frequency | 24 |
| dsa-a-sum-subarray-minimums | medium | Stack | S4 frequency | 23 |
| dsa-a-basic-calculator | hard | Stack | S3 Grind 169 | 24 |
| dsa-a-char-replacement | medium | Sliding window | S1 NeetCode 150 | 23 |
| dsa-a-k-distinct-subarrays | hard | Sliding window | S4 frequency | 24 |
| dsa-a-search-range | medium | Binary search | S4 frequency | 21 |
| dsa-a-copy-random-list | medium | Linked list | S1 NeetCode 150 | 24 |
| dsa-a-lfu-cache | hard | Design | S4 frequency | 23 |
| dsa-a-randomized-set | medium | Design | S3 Grind 169 | 23 |
| dsa-a-build-tree-pre-in | medium | Trees | S1 NeetCode 150 | 24 |
| dsa-a-next-permutation | medium | Two pointers | S3 Grind 169 | 24 |
| dsa-a-first-missing-positive | hard | Arrays & hashing | S3 Grind 169 | 23 |
| dsa-a-max-circular-subarray | medium | Greedy | S1 NeetCode 150 | 23 |
| dsa-a-kmp-search | medium | String matching | S4 frequency | 22 |
| dsa-a-longest-dup-substring | hard | String matching | S4 frequency | 22 |
| dsa-a-majority-elements | medium | Arrays & hashing | S4 frequency | 22 |
| dsa-a-valid-paren-wildcard | medium | Greedy | S1 NeetCode 150 | 22 |
| dsa-b-parallel-courses-iii | hard | Graphs: topological sort | S4 frequency | 22 |
| dsa-b-eventual-safe-states | medium | Graphs: topological sort | S4 frequency | 21 |
| dsa-b-count-shortest-paths | medium | Graphs: shortest paths | S4 frequency | 23 |
| dsa-b-zero-one-bfs-grid | hard | Graphs: shortest paths | S4 frequency | 22 |
| dsa-b-grid-obstacle-elimination | hard | Graphs: BFS/DFS | S4 frequency | 23 |
| dsa-b-critical-connections | hard | Graphs: advanced DFS | S4 frequency | 23 |
| dsa-b-reconstruct-itinerary | hard | Graphs: advanced DFS | S1 NeetCode 150 | 21 |
| dsa-b-evaluate-division | medium | Graphs: union-find & MST | S4 frequency | 23 |
| dsa-b-partition-k-subsets | hard | DP: intervals & advanced | S4 frequency | 22 |
| dsa-b-job-scheduling | hard | DP: intervals & advanced | S3 Grind 169 | 24 |

Each added item has a `source` field and three kinds of chips: the LeetCode problem link (slug verified against S4), a chip to its source list (all three sources are public, stable pages), and Wikipedia chips where an algorithm name helps (Rabin-Karp, Misra-Gries, bridges, Eulerian path). Prompts are written in my own words, and the worked examples are my own data; LeetCode's own examples appear only as hidden tests.

## Tests and planted bugs (new code items)

Every new item has 2-3 visible and 3-7 hidden tests, 5-9 in total. Nine is one above the spec's 4-8, matching the six kept items that already have 9; the two items that had 10-11 were folded into list-style tests. Expected values come from code that never calls the reference solution:
- brute force: double loops, exhaustive assignment, simple-path enumeration, $3^k$ wildcard readings, edge-deletion connectivity, subset enumeration;
- a different algorithm: per-letter windows, `bisect.insort` counting, the doubled array with sliding minimum, an exact substring set, Bellman-Ford relaxation, Dijkstra vs 0-1 BFS, a DP over steps, a heap-based LFU reference, ast-based truncating evaluation, the next-occurrence method for k-distinct, a mirror-form job DP, a disjoint-cover DP for k-partition;
- ground truth by construction: deep-copy pairs, known trees and their traversals, $\binom{2k-2}{k-1}$ lattice path counts, consistent random division systems.

Large hidden tests generate their input inside the runner (seeded `rand_ints` / `rand_str`), so the test JSON stays small. Reference solutions take 0.9-2.5 s per item, including interpreter start.

**Planted bugs** (every one fails at least one test; 'T/O' means the run hits the item timeout, so all tests fail). Final check: all 64 bugs were re-run against the merged `dsa_core.py` / `dsa_dp_graphs.py`, not just the drafts, and none survived.

| item | bug 1 | bug 2 | bug 3 |
|---|---|---|---|
| dsa-a-subarray-sum-k | no `{0: 1}` seed | insert before lookup |  |
| dsa-a-shortest-subarray-at-least-k | prefix $P_0$ skipped | deque not kept monotone |  |
| dsa-a-count-smaller-after-self | inclusive query counts equal values | scan left to right |  |
| dsa-a-sum-subarray-minimums | strict boundary on both sides (ties double-counted) | no modulo |  |
| dsa-a-basic-calculator | floor division instead of truncation | right-associative minus |  |
| dsa-a-char-replacement | validity test `>= k` (off by one) | left count not decremented |  |
| dsa-a-k-distinct-subarrays | at most k only | counts windows, not subarrays |  |
| dsa-a-search-range | last = first match | walk outward linearly (read-count test fails) |  |
| dsa-a-copy-random-list | random points into the original | original next pointers not restored |  |
| dsa-a-lfu-cache | ties evict the newest key | put on an existing key is not a use | min_uses not reset on insert |
| dsa-a-randomized-set | moved element's index not updated | getRandom skips the last slot |  |
| dsa-a-build-tree-pre-in | right subtree built before left | split drops an element |  |
| dsa-a-next-permutation | strict pivot scan (duplicates) | swap partner may equal the pivot | suffix not reversed |
| dsa-a-first-missing-positive | duplicate guard on the wrong slot (T/O) | no upper bound check | all present returns n |
| dsa-a-max-circular-subarray | no all-negative guard | plain Kadane only |  |
| dsa-a-kmp-search | fallback `pi[k]` (T/O) | reset to 0 after a match (misses overlaps) |  |
| dsa-a-longest-dup-substring | outgoing char weighted $B^{L-1}$ | search capped at n/2 (assumes no overlap) |  |
| dsa-a-majority-elements | no verification pass | empty-slot check before the other candidate | threshold `>=` |
| dsa-a-valid-paren-wildcard | lo not clamped | no early exit when hi < 0 | accept on `hi == 0` |
| dsa-b-parallel-courses-iii | start = predecessor's duration only | returns last popped finish |  |
| dsa-b-eventual-safe-states | 'any edge safe' instead of 'all' (T/O) | forward Kahn on in-degrees |  |
| dsa-b-count-shortest-paths | count not reset on strict improvement | push again on ties (T/O) | modulo forgotten |
| dsa-b-zero-one-bfs-grid | paid moves pushed to the front | counts steps, ignores arrows |  |
| dsa-b-grid-obstacle-elimination | visited by cell only | charges empty cells, not obstacles |  |
| dsa-b-critical-connections | `>=` (articulation test) | parent edge treated as a back edge |  |
| dsa-b-reconstruct-itinerary | ascending sort + pop takes the largest | pre-order greedy walk |  |
| dsa-b-evaluate-division | attach ratio inverted | compression without multiplying |  |
| dsa-b-partition-k-subsets | no divisibility check | open group may overflow |  |
| dsa-b-job-scheduling | touching jobs treated as overlapping | job always taken (no skip) |  |

**What the mutation run caught in my own drafts:**
- Three planned bugs turned out not to be bugs, and were replaced:
  - excluding value $n$ from cyclic placement is harmless (by pigeonhole it lands in the last slot);
  - processing stale heap entries is harmless when ties never re-push;
  - dropping only the inner modulo is harmless when the final return still reduces.
- One weak test set: the majority-element tests never put the same value in both slots, so the slot-order bug passed. A hidden test `[1, 2, 3, 2]` was added.

**Complexity enforcement.** I also ran the naive solution each prompt warns about. Four stress tests were too small, so I enlarged them or tightened the timeout:
- subarray-sum: $n$ 3·10⁴ → 6·10⁴;
- LFU: capacity 500 → 5000;
- RandomizedSet: 3·10⁵ → 6·10⁵ operations;
- k-distinct: long-window input, timeout 15 s.

Now the naive solutions all time out:
- $O(n^2)$ loops for subarray-sum, shortest-subarray, count-smaller, sum-of-minimums and job scheduling;
- $O(nm)$ string matching and the all-pairs duplicate-substring scan;
- the $O(\text{cap})$ eviction scan, `list.remove`, and the early-break k-distinct scan.

For binary search, `dsa-a-search-range` passes a read-counting sequence, so the $O(\log n)$ requirement is enforced rather than hoped for.

## Edited kept items (concrete reasons only)

| id | change | reason |
|---|---|---|
| dsa-b-course-schedule-ii | pitfall + note added | merge target of the removed course-schedule |
| dsa-b-swim-in-rising-water | 'edge-weighted twin' paragraph | merge target of the removed path-minimum-effort |
| dsa-a-lru-cache | concept Linked list → Design | new Design concept (LRU, LFU, RandomizedSet) |
| dsa-b-coin-change, dsa-b-coin-change-ii, dsa-b-partition-equal-subset-sum, dsa-b-knapsack-01 | concept DP: 1-D (three) and DP: 2-D (knapsack-01) → DP: knapsack | DP: 1-D would hold 9 items; the four form the knapsack family (0/1 vs unbounded; min vs count vs bool) |
| file headers | concept list and a pointer to this report | new concepts |

New items are appended at the end of each file, as `NEW_CORE_ITEMS` / `NEW_GRAPH_ITEMS` with their own brute-force helpers and a separate RNG. Existing random test inputs are therefore unchanged. The app orders concepts by first appearance, so new items join their concept groups.

## Concepts that were missing (now filled)

- **Prefix sums + hashing**: Subarray Sum Equals K, on Grind 169 and rank 5 in the summed company-frequency data, was absent. Added as dsa-a-subarray-sum-k.
- **Range queries / Fenwick tree**: none before; dsa-a-count-smaller-after-self.
- **Monotonic structures beyond next-greater**: contribution counting (dsa-a-sum-subarray-minimums) and the deque over prefix sums (dsa-a-shortest-subarray-at-least-k).
- **String matching**: no KMP or rolling hash before; dsa-a-kmp-search, dsa-a-longest-dup-substring.
- **Design beyond LRU**: dsa-a-lfu-cache, dsa-a-randomized-set.
- **Kadane / maximum subarray** (Blind 75, frequency rank 17) was absent: dsa-a-max-circular-subarray.
- **Expression parsing** (Basic Calculator I/II, frequency ranks ~100): dsa-a-basic-calculator.
- **Classic gaps in kept concepts**:
  - Next Permutation (rank 19), Construct Tree from Traversals (Blind), Copy List with Random Pointer (rank 42);
  - Longest Repeating Character Replacement (Blind), exactly-k windows, lower/upper bounds;
  - in-place hashing (First Missing Positive), streaming votes (majority-elements), range-of-states greedy (valid-paren-wildcard).
- **Graph variants**:
  - topological DP (critical path) and reverse Kahn (safe states);
  - Dijkstra with path counting, 0-1 BFS, BFS over augmented states;
  - weighted union-find (evaluate division);
  - DFS low-link (bridges) and Euler paths (itinerary), in the new concept **Graphs: advanced DFS**.
- **DP**: weighted interval scheduling (DP + binary search) and a second bitmask DP (k-partition).

## Cross-track duplicates

None found. Nearest neighbours, all owned elsewhere, none duplicating a dsa item:
- prob-reservoir-sampling and prob-categorical-inverse-cdf (probability). Random Pick with Weight was rejected here as cross-track.
- sys-token-bucket and sys-consistent-hash (systems). Design Hit Counter was rejected here for overlap with them.
- rsn-game24-solver (reasoning, exhaustive search) and pt-minhash-jaccard (pretraining, hashing). Both are different problems.

## Protocol notes (DSA-specific)

1. **The N <= 2 gate removes list classics.** It dropped four Blind 75 easy problems, so Blind coverage dips by one despite three Blind additions. For a revision app that is the right call: their ideas are taught by kept items. A learner who wants every list problem as a card would see it differently.
2. **R needs an external anchor for coding.** 'Would a research-lab interviewer ask this?' is near 5 for every classic. Summed company frequency (S4) separated candidates far better than intuition. The ranks are quoted in the candidate verdicts.
3. **Mutation testing is worth more than for prose tracks.** It found three non-bugs and one weak test set. Running the *naive* solution is the complexity analogue of mutation testing: four of my stress tests were too small until checked.
4. **Python-specific enforcement.**
   - Built-ins (`str.find`, `bisect`, `OrderedDict`) cannot be forbidden, so I only claim what tests enforce.
   - A read-counting sequence works well for $O(\log n)$ claims.
   - Recursion depth is a real pitfall. Prompts warn where tests are deep (parallel courses, safe states). Elsewhere, depths stay under ~600 so recursive solutions within the stated constraints pass.
5. **Shared scratchpad.** The first run kept helper scripts at the scratchpad root, which parallel agents also use. The resumed run moved them to a per-track subfolder.
