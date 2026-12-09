# Benchmark: how the three stages are compared, and why these metrics

The comparison asks one question: **as data grows, does an approach still give clusters that are good and that a human can read, at an affordable cost?** Three axes answer it. Everything below is implemented in `journey_analyzer/benchmark/` and driven by one notebook per dataset: `notebooks/benchmark_retailrocket.ipynb` and `notebooks/benchmark_mkechinov.ipynb` (see `docs/benchmark_notebooks.md`).

> **Update (Dec 2026).** The benchmark notebooks run on the real datasets only. The synthetic controls and **ARI against true labels are no longer used there** (the code stays in `journey_analyzer/benchmark/controls.py` and its tests). On real data quality rests on silhouette in two common spaces, stability, outcome separation and interpretability; ARI is used only between approaches (agreement) and between subsamples (stability). References below to ARI on labelled controls describe the earlier design.

## 0. What is compared

| ID | Approach | Representation -> clustering | Needs N x N matrix |
|---|---|---|---|
| **S1** | Stage 1, alignment | normalized Levenshtein -> PAM (k-medoids) | yes |
| **S2** | Stage 2, transitions | 2-gram counts -> spherical k-means | no |
| **S3a** | Stage 3, STTM | event + pair terms -> GSDMM | no |
| **S3b** | Stage 3, SBERT | session as a sentence -> embedding -> spherical k-means | no |

Stage 3 has two variants, so "three stages" are reported as four rows; S3a and S3b are shown together as Stage 3.

## 1. Common parameters (what makes the comparison honest)

Every approach receives **the same**:

| Parameter | Value | Why shared |
|---|---|---|
| Sessions | one random sample of `N`, same list for all | different samples change every metric |
| `k` (number of clusters) | `K` | clustering quality depends strongly on k. GSDMM receives `K` as an *upper bound* and reports the number it found (`k̂`) |
| Preprocessing | same length filter; outcome events removed *before* clustering | otherwise an approach could read the answer |
| Seeds | same list; the sample and the clustering seed change per run | spread is measured, not assumed |
| Hardware / run mode | same process, same machine | timings are only comparable on one machine |

What is **not** shared, by design: each approach's own representation settings (k-gram length, Levenshtein variant, GSDMM priors, window). They are listed in one config cell and left at the defaults used in Stage 1-3 notebooks. Rule: any setting tuned for one approach must receive the same tuning effort for the others, and it is reported.

## 2. Axis 1 - Scalability

| Metric | Definition | Why |
|---|---|---|
| **Wall time** | seconds for the whole pipeline (representation + distances + clustering) | the headline cost |
| **Stage times** | seconds per step (`represent`, `distance`, `cluster`) | shows where the cost sits; separates SBERT's embedding from its k-means |
| **Peak memory** | highest process memory during the run minus memory just before it (MB, polled every 10 ms) | what a machine must have. Catches PyTorch, which Python-only tools miss |
| **Structure memory** | size of the biggest object, computed from its shape: N x N x 4 bytes (S1), non-zero entries (S2, GSDMM), N x d x 4 (SBERT) | cross-check of the measured value and explains it |
| **Scaling exponent** | slope of log(time) and log(memory) against log(N) | about 2 means quadratic, about 1 linear. A slope is more robust than "x seconds at N" |
| **Wall** | status at each N: `ok`, `MemoryError`, or `skipped (N > cap)` | a failure is a result, never a blank |

Rules: sizes are random subsets (never "the first N"); sub-samples are *nested* so only N changes; the **share of distinct sessions** is reported (SBERT encodes each distinct text once, so its cost depends on duplicates, and bootstrapped duplicates would flatter it); SBERT model loading is a one-off cost reported separately, and CPU/GPU must be stated. Limits: memory is read for the whole process, so run the notebook in a fresh kernel for clean numbers; Stage 1 is pure Python, so its absolute time is higher than a compiled implementation would give, and the argument rests on the exponent and the wall.

## 3. Axis 2 - Clustering quality

No single number is reliable, so quality has four complementary views.

| Metric | Needs truth? | Definition | Why / caveat |
|---|---|---|---|
| **ARI** | yes (synthetic controls only) | agreement of the clusters with the true groups, 1 = identical, about 0 = chance | the one metric with ground truth; **never** reported as "quality" on real data |
| **Silhouette in common space** | no | each clustering re-scored with the *same* distance on the same subsample, once with normalized Levenshtein and once with k-gram cosine | each method's own silhouette lives in a different geometry and cannot be ranked. Each reference favours its own family, so both are shown: S1 should win under Levenshtein, S2 under k-gram, and a method that wins under both is robust |
| **Stability** | no | cluster two overlapping 80% subsamples, ARI on the sessions in both | a clustering that changes with the sample describes the sample |
| **Outcome separation (eta^2)** | needs an outcome | share of the variance of "session converted" explained by the clusters (0 = none, 1 = perfect), **next to the value for random labels of the same sizes** | "do the clusters mean something?" Purchase events are removed before clustering, otherwise it is circular. Random labels give a small positive eta^2, so a method counts only if it clearly exceeds that baseline |

Also always reported: the **number of clusters found** (`k̂`), the **cluster-size profile** (largest/smallest share) and the **agreement between approaches** (ARI matrix: do they find the same structure?). Rule of thumb for silhouette: below 0.25 means weak structure (Kaufman and Rousseeuw, *verify*).

## 4. Axis 3 - Interpretability and behaviour extraction

Interpretability is partly qualitative, so it has three layers, all computed with the **same** descriptors for every approach (the profile does not depend on how clusters were found).

1. **Cluster cards** (qualitative; the part you read and quote): per cluster, its size, **conversion rate**, **most distinctive patterns** (events and event pairs, with the share of the cluster that contains them), **top entry and top drop-off events**, **P(reach a cart)** and a **representative session**. This directly answers "examining representative sessions, event distributions, transition patterns and conversion rates".
2. **Two numbers** that make the layer comparable:
   - **Representativeness**: mean normalized Levenshtein distance from each session to its cluster's *representative session* (the first example, the one printed on the card; lower = it describes its cluster better). Shown next to the same number for a *random member*, so it is clear whether the method's choice beats chance. Only the first example is scored because the other examples are the next-closest to the centre and therefore near-duplicates of it; scoring "nearest of three" would punish that redundancy. Caveat: Stage 1's representative is the medoid, which minimizes this very distance, so Stage 1 has a built-in advantage; state it when reporting.
   - **Pattern lift** (`pattern_lift`): for each cluster, its 3 most distinctive patterns (events or event pairs, class-based TF-IDF); the score is the mean of (share of the cluster's sessions containing the pattern) minus (share of *all* sessions containing it), weighted by cluster size, in percentage points. Higher = the clusters are told apart by recognisable patterns. Caveat: the patterns are event terms, which favours methods that cluster on terms; read it together with representativeness.
   - **Pattern sharpness** (`pattern_sharpness`, the raw share without subtracting the overall share) is kept only for reference. *Found on real data (RetailRocket, 3 event types):* every cluster's top patterns are `view` and `view > view`, present in about 100% of all sessions, so sharpness is 0.97-1.0 for any clustering. Do not use it to compare methods; use `pattern_lift`.
3. **Capability matrix** (what each approach can output natively; static table in the notebook): example session, flow between events, drop-off, conversion, semantic label, new-session assignment.

Optional, for the write-up: a small human check (2-3 people rate each approach's cluster cards 1-5 for clarity and faithfulness; report their agreement). With so few raters, present it as qualitative support.

## 5. Changes proposed to the original list

| Original | Proposed | Reason |
|---|---|---|
| Silhouette | Silhouette **in a common space** (two references), plus the number of clusters | native silhouettes are not comparable across approaches |
| ARI | ARI **only on labelled controls**; on real data stability, agreement and outcome separation | there is no ground truth on real data |
| Time and memory | + stage times, structure memory, scaling exponent, wall status | one number at one N does not show how cost grows |
| Interpretability (examples, distributions, transitions, conversion) | same items as **cluster cards**, + two comparable numbers | makes a qualitative axis checkable |
| (none) | outcome separation vs random labels | the only real-data evidence that clusters carry meaning |

## 6. Threats to validity (state them in the paper)

- Controls can favour the method that matches their generator (dynamics -> Stage 2, order -> order-aware methods, synonyms -> SBERT); report all controls.
- Each common-space silhouette favours its own distance family.
- Pure-Python Stage 1 versus compiled/GPU code changes absolute times.
- Real logs contain many identical sessions, which distort distances and make caching effects.
- Results are for one machine, one random sample per seed; repeat with several seeds and report the spread. A difference smaller than the spread is not a result.
- Clusters built from transitions and then profiled with transitions are partly circular; the random-label baseline and the outcome test are the safeguards.
