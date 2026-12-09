# Benchmark runs on the real datasets: what was done, with what, and what came out

Date: 2026-12-03. Everything here is reproducible from the files listed in section 9. **Read section 7 (what can and cannot be claimed) before quoting a number.**

## 1. Summary

* The benchmark (`notebooks/benchmark.ipynb`, metrics in `docs/benchmark_metrics.md`) was executed on **RetailRocket** and **Mkechinov**, with the same parameters for all four approaches (K = 5, N = 1,500 sessions per quality run, 3 seeds, scalability up to N = 32,000).
* **SBERT was not run.** The model host (huggingface.co) is blocked in both environments used, so S3b is the bag-of-words **stand-in** (no word meaning). Every S3b number below is "stand-in", not SBERT.
* **Scalability** (clear, consistent on both datasets): Stage 1 time grows with exponent about 2 and its N x N matrix with exactly 2; the other three grow about linearly. S1 took 4.7 s (RetailRocket) and 10.6 s (Mkechinov) at N = 2,000, where S2 took 0.01-0.03 s.
* **Quality** depends on the dataset and on the metric; no approach wins everywhere. The largest effect found is not the method but the **token granularity** (section 6): on Mkechinov, clustering on category-level tokens explains conversion at chance level, while clustering on action-level tokens (`view`/`cart`) explains it close to the maximum a cart/no-cart split can reach.
* While running, two weaknesses of my own work were found and handled: the `pattern_sharpness` metric saturated (replaced by `pattern_lift`) and GSDMM's stopping rule never triggers (documented, section 6).

## 2. Where it ran and why

| | |
|---|---|
| Where | the **cloud container** (Linux, 2 CPUs, 8 GB RAM, no GPU), not your computer |
| Why | your computer's Linux workspace has 3.9 GB RAM and every command is killed after 180 s, so a multi-minute notebook cannot run there; the data was brought to the container instead |
| Data moved | RetailRocket `retailrocket_sessions.parquet` (4 MB, whole file) and a 1.1 MB random sample of Mkechinov (below). Nothing else of yours was copied |
| Timings | belong to that container (2 CPUs), not to your machine. Compare approaches with each other, not with other computers |

**Mkechinov sample.** The file has 13,776,641 sessions in 14 row groups. On your computer I drew a uniform random sample of 200,006 sessions (each row group contributes the same share, drawn with a per-group seed; column `enriched_events` and `outcome` only) and saved it as `notebooks/runs/data/mkechinov_pool_200k.parquet`. **RetailRocket**: the notebook's loader drew 200,000 of its 386,033 sessions (same method).

**After the shared preprocessing** (purchase events removed before clustering, sessions with fewer than 2 remaining events dropped, sessions above the 99th length percentile dropped) the pools are 197,460 (RetailRocket) and 124,884 (Mkechinov) sessions. The filter changes the conversion rate (RetailRocket 3.4% in the file, 2.78% in the pool; Mkechinov 5.7% in the sample, 8.60% in the pool): it is applied *after* removing the purchase, so it also removes sessions that consisted of one event plus the purchase.

## 3. Settings (identical for all four approaches unless stated)

K = 5 (GSDMM: upper bound) | N = 1,500 sessions per quality run | seeds 0, 1, 2 (each seed = another sample and clustering seed) | outcome events stripped before clustering | common-silhouette sample 600 | scalability sizes 500 ... 32,000 (nested random subsets), Stage 1 capped at 3,000 | K sweep 3, 5, 8 | 1 repetition per size.
Approach settings (defaults): S1 normalized Levenshtein; S2 2-grams, cosine, 5 initialisations; S3a GSDMM alpha = beta = 0.1, **30 sweeps**, event + pair terms; S3b stand-in encoder (384-d hashing), runs of equal events collapsed, no window.

## 4. Quality results (N = 1,500; mean ± sd over 3 seeds)

Columns: `sil` = silhouette in a common space (higher is better); `stability` = ARI between clusterings of two overlapping 80% subsamples; `eta² excess` = share of the variance of "converted" explained by the clusters minus the same for random labels of equal sizes (`random p95` = what chance reaches); `repr. dist` = distance from sessions to their cluster's representative (lower is better) next to a random member; `pattern lift` = how much more often than average the cluster's 3 most distinctive patterns occur in it.

### RetailRocket
| approach | k found | sil (Lev) | sil (k-gram) | stability | eta² excess | random p95 | repr. dist | random member | pattern lift |
|---|---|---|---|---|---|---|---|---|---|
| S1 Levenshtein + PAM | 5.00 ± 0.00 | 0.81 ± 0.02 | 0.48 ± 0.17 | 1.00 ± 0.00 | 0.042 ± 0.050 | 0.006 ± 0.001 | 0.05 ± 0.01 | 0.08 ± 0.01 | 0.03 ± 0.02 |
| S2 2-gram + k-means | 5.00 ± 0.00 | 0.79 ± 0.01 | 0.87 ± 0.01 | 0.97 ± 0.06 | 0.150 ± 0.048 | 0.006 ± 0.001 | 0.07 ± 0.00 | 0.09 ± 0.01 | 0.08 ± 0.01 |
| S3a GSDMM | 5.00 ± 0.00 | -0.12 ± 0.02 | -0.15 ± 0.03 | 0.11 ± 0.01 | 0.209 ± 0.029 | 0.006 ± 0.002 | 0.28 ± 0.04 | 0.29 ± 0.01 | 0.10 ± 0.01 |
| S3b STAND-IN + k-means | 5.00 ± 0.00 | 0.76 ± 0.07 | 0.75 ± 0.11 | 0.87 ± 0.10 | 0.144 ± 0.060 | 0.005 ± 0.000 | 0.09 ± 0.01 | 0.09 ± 0.01 | 0.06 ± 0.03 |

### Mkechinov (category-level tokens, as in the notebook)
| approach | k found | sil (Lev) | sil (k-gram) | stability | eta² excess | random p95 | repr. dist | random member | pattern lift |
|---|---|---|---|---|---|---|---|---|---|
| S1 Levenshtein + PAM | 5.00 ± 0.00 | 0.11 ± 0.04 | 0.10 ± 0.05 | 0.69 ± 0.04 | 0.003 ± 0.002 | 0.005 ± 0.001 | 0.72 ± 0.00 | 0.82 ± 0.01 | 0.23 ± 0.05 |
| S2 2-gram + k-means | 5.00 ± 0.00 | 0.15 ± 0.01 | 0.23 ± 0.02 | 0.66 ± 0.12 | 0.003 ± 0.004 | 0.005 ± 0.001 | 0.75 ± 0.01 | 0.82 ± 0.02 | 0.29 ± 0.03 |
| S3a GSDMM | 5.00 ± 0.00 | 0.13 ± 0.01 | 0.19 ± 0.01 | 0.40 ± 0.03 | 0.002 ± 0.001 | 0.006 ± 0.001 | 0.75 ± 0.01 | 0.85 ± 0.02 | 0.28 ± 0.01 |
| S3b STAND-IN + k-means | 5.00 ± 0.00 | 0.13 ± 0.02 | 0.19 ± 0.02 | 0.71 ± 0.07 | 0.004 ± 0.005 | 0.007 ± 0.000 | 0.87 ± 0.02 | 0.87 ± 0.05 | 0.28 ± 0.02 |

With 3 seeds, a difference smaller than the ± is not a result.

## 5. Scalability results (N up to 32,000; Stage 1 capped at 3,000)

### RetailRocket
| approach | s @ N=2,000 | s @ N=32,000 | time exponent | structure MB @ 2,000 | structure MB @ 32,000 | structure exponent | measured peak MB @ 32,000 |
|---|---|---|---|---|---|---|---|
| S1 Levenshtein + PAM | 4.68 | not run | 2.13 | 16.00 | not run | 2.00 | not run |
| S2 2-gram + k-means | 0.01 | 0.18 | 0.72 | 0.08 | 1.32 | 1.00 | 0.0 |
| S3a GSDMM | 1.22 | 20.14 | 1.01 | 0.11 | 1.74 | 1.00 | 5.5 |
| S3b STAND-IN + k-means | 0.04 | 0.46 | 0.86 | 3.07 | 49.15 | 1.00 | 197.4 |

### Mkechinov
| approach | s @ N=2,000 | s @ N=32,000 | time exponent | structure MB @ 2,000 | structure MB @ 32,000 | structure exponent | measured peak MB @ 32,000 |
|---|---|---|---|---|---|---|---|
| S1 Levenshtein + PAM | 10.55 | not run | 1.99 | 16.00 | not run | 2.00 | not run |
| S2 2-gram + k-means | 0.03 | 0.43 | 0.86 | 0.10 | 1.66 | 0.99 | 0.0 |
| S3a GSDMM | 1.28 | 21.15 | 1.00 | 0.14 | 2.32 | 0.99 | 28.8 |
| S3b STAND-IN + k-means | 0.06 | 0.87 | 0.89 | 3.07 | 49.15 | 1.00 | 221.5 |

* Stage 1 at N = 32,000 was not run (cap). From the formula, its matrix would need 4 x 32,000² bytes = 4.1 GB; extrapolating time with the measured exponent is a projection, not a measurement.
* S3b time is the stand-in encoder's, which is almost free. **Real SBERT adds model inference (not measured)** and the one-off model load.
* GSDMM time is for 30 sweeps; it grows in proportion to the number of sweeps (300 sweeps took about 10 times longer, section 6).
* Measured peak memory is meaningful only above about 1 MB. Check at N = 2,000: Stage 1 measured 12.9 MB against 16.0 MB computed for its matrix. The stand-in S3b measured about 200 MB at N = 32,000, 4 times its 49 MB embedding matrix (temporary copies). The exponent of the measured peak is not reported; use the structure exponent.

## 6. Diagnostics run because the first results looked odd

**Why:** on RetailRocket, GSDMM had a *negative* silhouette and the lowest stability yet the best conversion separation; on Mkechinov every approach was at chance on conversion.

**A. GSDMM splits identical sessions.** In the 1,500-session sample of RetailRocket, 97.1% of sessions belong to groups of exact duplicates (only 29 distinct patterns such as `view > view`).

RetailRocket:
| variant | sessions_in_dup_groups | dup_groups_split | sessions_in_split_groups | sil_kgram | eta2_excess | stability |
|---|---|---|---|---|---|---|
| alignment | 0.971 | 0.0 | 0.0 | 0.524 | 0.03 |  |
| transitions | 0.971 | 0.0 | 0.0 | 0.856 | 0.127 |  |
| gsdmm | 0.971 | 0.414 | 0.924 | -0.175 | 0.214 |  |
| sbert | 0.971 | 0.0 | 0.0 | 0.623 | 0.074 |  |
| gsdmm n_iter=100 | 0.971 | 0.379 | 0.922 | 0.024 | 0.221 | 0.199 |
| gsdmm n_iter=300 | 0.971 | 0.379 | 0.922 | 0.02 | 0.216 | 0.951 |

Mkechinov:
| variant | sessions_in_dup_groups | dup_groups_split | sessions_in_split_groups | sil_kgram | eta2_excess | stability |
|---|---|---|---|---|---|---|
| alignment | 0.454 | 0.0 | 0.0 | 0.061 | 0.004 |  |
| transitions | 0.454 | 0.0 | 0.0 | 0.218 | -0.001 |  |
| gsdmm | 0.454 | 0.008 | 0.003 | 0.198 | 0.003 |  |
| sbert | 0.454 | 0.0 | 0.0 | 0.166 | -0.001 |  |
| gsdmm n_iter=100 | 0.454 | 0.0 | 0.0 | 0.198 | 0.002 | 0.406 |
| gsdmm n_iter=300 | 0.454 | 0.0 | 0.0 | 0.198 | 0.002 | 0.402 |

(`dup_groups_split` = share of duplicate groups whose copies landed in different clusters.) S1, S2 and S3b never split identical sessions; GSDMM split 41% of the duplicate groups on RetailRocket (covering 92% of their sessions), and 0.8% on Mkechinov. Four of its five RetailRocket clusters (seed 0) are view-only clusters with the same patterns and 0-1% conversion: an arbitrary split of an undifferentiated mass, which is what a negative silhouette and low stability describe. It also isolates the cart sessions (one cluster with 93% `addtocart`, 26% conversion), which is why its conversion separation is the best.

**B. How predictive is "the session has a cart event"?** (whole pool)
| dataset | pool sessions | share with a cart event | P(convert | cart) | P(convert | no cart) | eta² of cart vs no cart |
|---|---|---|---|---|---|
| retailrocket | 197460 | 9.6% | 26.4% | 0.3% | 0.219 |
| mkechinov | 124884 | 19.7% | 37.9% | 1.4% | 0.269 |
So a clustering that merely separates cart from no-cart sessions reaches eta² of about 0.22 (RetailRocket) and 0.27 (Mkechinov): that is the practical ceiling for the eta² columns.

**C. Is Mkechinov's null result a sample-size or a representation problem?** Same K and seeds; `eta² excess` mean over 3 seeds. Larger N was run only for the approaches that scale (S1 is capped).

Mkechinov:
| tokens | N | approach | k_found | eta2 | eta2_random_p95 | eta2_excess |
|---|---|---|---|---|---|---|
| as in notebook | 1500 | S1 Levenshtein + PAM | 5.0 | 0.006 | 0.005 | 0.003 |
| as in notebook | 1500 | S2 2-gram + k-means | 5.0 | 0.006 | 0.005 | 0.003 |
| as in notebook | 1500 | S3a GSDMM | 5.0 | 0.004 | 0.006 | 0.002 |
| as in notebook | 1500 | S3b STAND-IN + k-means | 5.0 | 0.007 | 0.007 | 0.004 |
| as in notebook | 20000 | S2 2-gram + k-means | 5.0 | 0.037 | 0.0 | 0.037 |
| as in notebook | 20000 | S3a GSDMM | 5.0 | 0.007 | 0.0 | 0.007 |
| as in notebook | 20000 | S3b STAND-IN + k-means | 5.0 | 0.033 | 0.0 | 0.033 |
| action-level tokens | 1500 | S1 Levenshtein + PAM | 5.0 | 0.01 | 0.006 | 0.008 |
| action-level tokens | 1500 | S2 2-gram + k-means | 5.0 | 0.201 | 0.006 | 0.198 |
| action-level tokens | 1500 | S3a GSDMM | 5.0 | 0.243 | 0.005 | 0.24 |
| action-level tokens | 1500 | S3b STAND-IN + k-means | 5.0 | 0.237 | 0.006 | 0.234 |
| action-level tokens | 20000 | S2 2-gram + k-means | 5.0 | 0.206 | 0.0 | 0.206 |
| action-level tokens | 20000 | S3a GSDMM | 5.0 | 0.267 | 0.0 | 0.267 |
| action-level tokens | 20000 | S3b STAND-IN + k-means | 5.0 | 0.25 | 0.0 | 0.25 |

RetailRocket (tokens are already actions):
| tokens | N | approach | k_found | eta2 | eta2_random_p95 | eta2_excess |
|---|---|---|---|---|---|---|
| as in notebook | 1500 | S1 Levenshtein + PAM | 5.0 | 0.045 | 0.006 | 0.042 |
| as in notebook | 1500 | S2 2-gram + k-means | 5.0 | 0.153 | 0.006 | 0.15 |
| as in notebook | 1500 | S3a GSDMM | 5.0 | 0.212 | 0.006 | 0.209 |
| as in notebook | 1500 | S3b STAND-IN + k-means | 5.0 | 0.146 | 0.005 | 0.144 |
| as in notebook | 20000 | S2 2-gram + k-means | 5.0 | 0.145 | 0.0 | 0.144 |
| as in notebook | 20000 | S3a GSDMM | 5.0 | 0.204 | 0.0 | 0.203 |
| as in notebook | 20000 | S3b STAND-IN + k-means | 5.0 | 0.211 | 0.0 | 0.211 |

Reading: with category-level tokens the clusters are topics (what was browsed) and explain almost no conversion (0.003 at N = 1,500; 0.007-0.037 at N = 20,000), far below the 0.27 ceiling. With action-level tokens the same methods reach 0.20-0.27. More data helps a little; representation matters far more. Stage 1 did not separate conversion with either token type (0.008 at N = 1,500).

**D. GSDMM sweeps and stopping.** GSDMM stops early when fewer than `tol` = 0.1% of sessions change cluster in a sweep. In these data that **never happens**: about 2% of sessions still move per sweep on Mkechinov, and about 45% on RetailRocket even after 300 sweeps (identical sessions swap between equivalent clusters). So `n_iter` is the real stopping rule. Same samples and seeds, N = 1,500:
| dataset | n_iter | k_found (mean) | k_found (std) | sil_kgram (mean) | sil_kgram (std) | stability (mean) | stability (std) | eta2_excess (mean) | eta2_excess (std) | seconds (mean) | seconds (std) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mkechinov | 30 | 5.0 | 0.0 | 0.193 | 0.014 | 0.396 | 0.035 | 0.002 | 0.001 | 0.957 | 0.042 |
| mkechinov | 300 | 5.0 | 0.0 | 0.195 | 0.015 | 0.394 | 0.04 | 0.002 | 0.001 | 9.336 | 0.282 |
| retailrocket | 30 | 5.0 | 0.0 | -0.148 | 0.031 | 0.112 | 0.012 | 0.209 | 0.029 | 0.909 | 0.07 |
| retailrocket | 300 | 4.333 | 1.155 | -0.031 | 0.512 | 0.667 | 0.362 | 0.212 | 0.027 | 8.813 | 0.385 |
On Mkechinov nothing changes. On RetailRocket, 300 sweeps lower the number of clusters found (5 at 30 sweeps; 3 to 5 depending on the seed at 300), raise stability from 0.11 to 0.67 (but ± 0.36), leave the silhouette near 0 and **do not change the conversion separation** (0.209 vs 0.212). The default of 30 sweeps was kept in the notebook runs; decide whether the paper uses a larger value.

## 7. What can and cannot be claimed

**Supported by these runs**
1. Stage 1 is quadratic in time and memory, and the others are about linear (both datasets, exponents 1.99-2.13 vs 0.72-1.01). The N x N wall is real.
2. Quality rankings change with the metric and the dataset (Levenshtein silhouette favours S1 and S2 on RetailRocket; k-gram silhouette favours S2; conversion separation favours the methods that isolate the cart sessions).
3. Token granularity changes conversion separation from about 0 to about 0.2-0.27 on Mkechinov.
4. On duplicate-heavy data GSDMM splits identical sessions; its silhouette and stability there are not comparable with the others without that caveat.

**Not supported / not done**
* Nothing about **SBERT** (stand-in only) and therefore nothing about "semantic" gains: on both datasets the tokens are event names or category paths, and the stand-in cannot use word meaning.
* Differences smaller than the spread over 3 seeds (for example S2 versus S3b on RetailRocket conversion, 0.150 ± 0.048 versus 0.144 ± 0.060).
* Stage 1 at N > 3,000, and Stage 1 conversion at large N.
* Absolute times on other hardware; only one repetition per size; one K for the main tables (the K sweep is in the executed notebooks).
* Any claim about the full Mkechinov file beyond a 200,006-session random sample (1.5% of it) and a 1,500-session quality run.
* Quality on labelled data was only run in the synthetic notebook (`benchmark.ipynb`, outputs saved), where the ground truth exists.

## 8. Changes made to the code during these runs (all tested; 107 tests pass)

| Change | Why it was needed |
|---|---|
| `notebooks/benchmark.ipynb`: parquet loader now reads one row group at a time and keeps a uniform random share (`POOL_SIZE`, default 200,000; `None` = all) | the Mkechinov file has 13.8 M sessions; loading the column whole does not fit in memory |
| `benchmark/metrics.py`: new `pattern_lift`; `pattern_sharpness` kept for reference only; included in `evaluate_result` and in the notebook | `pattern_sharpness` was about 1 for any clustering on RetailRocket (every cluster's top patterns are `view` patterns present in about all sessions) |
| `benchmark/metrics.py`: `fit_exponent(..., min_value)` | measured memory deltas of a few KB are allocator noise and gave meaningless exponents |
| `benchmark/metrics.py`: `stability(name, sequences, k, seed, params, max_n, frac)` argument order | the notebook passed `params` into `frac`; now the order matches `run_approach` (regression test added) |
| `docs/benchmark_metrics.md`: section 4 updated for `pattern_lift` | consistency |

Not changed on purpose: GSDMM defaults and stopping rule (section 6D is a decision for you).

## 9. Files

| File | What |
|---|---|
| `notebooks/runs/benchmark_retailrocket.ipynb`, `benchmark_mkechinov.ipynb` | the executed notebooks (outputs saved). Their config cell holds the cloud file paths used for the run |
| `notebooks/runs/results/<dataset>/*.csv`, `settings.json` | quality per seed, scalability grid, K sweep, cluster cards, settings and environment |
| `notebooks/runs/supplement/` | scripts and outputs of the diagnostics in section 6 (`supplement.py`, `supplement2.py`, `A_*`, `B_*`, `C_*`, `D_*`, logs) |
| `notebooks/runs/data/mkechinov_pool_200k.parquet` | the random sample (already on your computer) |
| `notebooks/benchmark.ipynb` | the generic notebook, executed on the synthetic control (ground truth available) |

To rerun on your machine: `pip install -e .[benchmark]` (+ `sentence-transformers` for real SBERT), open `notebooks/benchmark.ipynb`, set `DATASET`, run all. The SBERT row will then say SBERT instead of STAND-IN.
