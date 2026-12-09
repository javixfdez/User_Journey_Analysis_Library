# Stage 3 (STTM + SBERT): what was built and why

Status: tested on synthetic controls. **Not yet run with real SBERT** (model download blocked in development) and **not yet run on the real parquet files**. Items marked *(verify)* are from memory or from papers that were not available.

## The idea in three lines
A session is written as a short *text*. Two methods cluster it: **GSDMM** (a short-text topic model, one topic per session) and **SBERT** (one embedding per session, then the Stage 2 k-means). Both are described with the same two outputs and then profiled with the Stage 2 Markov chains.

## Files (about 680 lines of code, most of it comments)
| File | Job |
|---|---|
| `semantic/rendering.py` | session -> sentence (`viewed electronics smartphone x3, added ... to cart`); options `window`, `rle` |
| `semantic/terms.py` | session -> bag of terms (events and event pairs) |
| `semantic/gsdmm.py` | GSDMM written in NumPy (the STTM tool is Java) |
| `semantic/sbert.py` | SBERT wrapper (lazy PyTorch import, each distinct text encoded once); `HashingEncoder` = offline stand-in |
| `semantic/describe.py` | distinctive terms per cluster + sessions closest to its centre |
| `semantic/model.py` | `SemanticNLPModel`: `fit_texts` -> `cluster(k, "sbert" or "gsdmm")` -> `describe` / `profile` / `silhouette_score` |
| `transitions/model.py` | `assign_labels` added, so the Stage 2 Markov profile can describe any clustering |

## Decisions and reasons
1. **Natural-language text** because SBERT was trained on ordinary sentences; this is the only place word meaning can enter.
2. **`window` and `rle`**: mean pooling averages all words, so a long loop can hide the events that matter (Experiment 4 of the plan). The window keeps the *last* events because the outcome is decided at the end and encoders cut the end of long input (limit recalled as 256 word pieces for all-MiniLM-L6-v2 *(verify)*).
3. **Event pairs as terms for GSDMM**: bag-of-terms models cannot see order. On the order-only control single events score ARI 0.00; pairs recover it. Pairs are the 2-grams of Stage 2.
4. **GSDMM**: sessions are short texts; a survey on short-text topic models (Qiang et al., 2022) recommends it over LDA. It assumes one topic per session, so it is a clustering. `k` is only an upper bound; **always report the number found** (`n_clusters_found_`). The log-gamma form of its update is tested equal to the explicit product. Defaults alpha = beta = 0.1 *(verify against Yin & Wang 2014)*.
5. **SBERT + Stage 2's spherical k-means**: one vector per session, linear in N, no N x N matrix.
6. **`describe()`**: embedding clusters are unreadable otherwise. Distinctive terms use class-based TF-IDF *(formula recalled from BERTopic; verify)*.
7. **Same Markov profile for every approach** (`assign_labels`, `profile(event_map=...)`): separates "better clusters" from "better descriptions". Profile at action level (`view`/`cart`) on category tokens, otherwise the chain has thousands of states.
8. **Stand-in encoder**: a hashed bag of words with no meaning. It is both a test tool and a control: if SBERT does not beat it, word meaning added nothing. Every table prints which encoder was used.

## Left out on purpose (to keep the project small)
LDA, BTM, HDBSCAN/UMAP, embedding-enhanced topic models, a transformer trained from scratch (SessionBERT), out-of-sample prediction. Each can be added later without changing the rest.

## Evaluation rules this stage adds
* ARI against truth only on controls; on real data use conversion by cluster (purchases removed *before* clustering) against random labels of the same sizes, a common-space silhouette, and agreement between approaches.
* Give every approach the same preprocessing: with the same last-2 window Stage 2 matches the best semantic row, so the window must not be credited to the language model.
* For the synonym control, compare with the ceiling of a synonym-blind clustering (ARI 0.57).

## To verify before citing
MiniLM input limit and dimensions (model card); GSDMM defaults (Yin & Wang 2014); c-TF-IDF (Grootendorst 2022); claims attributed to Nicola-Antoniu (2024) and Bar-El et al. (2026) come from the project summary, the papers were not available.

## Bugs fixed along the way
`pyproject.toml` had a typo (`ddependencies`) and a duplicate `dev` key; `TransitionModel.silhouette_score()` crashed after `cluster(method="kmeans")` (regression test added).

## Run
```
python -m pytest                      # 73 tests, no internet needed
pip install sentence-transformers     # for real SBERT
notebooks/semantic_controls.ipynb     # controls, window test, description (13 cells)
notebooks/semantic_realdata.ipynb     # real sessions; edit DATASET/path in the first code cell
```