# The benchmark notebooks (one per dataset)

| Notebook | Data | Notes |
|---|---|---|
| `notebooks/benchmark_retailrocket.ipynb` | `data/processed/retailrocket_sessions.parquet`, column `events` | 3 event types (`view`, `addtocart`, `transaction`); very repetitive sessions |
| `notebooks/benchmark_mkechinov.ipynb` | `data/processed/mkechinov_sessions.parquet`, column `enriched_events` | events like `view_electronics.smartphone`; `TOKEN_LEVEL = "category"` or `"action"` |

Both notebooks have the same structure and differ only in the settings cell.

## Run them
```
pip install -e .[benchmark]        # pandas, psutil, matplotlib, pyarrow, jinja2, ipykernel, sentence-transformers
jupyter lab notebooks/
```
Open a notebook, edit the **settings cell** if you want, *Run All*. The first run downloads the SBERT model (about 90 MB, Hugging Face name or a local folder in `SBERT_MODEL`). If the model cannot be loaded the notebook stops with a message; there is **no silent fallback** to another encoder. Ordering of the time: the quality part (sections 3 to 5) takes minutes, the scalability part (section 6) is the longest and can be switched off with `RUN_SCALABILITY = False`.

## Sections of each notebook
1. **Settings**: data path, outcome events, common settings (`K`, `N_QUALITY`, `SEEDS`, ...), per-approach settings.
2. **Load and prepare**: purchase events removed before clustering, length filter; three overview plots.
3. **Run the four approaches** on the same samples (3 seeds) and compute all the metrics.
4. **Look at the clusters** (first seed): map of the sessions, conversion by cluster, heat map of what defines each cluster, Markov chains per cluster, a real session per cluster, cluster cards.
5. **Numbers**: mean ± std over seeds, agreement between approaches (ARI), sensitivity to `k`.
6. **Scalability**: time and memory against N, scaling exponents, the memory wall of Stage 1.
7. **One-table summary**, then what can and cannot be claimed.
8. **Saved** in `notebooks/benchmark_results/<dataset>/`: CSV tables, `settings.json`, and every figure as PNG in `figures/`.

## What changed with respect to the first generic notebook
* No synthetic controls and no ARI against labels in the notebooks; only the real datasets.
* One notebook per dataset instead of one that switches dataset.
* SBERT is the real model; the bag-of-words stand-in is not used (only my test build used it to check that the notebooks run without internet).
* New plotting module `journey_analyzer/benchmark/plots.py` and loader `journey_analyzer/benchmark/data.py`, so the notebook cells stay short. Tests: `tests/test_benchmark_plots.py`.
* The earlier generic notebook was moved to `notebooks/archive/benchmark_generic_v1.ipynb`; the executed runs of June-December remain in `notebooks/runs/` as the record behind `docs/benchmark_runs.md`.

## Not verified by me
The real SBERT path (model download, encoding time, GPU use) could not be run where I work (no access to Hugging Face). Everything else was executed end to end on a 200,000-session sample of each dataset with a stand-in encoder.
