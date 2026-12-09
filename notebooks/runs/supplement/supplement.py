"""
Supplementary diagnostics for the real-data benchmark runs. NOT part of the notebook: it tests four questions the
first results raised. Uses the same pool, preprocessing, K, seeds and settings as the notebook runs.

 A. Does GSDMM split IDENTICAL sessions across clusters (explaining its negative silhouette on RetailRocket)?
    Does more Gibbs iterations (n_iter 30 -> 100 -> 300) change that?
 B. How predictive is "the session contains a cart event" of conversion in each pool (context for eta^2)?
 C. Is the near-zero conversion separation on Mkechinov a SAMPLE-SIZE problem (N=1500) or a REPRESENTATION
    problem (category-level tokens)?  -> N=20000 for the approaches that scale, and action-level tokens.
"""
import sys, time, os
import numpy as np, pandas as pd, pyarrow.parquet as pq

sys.path.insert(0, "/home/claude/proj/v0.2")
from journey_analyzer.benchmark import (APPROACHES, CommonReference, evaluate_result, outcome_separation, prepare_sessions,
                                        run_approach, size_profile, stability, term_matrix)
from journey_analyzer.semantic.sbert import SBERTEncoder, HashingEncoder

OUT = "/home/claude/runs_out/supplement"; os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
ENC = SBERTEncoder(encoder=HashingEncoder(384))
K, SEEDS = 5, [0, 1, 2]
PARAMS = {"alignment": dict(metric="normalized"), "transitions": dict(kgram_k=2, n_init=5),
          "gsdmm": dict(alpha=0.1, beta=0.1, n_iter=30, term_mode="both"), "sbert": dict(rle=True, window=None, encoder=ENC)}
MAX_N = {"alignment": 3000}
PATH = {"retailrocket": "/mnt/user-data/uploads/code/data/processed/retailrocket_sessions.parquet",
        "mkechinov": "/mnt/user-data/uploads/code/v0.2/notebooks/runs/data/mkechinov_pool_200k.parquet"}
COL = {"retailrocket": "events", "mkechinov": "enriched_events"}
OUTCOME = {"retailrocket": ("transaction", "purchase"), "mkechinov": ("purchase", "transaction")}
POOL_SIZE = {"retailrocket": 200_000, "mkechinov": None}      # exactly what the notebook runs used


def load_pool(ds):
    """Same loader as the notebook (uniform random share of each row group)."""
    pf = pq.ParquetFile(PATH[ds]); n_file = pf.metadata.num_rows
    share = 1.0 if POOL_SIZE[ds] is None else min(1.0, POOL_SIZE[ds] / n_file)
    pick = np.random.default_rng(0); raw = []
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=[COL[ds]])
        if share < 1.0:
            t = t.take(np.sort(pick.choice(t.num_rows, max(1, round(share * t.num_rows)), replace=False)))
        raw.extend([str(e).strip().lower() for e in s] for s in t.column(0).to_pylist())
    max_len = int(np.percentile([len(s) for s in raw], 99))
    return prepare_sessions(raw, OUTCOME[ds], True, 2, max_len)


def sample(pool, out, seed, n):
    idx = np.random.default_rng(seed).choice(len(pool), min(n, len(pool)), replace=False)
    return [pool[i] for i in idx], out[idx]


def split_share(S, labels):
    """Among sessions that occur at least twice exactly, the share whose identical copies were put in different clusters."""
    groups = {}
    for s, l in zip(S, labels):
        groups.setdefault(tuple(s), []).append(l)
    dup = [v for v in groups.values() if len(v) >= 2]
    n_dup = sum(len(v) for v in dup)
    split = [v for v in dup if len(set(v)) > 1]
    return {"dup_groups": len(dup), "sessions_in_dup_groups": n_dup / len(S),
            "dup_groups_split": len(split) / max(len(dup), 1), "sessions_in_split_groups": sum(len(v) for v in split) / max(n_dup, 1)}


report = []
for ds in ("retailrocket", "mkechinov"):
    pool, outc, kept = load_pool(ds)
    print(f"\n########## {ds}: pool {len(pool):,} sessions, conversion {outc.mean():.2%}", flush=True)

    # ---------------- B: cart as a predictor of conversion (whole pool) ----------------
    has_cart = np.array([any(e.split("_")[0] in ("cart", "addtocart") for e in s) for s in pool])
    B = {"dataset": ds, "pool": len(pool), "share_with_cart": has_cart.mean(),
         "P(convert|cart)": outc[has_cart].mean(), "P(convert|no cart)": outc[~has_cart].mean(),
         "eta2 of cart-vs-no-cart": outcome_separation(has_cart.astype(int), outc, 50, 0)["eta2"]}
    print("B:", {k: round(v, 4) if isinstance(v, float) else v for k, v in B.items()}, flush=True)
    report.append(("B_cart_predictor", B))

    # ---------------- A: duplicates split by clusters; GSDMM iterations ----------------
    S, out = sample(pool, outc, 0, 1500)
    ref, M = CommonReference(S, 600, 0), term_matrix(S)
    rows = []
    for a in APPROACHES:
        r = run_approach(a, S, K, 0, PARAMS[a], MAX_N)
        rows.append({"dataset": ds, "variant": a, **split_share(S, r.labels), **{k: v for k, v in evaluate_result(r, S, out, None, ref, matrix=M).items() if k in ("sil_kgram", "eta2_excess")}})
    for it in (100, 300):
        p = dict(PARAMS["gsdmm"], n_iter=it)
        t0 = time.time(); r = run_approach("gsdmm", S, K, 0, p, MAX_N)
        e = evaluate_result(r, S, out, None, ref, matrix=M)
        rows.append({"dataset": ds, "variant": f"gsdmm n_iter={it}", **split_share(S, r.labels), "sil_kgram": e["sil_kgram"],
                     "eta2_excess": e["eta2_excess"], "stability": stability("gsdmm", S, K, 0, p, MAX_N), "seconds": time.time() - t0})
    rows[3]["stability"] = np.nan
    A = pd.DataFrame(rows); print("A:\n", A.round(3).to_string(index=False), flush=True)
    A.to_csv(f"{OUT}/A_duplicates_{ds}.csv", index=False)

    # ---------------- C: larger N, and action-level tokens (Mkechinov) ----------------
    variants = {"as in notebook": (pool, None)}
    if ds == "mkechinov":
        variants["action-level tokens"] = ([[e.split("_")[0] for e in s] for s in pool], None)
    rowsC = []
    for vname, (P, _) in variants.items():
        for n, approaches in ((1500, list(APPROACHES)), (20000, ["transitions", "gsdmm", "sbert"])):
            for seed in SEEDS:
                S, out = sample(P, outc, seed, n)
                M = term_matrix(S) if n == 1500 else None
                ref = CommonReference(S, 600, seed) if n == 1500 else None
                for a in approaches:
                    r = run_approach(a, S, K, seed, PARAMS[a], MAX_N)
                    row = {"dataset": ds, "tokens": vname, "N": len(S), "seed": seed, "approach": a, "seconds": r.seconds,
                           **size_profile(r.labels), **outcome_separation(r.labels, out, 50, seed)}
                    if n == 1500:
                        row.update({k: v for k, v in evaluate_result(r, S, out, None, ref, matrix=M, seed=seed).items() if k in ("sil_lev", "sil_kgram", "pattern_lift")})
                    rowsC.append(row)
            print(f"  C done: {vname}, N={n}", flush=True)
    C = pd.DataFrame(rowsC); C.to_csv(f"{OUT}/C_size_and_tokens_{ds}.csv", index=False)
    g = C.groupby(["tokens", "N", "approach"], sort=False)[["k_found", "eta2", "eta2_random_p95", "eta2_excess", "sil_kgram", "pattern_lift"]].mean()
    print("C (mean over 3 seeds):\n", g.round(3).to_string(), flush=True)

pd.DataFrame([dict(kind=k, **v) for k, v in report]).to_csv(f"{OUT}/B_cart_predictor.csv", index=False)
print("SUPPLEMENT DONE", flush=True)
