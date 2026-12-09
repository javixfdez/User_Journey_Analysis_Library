"""GSDMM at n_iter=300 on the same samples/seeds as the notebook runs (N=1500, K=5), next to the notebook's n_iter=30."""
import sys; sys.path.insert(0, "/home/claude/proj/v0.2")
exec(open("/home/claude/runs_out/supplement.py").read().split("report = []")[0])
from journey_analyzer.semantic import SemanticNLPModel
rows = []
for ds in ("retailrocket", "mkechinov"):
    pool, outc, _ = load_pool(ds)
    for seed in SEEDS:
        S, out = sample(pool, outc, seed, 1500)
        ref, M = CommonReference(S, 600, seed), term_matrix(S)
        for it in (30, 300):
            p = dict(PARAMS["gsdmm"], n_iter=it)
            r = run_approach("gsdmm", S, K, seed, p, MAX_N)
            e = evaluate_result(r, S, out, None, ref, matrix=M, seed=seed)
            rows.append({"dataset": ds, "n_iter": it, "seed": seed, "k_found": e["k_found"], "sil_lev": e["sil_lev"], "sil_kgram": e["sil_kgram"],
                         "stability": stability("gsdmm", S, K, seed, p, MAX_N), "eta2_excess": e["eta2_excess"],
                         "pattern_lift": e["pattern_lift"], "seconds": r.seconds})
        print(ds, seed, flush=True)
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/D_gsdmm_iterations.csv", index=False)
g = D.groupby(["dataset", "n_iter"])[["k_found", "sil_lev", "sil_kgram", "stability", "eta2_excess", "pattern_lift", "seconds"]]
print(pd.concat([g.mean().round(3).add_suffix(" m"), g.std().round(3).add_suffix(" sd")], axis=1).T.to_string())
print("DONE2")
