"""Execute a patched COPY of notebooks/benchmark.ipynb on a real dataset (staged parquet files). Every replacement is asserted."""
import sys, time, nbformat
from nbconvert.preprocessors import ExecutePreprocessor

dataset = sys.argv[1]
NB_DIR = "/home/claude/proj/v0.2/notebooks"
OUT = "/home/claude/runs_out"
PATHS = {"retailrocket": "/mnt/user-data/uploads/code/data/processed/retailrocket_sessions.parquet",
         "mkechinov": "/mnt/user-data/uploads/code/v0.2/notebooks/runs/data/mkechinov_pool_200k.parquet"}
OLD = {"retailrocket": "../../data/processed/retailrocket_sessions.parquet",
       "mkechinov": "../../data/processed/mkechinov_sessions.parquet"}
nb = nbformat.read(f"{NB_DIR}/benchmark.ipynb", 4)
def sub(src, old, new):
    assert src.count(old) == 1, f"patch target not found exactly once: {old!r}"
    return src.replace(old, new)
n = 0
for c in nb.cells:
    if c.cell_type == "code" and 'DATASET = "synthetic"' in c.source:
        s = c.source
        s = sub(s, 'DATASET = "synthetic"', f'DATASET = "{dataset}"')
        s = sub(s, "N_GRID     = [250, 500, 1000, 2000, 4000]", "N_GRID     = [500, 1000, 2000, 4000, 8000, 16000, 32000]")
        s = sub(s, OLD[dataset], PATHS[dataset])
        s = sub(s, 'OUT_DIR    = Path("benchmark_results") / DATASET', f'OUT_DIR    = Path("{OUT}/{dataset}")')
        if dataset == "mkechinov":
            s = sub(s, "POOL_SIZE  = 200_000", "POOL_SIZE  = None   ")   # the staged file already IS the 200k random pool
        c.source = s; n += 1
assert n == 1
t0 = time.time()
try:
    ExecutePreprocessor(timeout=6000, kernel_name="python3").preprocess(nb, {"metadata": {"path": NB_DIR}}); status = "ok"
except Exception as e:
    status = "FAILED: " + str(e)[-2000:]
nbformat.write(nb, f"{OUT}/benchmark_{dataset}.ipynb")
print(f"{dataset}: {status} in {time.time()-t0:.0f}s", flush=True)
