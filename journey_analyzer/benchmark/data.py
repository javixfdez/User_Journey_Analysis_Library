"""
data.py - Load the sessions of a dataset for the benchmark.

The processed datasets are parquet files with one row per session and a column holding the LIST of events of
that session. They can be big (Mkechinov: 13.8 million sessions, 887 MB), so the file is read one row group at a
time and only a uniform random share of each group is kept: memory stays bounded and the sample is unbiased.
"""
from typing import Callable, List, Optional, Sequence

import numpy as np

__all__ = ["load_parquet_sessions"]


def load_parquet_sessions(path, column: str, pool_size: Optional[int] = 200_000, seed: int = 0,
                          transform: Optional[Callable[[str], str]] = None, verbose: bool = True) -> List[List[str]]:
    """
    Read the sessions (lists of event strings, lower-cased and stripped) from a parquet file.

    path       : parquet file.
    column     : name of the column that holds the list of events.
    pool_size  : about how many sessions to keep (a uniform random share of the file). None = all of them.
    transform  : optional function applied to every event, e.g. `lambda e: e.split("_")[0]` to keep only the action.
    """
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    n_file = pf.metadata.num_rows
    share = 1.0 if pool_size is None else min(1.0, pool_size / max(n_file, 1))
    pick = np.random.default_rng(seed)
    out: List[List[str]] = []
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=[column])
        if share < 1.0 and t.num_rows:
            t = t.take(np.sort(pick.choice(t.num_rows, max(1, round(share * t.num_rows)), replace=False)))
        for s in t.column(0).to_pylist():
            ev = [str(e).strip().lower() for e in s]
            out.append([transform(e) for e in ev] if transform else ev)
        del t
    if verbose:
        print(f"file: {n_file:,} sessions | loaded: {len(out):,} (random share {share:.1%})")
    return out
