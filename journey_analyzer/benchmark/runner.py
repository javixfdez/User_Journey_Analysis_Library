"""
runner.py - Run the four approaches under the SAME interface and measure their cost.

Every approach is wrapped in an "adapter" with one signature:
    adapter(sequences, k, seed, params) -> (labels, stage_timings, examples, structure_mb)
so the benchmark treats Stage 1, Stage 2 and Stage 3 identically. `run_approach` adds the
measurements (wall time, peak memory) and turns a MemoryError into a recorded RESULT:
a method that cannot run at some N is a finding, not a missing value.

Approaches
----------
    alignment    Stage 1  normalized Levenshtein -> N x N matrix -> PAM (k-medoids)
    transitions  Stage 2  2-gram counts -> spherical k-means (no matrix)
    gsdmm        Stage 3a event + pair terms -> GSDMM (k = upper bound)
    sbert        Stage 3b session as a sentence -> SBERT -> spherical k-means (no matrix)

MEASURING MEMORY
----------------
`measure` polls the resident memory (RSS) of the process every 10 ms from a thread and
reports the highest value minus the value just before the run. This sees everything the
process holds (NumPy, SciPy and also PyTorch, which Python-only tools such as
tracemalloc do not see). Limits: a spike shorter than 10 ms can be missed, and memory
that Python keeps after a previous run lowers the next run's delta, so for clean numbers
run the scalability grid in a fresh kernel and in increasing N. The analytic
`structure_mb` (size of the largest object) is reported next to it as a cross-check.
"""

import gc
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:                                   # optional dependency: without it, memory is reported as NaN
    import psutil
except ImportError:                    # pragma: no cover
    psutil = None

from ..alignment.aligner import BaselineAligner
from ..semantic.describe import exemplar_indices
from ..semantic.model import SemanticNLPModel
from ..semantic.sbert import SBERTEncoder
from ..transitions.model import TransitionModel

__all__ = ["APPROACHES", "Result", "measure", "run_approach", "scalability_grid", "DEFAULT_MAX_N"]

APPROACHES: Dict[str, str] = {
    "alignment": "S1 Levenshtein + PAM",
    "transitions": "S2 k-grams + k-means",
    "gsdmm": "S3a GSDMM (STTM)",
    "sbert": "S3b SBERT + k-means",
}
# Stage 1 is quadratic in N and pure Python: cap it so a notebook does not run for hours.
DEFAULT_MAX_N: Dict[str, Optional[int]] = {"alignment": 3000}
N_EXAMPLES = 3                         # example sessions kept per cluster (common currency for interpretability)


# ---------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------
class _PeakRSS(threading.Thread):
    """Background thread that remembers the highest resident memory it has seen."""

    def __init__(self, interval: float = 0.01):
        super().__init__(daemon=True)
        self._proc, self._interval, self._stop_flag = psutil.Process(), interval, threading.Event()
        self.baseline = self.peak = self._proc.memory_info().rss

    def run(self) -> None:
        while not self._stop_flag.is_set():
            self.peak = max(self.peak, self._proc.memory_info().rss)
            time.sleep(self._interval)

    def stop(self) -> float:
        self._stop_flag.set(); self.join()
        self.peak = max(self.peak, self._proc.memory_info().rss)
        return (self.peak - self.baseline) / 1e6


def measure(fn: Callable[[], Any]) -> Tuple[Any, float, float]:
    """Run fn(); return (its result, wall seconds, peak extra memory in MB or NaN without psutil)."""
    gc.collect()
    sampler = _PeakRSS() if psutil is not None else None
    if sampler:
        sampler.start()
    t0 = time.perf_counter()
    try:
        out = fn()
    finally:
        seconds = time.perf_counter() - t0
        peak = sampler.stop() if sampler else float("nan")
    return out, seconds, peak


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class Result:
    approach: str
    status: str = "ok"                       # "ok" | "MemoryError" | "skipped (N > cap)"
    n_sessions: int = 0
    labels: Optional[np.ndarray] = None
    seconds: float = float("nan")            # wall time of the whole pipeline
    timings: Dict[str, float] = field(default_factory=dict)   # per step
    peak_rss_mb: float = float("nan")
    structure_mb: float = float("nan")       # analytic size of the largest object
    examples: List[List[int]] = field(default_factory=list)   # indices of example sessions per cluster
    params: Dict[str, Any] = field(default_factory=dict)
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.labels is not None

    @property
    def n_clusters_found(self) -> int:
        return int(len(np.unique(self.labels))) if self.labels is not None else 0


# ---------------------------------------------------------------------------
# Adapters: one per approach, same return shape
# ---------------------------------------------------------------------------
def _alignment(seqs, k, seed, p):
    t: Dict[str, float] = {}
    al = BaselineAligner(metric=p.get("metric", "normalized"), max_matrix_gb=p.get("max_matrix_gb", 4.0))
    t0 = time.perf_counter(); D = al.fit_distance_matrix(seqs); t["distance"] = time.perf_counter() - t0
    t0 = time.perf_counter(); al.extract_prototypes(k, random_state=seed); t["cluster"] = time.perf_counter() - t0
    labels = al.labels_
    # examples: the medoid and the members closest to it (the medoid is at distance 0)
    ex = []
    for c, m in enumerate(al.medoids_):
        members = np.flatnonzero(labels == c)
        ex.append(members[np.argsort(D[m, members], kind="stable")][:N_EXAMPLES].tolist())
    return labels, t, ex, D.nbytes / 1e6


def _transitions(seqs, k, seed, p):
    t: Dict[str, float] = {}
    tm = TransitionModel(k=p.get("kgram_k", 2), metric=p.get("metric", "cosine"))
    t0 = time.perf_counter(); tm.fit_kgrams(seqs); t["represent"] = time.perf_counter() - t0
    t0 = time.perf_counter(); tm.cluster(k, "kmeans", n_init=p.get("n_init", 5), random_state=seed)
    t["cluster"] = time.perf_counter() - t0
    X = tm.kgram_matrix
    ex = [a.tolist() for a in exemplar_indices(X, tm.labels_, N_EXAMPLES)]
    return tm.labels_, t, ex, (X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) / 1e6


def _semantic(method):
    def run(seqs, k, seed, p):
        enc = p.get("encoder") if method == "sbert" else None
        if method == "sbert" and enc is None:
            enc = SBERTEncoder()
        sm = SemanticNLPModel(encoder=enc, window=p.get("window"), rle=p.get("rle", method == "sbert"),
                              term_mode=p.get("term_mode", "both"))
        sm.fit_texts(seqs)
        extra = {a: p[a] for a in ("alpha", "beta", "n_iter") if a in p} if method == "gsdmm" else {}
        sm.cluster(k, method, random_state=seed, **extra)
        t = dict(sm.timings_)
        t["represent"] = t.pop("texts")
        ex = [c["example_indices"] for c in sm.describe(top_n=1, n_examples=N_EXAMPLES)]
        if method == "sbert":
            size = sm.embeddings.nbytes / 1e6
        else:
            X = sm._X
            size = (X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) / 1e6
        return sm.labels_, t, ex, size
    return run


_ADAPTERS: Dict[str, Callable] = {"alignment": _alignment, "transitions": _transitions,
                                  "gsdmm": _semantic("gsdmm"), "sbert": _semantic("sbert")}


def run_approach(name: str, sequences: Sequence[Sequence[str]], k: int, seed: int = 0,
                 params: Optional[Dict[str, Any]] = None, max_n: Optional[Dict[str, Optional[int]]] = None) -> Result:
    """
    Cluster `sequences` into `k` groups with one approach and measure it.

    params : settings of THIS approach (see the adapters; unknown keys are ignored).
    max_n  : {approach: cap}. Above the cap the run is skipped and recorded as such.
    A MemoryError (for example Stage 1's memory guard) is recorded as status "MemoryError".
    """
    if name not in _ADAPTERS:
        raise ValueError(f"approach must be one of {list(_ADAPTERS)}.")
    params = dict(params or {})
    seqs = [list(s) for s in sequences]
    res = Result(approach=name, n_sessions=len(seqs), params={a: b for a, b in params.items() if a != "encoder"})
    caps = DEFAULT_MAX_N if max_n is None else max_n
    if caps.get(name) is not None and len(seqs) > caps[name]:
        res.status = "skipped (N > cap)"
        return res
    if name == "sbert":
        enc = params.get("encoder")
        if enc is None:
            enc = params["encoder"] = SBERTEncoder()
        enc.load() if hasattr(enc, "load") else None            # one-off model load stays OUT of the measured time
        res.note = f"encoder load {getattr(enc, 'load_seconds_', 0.0):.1f}s (not included in seconds)"
    try:
        (labels, timings, examples, structure), seconds, peak = measure(lambda: _ADAPTERS[name](seqs, k, seed, params))
    except MemoryError as e:
        res.status, res.note = "MemoryError", str(e)[:200]
        return res
    res.labels, res.timings, res.examples, res.structure_mb = np.asarray(labels), timings, examples, structure
    res.seconds, res.peak_rss_mb = seconds, peak
    return res


# ---------------------------------------------------------------------------
# Scalability grid
# ---------------------------------------------------------------------------
def scalability_grid(pool: Sequence[Sequence[str]], sizes: Sequence[int], k: int, seed: int = 0,
                     approaches: Optional[Sequence[str]] = None, params: Optional[Dict[str, Dict[str, Any]]] = None,
                     max_n: Optional[Dict[str, Optional[int]]] = None, repeats: int = 1, verbose: bool = True):
    """
    Time and memory of each approach on growing random subsets of `pool`.

    The subsets are NESTED (the first N of one random permutation), so only N changes
    between rows. With repeats > 1 the median time is reported. Returns a DataFrame with
    one row per (approach, N): status, seconds, stage times (t_*), peak_rss_mb,
    structure_mb, distinct_share (share of distinct sessions: SBERT encodes each distinct
    text once, so its cost depends on duplicates).
    """
    import pandas as pd
    approaches = list(approaches or APPROACHES)
    params = params or {}
    order = np.random.default_rng(seed).permutation(len(pool))
    rows = []
    for n in sizes:
        if n > len(pool):
            continue
        sub = [list(pool[i]) for i in order[:n]]
        distinct = len({tuple(s) for s in sub}) / n
        for name in approaches:
            runs = [run_approach(name, sub, k, seed + r, params.get(name), max_n) for r in range(max(1, repeats))]
            ok = [r for r in runs if r.ok]
            row = {"approach": name, "N": n, "status": runs[0].status if not ok else "ok", "distinct_share": distinct}
            if ok:
                row["seconds"] = float(np.median([r.seconds for r in ok]))
                row["peak_rss_mb"] = float(np.median([r.peak_rss_mb for r in ok]))
                row["structure_mb"] = ok[0].structure_mb
                for key in ok[0].timings:
                    row[f"t_{key}"] = float(np.median([r.timings.get(key, np.nan) for r in ok]))
            rows.append(row)
            if verbose:
                print(f"N={n:>7,} {name:12s} {row['status']:20s}" +
                      (f" {row['seconds']:8.2f}s  {row['peak_rss_mb']:8.1f} MB" if ok else ""))
    return pd.DataFrame(rows)
