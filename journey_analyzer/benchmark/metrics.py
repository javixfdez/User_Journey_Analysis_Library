"""
metrics.py - The benchmark metrics (see docs/benchmark_metrics.md for what and why).

Everything here takes plain inputs (sessions = lists of event strings, labels = integer
arrays) and treats the four approaches identically, so no number depends on which
method produced the clusters.

Groups
------
    prepare_sessions        shared preprocessing (outcome events removed BEFORE clustering)
    CommonReference         silhouette of ANY clustering in two shared distance spaces
    stability               agreement of two clusterings of overlapping subsamples
    outcome_separation      eta^2 of "converted" explained by the clusters vs random labels
    representativeness      do the example sessions describe their cluster? (vs random members)
    pattern_sharpness       share of a cluster containing its distinctive patterns (saturates on tiny vocabularies)
    pattern_lift            the same minus the share in all sessions: what makes a cluster different
    cluster_cards           per-cluster table for reading: size, conversion, patterns, entry, drop-off
    agreement_matrix        ARI between approaches
    fit_exponent            log-log slope of time / memory against N
    evaluate_result         all quality and interpretability numbers of one run, as one dict
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..alignment.aligner import BaselineAligner
from ..alignment.distance import normalized_levenshtein_distance
from ..alignment.kmedoids import silhouette_score_from_distances
from ..evaluation import adjusted_rand_index
from ..semantic.describe import distinctive_terms
from ..semantic.rendering import session_tokens
from ..semantic.terms import build_term_matrix, make_terms
from ..transitions.markov import conversion_probability  # noqa: F401  (documented dependency)
from ..transitions.model import TransitionModel
from ..transitions.tokens import START
from .runner import Result, run_approach

__all__ = ["prepare_sessions", "CommonReference", "stability", "outcome_separation", "representativeness",
           "pattern_sharpness", "pattern_lift", "cluster_cards", "agreement_matrix", "fit_exponent", "evaluate_result",
           "size_profile", "term_matrix"]


# ---------------------------------------------------------------------------
# Shared preprocessing
# ---------------------------------------------------------------------------
def _is_outcome(event: str, outcomes: Sequence[str]) -> bool:
    """'purchase' and 'purchase_electronics.smartphone' both count as the outcome 'purchase'."""
    return any(event == o or event.startswith(o + "_") for o in outcomes)


def prepare_sessions(sequences: Sequence[Sequence[str]], outcome_events: Sequence[str] = ("purchase", "transaction"),
                     strip_outcome: bool = True, min_len: int = 2, max_len: Optional[int] = None
                     ) -> Tuple[List[List[str]], np.ndarray, np.ndarray]:
    """
    The preprocessing every approach shares.

    Returns (sessions, outcome, kept) where
      sessions : the sessions to cluster. With strip_outcome=True the outcome events are
                 REMOVED, so no approach can read the answer it is later scored on.
      outcome  : 1 if the ORIGINAL session contained an outcome event, else 0.
      kept     : indices of the original sessions that survived the length filter
                 (length measured after stripping; sessions shorter than min_len or longer
                 than max_len are dropped, for every approach alike).
    """
    out, flags, kept = [], [], []
    for i, s in enumerate(sequences):
        s = list(s)
        has = any(_is_outcome(e, outcome_events) for e in s)
        t = [e for e in s if not _is_outcome(e, outcome_events)] if strip_outcome else s
        if len(t) < min_len or (max_len is not None and len(t) > max_len):
            continue
        out.append(t); flags.append(int(has)); kept.append(i)
    return out, np.asarray(flags, dtype=int), np.asarray(kept, dtype=int)


def size_profile(labels: np.ndarray) -> Dict[str, float]:
    """Number of clusters found and the share of the largest and smallest one."""
    sizes = np.bincount(np.asarray(labels))
    sizes = sizes[sizes > 0]
    return {"k_found": int(len(sizes)), "largest_share": float(sizes.max() / sizes.sum()),
            "smallest_share": float(sizes.min() / sizes.sum())}


# ---------------------------------------------------------------------------
# Quality: silhouette in a common space
# ---------------------------------------------------------------------------
class CommonReference:
    """
    Two distance matrices on ONE random subsample, used to score every clustering alike.

    A method's own silhouette lives in its own geometry (edit distance, term counts,
    embeddings) and cannot be ranked against another's. Here every clustering is
    re-scored with (a) normalized Levenshtein, which favours Stage 1, and (b) cosine
    on k-gram counts, which favours Stage 2. A method that does well in both is robust.
    Cost: sample_size^2 / 2 edit distances, computed once and reused for every approach.
    """

    def __init__(self, sequences: Sequence[Sequence[str]], sample_size: int = 800, seed: int = 0, kgram_k: int = 2):
        n = len(sequences)
        self.idx = np.sort(np.random.default_rng(seed).choice(n, size=min(n, sample_size), replace=False))
        sub = [list(sequences[i]) for i in self.idx]
        self.D_lev = BaselineAligner(metric="normalized").fit_distance_matrix(sub)
        self.D_kgram = TransitionModel(k=kgram_k, metric="cosine").fit_kgrams(sub).fit_distance_matrix()

    def silhouette(self, labels: np.ndarray) -> Dict[str, float]:
        lab = np.asarray(labels)[self.idx]
        if len(np.unique(lab)) < 2:                      # silhouette needs at least 2 clusters in the sample
            return {"sil_lev": float("nan"), "sil_kgram": float("nan")}
        return {"sil_lev": float(silhouette_score_from_distances(self.D_lev, lab)),
                "sil_kgram": float(silhouette_score_from_distances(self.D_kgram, lab))}


# ---------------------------------------------------------------------------
# Quality: stability
# ---------------------------------------------------------------------------
def stability(name: str, sequences: Sequence[Sequence[str]], k: int, seed: int = 0,
              params: Optional[Dict[str, Any]] = None, max_n: Optional[Dict[str, Optional[int]]] = None,
              frac: float = 0.8) -> float:
    """
    Cluster two random subsamples of `frac` of the sessions (they overlap by at least
    2*frac-1) with different clustering seeds, and return the ARI of the two labelings on
    the sessions they share. About 1 = the clusters do not depend on the sample;
    about 0 = they do. NaN if either run failed.
    """
    n = len(sequences)
    rng = np.random.default_rng(seed)
    m = int(round(frac * n))
    a, b = np.sort(rng.choice(n, m, replace=False)), np.sort(rng.choice(n, m, replace=False))
    ra = run_approach(name, [sequences[i] for i in a], k, seed, params, max_n)
    rb = run_approach(name, [sequences[i] for i in b], k, seed + 1, params, max_n)
    if not (ra.ok and rb.ok):
        return float("nan")
    pos_a, pos_b = {int(i): p for p, i in enumerate(a)}, {int(i): p for p, i in enumerate(b)}
    shared = sorted(set(pos_a) & set(pos_b))
    return float(adjusted_rand_index(ra.labels[[pos_a[i] for i in shared]], rb.labels[[pos_b[i] for i in shared]]))


# ---------------------------------------------------------------------------
# Quality: does the clustering carry meaning about the outcome?
# ---------------------------------------------------------------------------
def _eta2(labels: np.ndarray, y: np.ndarray) -> float:
    """Share of the variance of y explained by the groups (between-group SS / total SS)."""
    total = float(((y - y.mean()) ** 2).sum())
    if total == 0:
        return float("nan")
    counts = np.bincount(labels).astype(float)
    sums = np.bincount(labels, weights=y)
    keep = counts > 0
    between = float((sums[keep] ** 2 / counts[keep]).sum() - len(y) * y.mean() ** 2)
    return between / total


def outcome_separation(labels: np.ndarray, outcome: np.ndarray, n_random: int = 50, seed: int = 0) -> Dict[str, float]:
    """
    eta^2 of the 0/1 outcome explained by the clusters, next to the same number for
    random labels with the SAME cluster sizes (permutations). Many small clusters give a
    positive eta^2 even at random, so a method counts only by how far it exceeds the
    baseline: `excess` = eta2 - random_mean. `random_p95` is the 95th percentile of the baseline.
    """
    labels, y = np.asarray(labels), np.asarray(outcome, dtype=float)
    eta = _eta2(labels, y)
    rng = np.random.default_rng(seed)
    base = np.array([_eta2(rng.permutation(labels), y) for _ in range(n_random)])
    return {"eta2": eta, "eta2_random": float(np.nanmean(base)), "eta2_random_p95": float(np.nanpercentile(base, 95)),
            "eta2_excess": eta - float(np.nanmean(base))}


# ---------------------------------------------------------------------------
# Interpretability
# ---------------------------------------------------------------------------
def representativeness(sequences: Sequence[Sequence[str]], labels: np.ndarray, examples: List[List[int]],
                       seed: int = 0, max_members: int = 150, n_random: int = 5) -> Dict[str, float]:
    """
    How well does the cluster's REPRESENTATIVE session (the first example, the one shown on
    the cluster card) describe its members?  Mean normalized Levenshtein distance from the
    cluster's sessions to it (lower = better), averaged over clusters weighted by size, next to
    the same number for a RANDOM member (average over `n_random` random picks per cluster).

    Why only the first example: the other examples are the next-closest to the centre, so
    they are near-duplicates of it; scoring "nearest of 3" would punish that redundancy and
    make examples look worse than random picks. Why a random-member baseline: a short cluster
    gives small distances whatever the representative is.
    Caveat: Stage 1's representative is the medoid, which minimizes exactly this distance
    by construction, so Stage 1 has an advantage here (state it when reporting).
    Up to `max_members` sessions per cluster are used, to bound the cost.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    num_ex = num_rnd = tot = 0.0
    for c, ex in enumerate(examples):
        members = np.flatnonzero(labels == c)
        if len(members) == 0 or not ex:
            continue
        probe = members if len(members) <= max_members else rng.choice(members, max_members, replace=False)
        mean_d = lambda j: float(np.mean([normalized_levenshtein_distance(sequences[i], sequences[j]) for i in probe]))
        d_ex = mean_d(ex[0])
        d_rnd = float(np.mean([mean_d(j) for j in rng.choice(members, min(n_random, len(members)), replace=False)]))
        num_ex += d_ex * len(members); num_rnd += d_rnd * len(members); tot += len(members)
    if tot == 0:
        return {"repr_dist": float("nan"), "repr_dist_random": float("nan")}
    return {"repr_dist": num_ex / tot, "repr_dist_random": num_rnd / tot}


def term_matrix(sequences: Sequence[Sequence[str]], term_mode: str = "both"):
    """Same event + pair terms for every approach (the descriptors must not depend on the method)."""
    return build_term_matrix([make_terms(session_tokens(s), term_mode) for s in sequences])


def pattern_sharpness(sequences: Sequence[Sequence[str]], labels: np.ndarray, top_n: int = 3,
                      matrix=None, lift: bool = False) -> float:
    """
    Mean share of a cluster's sessions that contain the cluster's `top_n` most distinctive
    patterns (events or event pairs, c-TF-IDF), weighted by cluster size. Caveat: it favours
    methods that cluster on terms, so read it together with `representativeness`.

    lift=False : the raw share ("pattern_sharpness"). WARNING: it SATURATES when the
                 vocabulary is tiny. On RetailRocket (3 event types) every cluster's top
                 patterns are "view" and "view > view", present in about 100% of ALL sessions,
                 so the score is about 1 for any clustering, good or random.
    lift=True  : share in the cluster MINUS share in all sessions ("pattern_lift"), in
                 percentage points. A pattern present everywhere has lift 0, so this
                 measures what makes a cluster DIFFERENT. Use this one to compare methods.
    """
    labels = np.asarray(labels)
    X, vocab = matrix if matrix is not None else term_matrix(sequences)
    terms = distinctive_terms(X, vocab, labels, top_n)
    sizes = np.bincount(labels)
    gain = (lambda t: t["in_cluster"] - t["overall"]) if lift else (lambda t: t["in_cluster"])
    vals = [(np.mean([gain(t) for t in terms[c]]), sizes[c]) for c in range(len(sizes)) if terms[c] and sizes[c]]
    if not vals:
        return float("nan")
    return float(sum(v * s for v, s in vals) / sum(s for _, s in vals))


def pattern_lift(sequences: Sequence[Sequence[str]], labels: np.ndarray, top_n: int = 3, matrix=None) -> float:
    """`pattern_sharpness(..., lift=True)`: how much more often than average a cluster's distinctive patterns occur in it."""
    return pattern_sharpness(sequences, labels, top_n, matrix, lift=True)


def _short(session: Sequence[str], n: int = 8) -> str:
    return " > ".join(list(session)[:n]) + (" > ..." if len(session) > n else "")


def cluster_cards(res: Result, sequences: Sequence[Sequence[str]], outcome: Optional[np.ndarray] = None,
                  event_map: Optional[Callable[[Sequence[str]], Sequence[str]]] = None,
                  cart_action: str = "cart", top_patterns: int = 3):
    """
    One row per cluster, built the SAME way for every approach:
    size, conversion rate, distinctive patterns, top entry event, top drop-off event,
    P(reach cart) from the cluster's Markov chain, and an example session.

    event_map : session -> session for the Markov part (e.g. keep only the action:
                lambda s: [e.split("_")[0] for e in s]); the patterns and examples use the
                original events. Without it, the chain is fitted on the raw events.
    outcome   : 0/1 per session for the conversion rate (None -> column omitted).
    """
    import pandas as pd
    if not res.ok:
        raise ValueError(f"No clustering to describe (status: {res.status}).")
    labels = res.labels
    seqs = [list(s) for s in sequences]
    mapped = seqs if event_map is None else [list(event_map(s)) for s in seqs]
    tm = TransitionModel(k=2).fit_kgrams(mapped).assign_labels(labels).fit_markov_chain()
    X, vocab = term_matrix(seqs)
    terms = distinctive_terms(X, vocab, labels, top_patterns)
    rows = []
    for c in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == c)
        if len(members) == 0:
            continue
        entry, drop = tm.entry_probabilities(c), tm.dropoff_rates(c)
        top_entry = max(entry, key=entry.get)
        top_drop = max(drop, key=drop.get)
        reach = tm.conversion_probability(cart_action, c).get(START, float("nan")) if cart_action in tm.states else float("nan")
        row = {"cluster": c, "size": len(members), "share": len(members) / len(seqs)}
        if outcome is not None:
            row["conversion"] = float(np.mean(np.asarray(outcome)[members]))
        row.update({"patterns": "; ".join(f"{t['term']} ({t['in_cluster']:.0%})" for t in terms[c]),
                    "top_entry": f"{top_entry} ({entry[top_entry]:.0%})",
                    "top_dropoff": f"{top_drop} ({drop[top_drop]:.0%})",
                    "p_reach_cart": reach,
                    "example": _short(seqs[res.examples[c][0]]) if c < len(res.examples) and res.examples[c] else ""})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Comparing approaches and scaling
# ---------------------------------------------------------------------------
def agreement_matrix(results: Dict[str, Result]):
    """ARI between the labelings of every pair of approaches that ran (same sessions). 1 = same grouping."""
    import pandas as pd
    names = [n for n, r in results.items() if r.ok]
    M = pd.DataFrame(np.nan, index=names, columns=names)
    for a in names:
        for b in names:
            M.loc[a, b] = 1.0 if a == b else adjusted_rand_index(results[a].labels, results[b].labels)
    return M


def fit_exponent(grid, column: str = "seconds", min_value: float = 0.0):
    """
    Slope of log(column) against log(N) for each approach, using the rows that ran.
    About 1 = linear growth, about 2 = quadratic. Needs at least 3 sizes per approach;
    otherwise NaN.

    min_value : rows with column <= min_value are ignored. Use it for `peak_rss_mb`: a delta
                of a few KB is allocator noise (memory the process already held is reused),
                not a measurement, and fitting it gives meaningless slopes. Use ~1.0 (MB).
                `structure_mb` is computed from shapes and has no such limit.
    """
    import pandas as pd
    out = {}
    for name, g in grid.groupby("approach"):
        g = g[(g["status"] == "ok") & (g[column] > min_value)] if column in g else g.iloc[0:0]
        out[name] = float(np.polyfit(np.log(g["N"]), np.log(g[column]), 1)[0]) if len(g) >= 3 else float("nan")
    return pd.Series(out, name=f"exponent[{column}]")


def evaluate_result(res: Result, sequences: Sequence[Sequence[str]], outcome: Optional[np.ndarray] = None,
                    truth: Optional[np.ndarray] = None, reference: Optional[CommonReference] = None,
                    matrix=None, n_random: int = 50, seed: int = 0) -> Dict[str, Any]:
    """
    Every quality and interpretability number of ONE run, as a flat dict (one table row).

    truth     : true group labels (synthetic controls only) -> ari_truth
    outcome   : 0/1 conversion -> eta2*, columns
    reference : a CommonReference built on the SAME sessions -> sil_lev, sil_kgram
    matrix    : precomputed term matrix (term_matrix) to share between approaches
    Stability needs re-running the approach, so it is computed by `stability()` separately.
    """
    row: Dict[str, Any] = {"approach": res.approach, "status": res.status}
    if not res.ok:
        return row
    row.update(size_profile(res.labels))
    if truth is not None:
        row["ari_truth"] = float(adjusted_rand_index(truth, res.labels))
    if reference is not None:
        row.update(reference.silhouette(res.labels))
    if outcome is not None:
        row.update(outcome_separation(res.labels, outcome, n_random, seed))
    row.update(representativeness(sequences, res.labels, res.examples, seed))
    row["pattern_sharpness"] = pattern_sharpness(sequences, res.labels, matrix=matrix)
    row["pattern_lift"] = pattern_lift(sequences, res.labels, matrix=matrix)
    return row
