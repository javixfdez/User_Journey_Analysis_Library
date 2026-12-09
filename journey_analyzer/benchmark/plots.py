"""
plots.py - The pictures of the benchmark notebooks, kept out of the notebooks so those stay short.

Every function takes plain inputs (sessions = lists of event strings, `results` = {approach: Result}
from `run_approach`) and draws ONE figure. They need matplotlib only (`pip install matplotlib`).

Reading guide
-------------
    plot_overview            what the data looks like (session length, events, conversion by length)
    session_map              2-D coordinates of the sessions, the SAME for every approach
    plot_cluster_maps        the sessions on that map, coloured by each approach's clusters
    plot_cluster_summary     per cluster: how many sessions, how many convert
    plot_cluster_profile     per cluster: which events / event pairs are typical (heat map)
    plot_transition_flow     per cluster: where users go after each event (Markov chain, heat maps)
    print_examples           one real example session per cluster
    plot_metric_bars         the quality metrics, one dot per seed
    plot_k_sweep             the same metrics for several k
    plot_agreement           do two approaches group the sessions alike? (ARI)
    plot_scalability         time and memory against the number of sessions
    build_scorecard          one small table with the headline number of every axis
    set_output_dir           also save every figure as a PNG (for the paper)

Colours are colour-blind safe (Okabe-Ito). The colour of a cluster only means "cluster number, largest
first" inside ONE panel; it is not comparable between panels.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..transitions.model import TransitionModel
from ..transitions.tokens import END, START
from .metrics import fit_exponent, term_matrix
from .runner import Result

__all__ = ["CLUSTER_COLORS", "APPROACH_COLORS", "SHORT", "plot_overview", "session_map", "plot_cluster_maps",
           "plot_cluster_summary", "plot_cluster_profile", "plot_transition_flow", "print_examples",
           "plot_metric_bars", "plot_k_sweep", "plot_agreement", "plot_scalability", "build_scorecard",
           "style_scorecard", "METRIC_HELP", "set_output_dir"]

CLUSTER_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442", "#999999",
                  "#8C564B", "#222222"]
APPROACH_COLORS = {"alignment": "#0072B2", "transitions": "#E69F00", "gsdmm": "#009E73", "sbert": "#CC79A7"}
SHORT = {"alignment": "S1", "transitions": "S2", "gsdmm": "S3a", "sbert": "S3b"}

# One line per metric: what it is and which direction is better (used as panel titles and in the scorecard)
METRIC_HELP = {
    "k_found": "clusters found",
    "sil_lev": "silhouette, edit-distance space  (higher = better)",
    "sil_kgram": "silhouette, k-gram space  (higher = better)",
    "stability": "stability, ARI of 2 subsamples  (higher = better)",
    "eta2_excess": "conversion explained beyond chance  (higher = better)",
    "pattern_lift": "distinctive patterns, lift  (higher = better)",
    "repr_dist": "distance to the representative  (lower = better)",
    "seconds": "wall time (s)",
}


def _plt():
    import matplotlib.pyplot as plt          # imported here so that `import journey_analyzer` never needs matplotlib
    return plt


_OUT: Dict[str, Any] = {"dir": None}


def set_output_dir(path) -> None:
    """Save every figure as a PNG (dpi 150) in this folder as well as showing it. None = do not save."""
    from pathlib import Path
    _OUT["dir"] = None if path is None else Path(path)
    if _OUT["dir"] is not None:
        _OUT["dir"].mkdir(parents=True, exist_ok=True)


def _finish(fig, name: str) -> None:
    """Tidy the layout, save the figure if an output folder was set, and show it."""
    plt = _plt()
    fig.tight_layout()
    if _OUT["dir"] is not None:
        fig.savefig(_OUT["dir"] / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()


def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def _order_by_size(labels: np.ndarray) -> np.ndarray:
    """rank[c] = position of cluster c when clusters are sorted from the largest (0) to the smallest."""
    sizes = np.bincount(np.asarray(labels))
    order = np.argsort(-sizes, kind="stable")
    rank = np.empty(len(sizes), dtype=int)
    rank[order] = np.arange(len(sizes))
    return rank


def _ok(results: Dict[str, Result]) -> List[str]:
    return [a for a, r in results.items() if r.ok]


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------
def plot_overview(sessions: Sequence[Sequence[str]], outcome: np.ndarray, top_events: int = 10):
    """
    Three panels about the sessions the approaches will see:
    (1) how long sessions are, (2) the most common events (share of sessions that contain them),
    (3) conversion rate by session length (do longer sessions convert more?).
    """
    plt = _plt()
    lengths = np.array([len(s) for s in sessions])
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.3))
    cap = int(np.percentile(lengths, 99))
    ax[0].hist(np.clip(lengths, 0, cap), bins=min(cap, 40), color="#0072B2", alpha=.8)
    ax[0].set_yscale("log")
    ax[0].set_xlabel(f"events per session (clipped at {cap})"); ax[0].set_ylabel("sessions (log)")
    ax[0].set_title("session length")

    from collections import Counter
    c = Counter(e for s in sessions for e in set(s))
    top = c.most_common(top_events)[::-1]
    ax[1].barh([t[:28] for t, _ in top], [n / len(sessions) for _, n in top], color="#E69F00")
    ax[1].set_xlabel("share of sessions containing the event"); ax[1].set_title(f"top {len(top)} events")

    edges = [1, 2, 3, 5, 10, 20, np.inf]
    names = ["1", "2", "3-4", "5-9", "10-19", "20+"]
    rate, cnt = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (lengths >= lo) & (lengths < hi)
        cnt.append(int(m.sum())); rate.append(float(outcome[m].mean()) if m.any() else np.nan)
    ax[2].bar(names, rate, color="#009E73", alpha=.85)
    ax[2].axhline(outcome.mean(), color="k", ls="--", lw=1)
    ax[2].set_xlabel("session length (events, outcome removed)"); ax[2].set_ylabel("conversion rate")
    ax[2].set_title("conversion by length (dashed = all sessions)")
    for i, (r, n) in enumerate(zip(rate, cnt)):
        if not np.isnan(r):
            ax[2].text(i, r, f"n={n:,}", ha="center", va="bottom", fontsize=7)
    for a in ax:
        _clean(a)
    _finish(fig, "overview")


# ---------------------------------------------------------------------------
# The clusters on a map
# ---------------------------------------------------------------------------
def session_map(sequences: Sequence[Sequence[str]], seed: int = 0, min_share: float = 0.01,
                matrix=None) -> Tuple[np.ndarray, np.ndarray]:
    """
    2-D coordinates for every session, ONE map for all approaches.

    Each session is described by the events and event pairs it contains (the same terms as the cluster cards),
    keeping only the terms that occur in at least `min_share` of all sessions: terms of a single product or a
    single rare path are different in every session and would hide the common structure. Rows get unit length and
    the two directions of largest variance (truncated SVD) are the axes. Sessions that share frequent terms are close.
    Because the map is the same for every approach, you can compare how each one cuts it.

    Identical sessions fall on the same point, so every point gets a tiny random shift (a picture, not a measurement).
    Returns (coords, explained): coords is (N, 2), explained the share of the total variance of each axis.
    """
    from scipy import sparse
    from scipy.sparse.linalg import svds
    X, _ = matrix if matrix is not None else term_matrix(sequences)
    present = sparse.csr_matrix((X > 0).astype(float))
    df = np.asarray(present.mean(axis=0)).ravel()
    keep = np.flatnonzero(df >= min_share)
    if len(keep) < 3:                                     # tiny vocabulary: keep everything
        keep = np.arange(present.shape[1])
    X = present[:, keep]
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    X = sparse.diags(1.0 / np.maximum(norms, 1e-12)) @ X
    k = max(1, min(2, min(X.shape) - 1))
    u, s, _ = svds(X.tocsr(), k=k, random_state=seed)
    order = np.argsort(-s)
    u, s = u[:, order], s[order]
    coords = u * s
    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros((len(coords), 1))])
    explained = (s ** 2) / max(float(X.multiply(X).sum()), 1e-12)
    rng = np.random.default_rng(seed)
    coords = coords + rng.normal(0, 0.015 * (coords.std(axis=0) + 1e-9), coords.shape)
    return coords, np.pad(explained, (0, 2 - len(explained)))


def plot_cluster_maps(coords: np.ndarray, explained: np.ndarray, results: Dict[str, Result],
                      outcome: Optional[np.ndarray], names: Dict[str, str]):
    """
    First panel: the sessions that converted (orange) over the rest (grey): where the buyers are.
    Then one panel per approach: the same sessions coloured by that approach's clusters.
    """
    plt = _plt()
    ok = _ok(results)
    n = 1 + len(ok)
    fig, axes = plt.subplots(1, n, figsize=(3.7 * n, 3.7), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    base = dict(s=7, linewidths=0, rasterized=True)
    if outcome is not None:
        o = np.asarray(outcome).astype(bool)
        axes[0].scatter(*coords[~o].T, color="#CCCCCC", alpha=.5, **base)
        axes[0].scatter(*coords[o].T, color="#D55E00", alpha=.8, **base)
        axes[0].set_title(f"converted sessions ({o.mean():.1%})", fontsize=10)
    for ax, a in zip(axes[1:], ok):
        lab = results[a].labels
        rank = _order_by_size(lab)[lab]
        colors = np.array(CLUSTER_COLORS * 3)[rank]
        ax.scatter(*coords.T, color=colors, alpha=.6, **base)
        ax.set_title(f"{names[a]}\n{results[a].n_clusters_found} clusters", fontsize=10)
    for ax in axes:
        ax.set_xlabel(f"axis 1 ({explained[0]:.0%} of variance)", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([]); _clean(ax)
    axes[0].set_ylabel(f"axis 2 ({explained[1]:.0%})", fontsize=8)
    _finish(fig, "cluster_maps")


# ---------------------------------------------------------------------------
# What is inside the clusters
# ---------------------------------------------------------------------------
def plot_cluster_summary(results: Dict[str, Result], outcome: np.ndarray, names: Dict[str, str]):
    """
    One panel per approach: a bar per cluster (largest first) with its CONVERSION RATE; the label under
    the bar is the share of all sessions in the cluster. The dashed line is the conversion rate of
    everyone: a cluster is interesting when its bar is far from the line AND it is not tiny.
    """
    plt = _plt()
    ok = _ok(results)
    fig, axes = plt.subplots(1, len(ok), figsize=(3.6 * len(ok), 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    overall = float(np.mean(outcome))
    for ax, a in zip(axes, ok):
        lab = results[a].labels
        sizes = np.bincount(lab)
        order = np.argsort(-sizes, kind="stable")
        order = order[sizes[order] > 0]
        rate = [float(np.mean(np.asarray(outcome)[lab == c])) for c in order]
        ax.bar(range(len(order)), rate, color=APPROACH_COLORS[a], alpha=.85)
        ax.axhline(overall, color="k", ls="--", lw=1)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"{sizes[c] / len(lab):.0%}" for c in order], fontsize=8)
        ax.set_xlabel("cluster, largest first\n(label = share of sessions)", fontsize=8)
        ax.set_title(names[a], fontsize=10); _clean(ax)
    axes[0].set_ylabel("conversion rate in the cluster")
    _finish(fig, "cluster_summary")


def plot_cluster_profile(results: Dict[str, Result], sequences: Sequence[Sequence[str]], names: Dict[str, str],
                         top_terms: int = 10, min_overall: float = 0.01, matrix=None):
    """
    Heat map per approach. Columns = clusters (largest first, with their share of the sessions). Rows = the events and
    event pairs ("a > b") that differ MOST between that approach's clusters. Cell = share of the cluster's sessions
    that contain it. A row that is dark in one column and light in the others is what defines that cluster.
    Terms present in fewer than `min_overall` of all sessions are ignored (too rare to describe anything).
    """
    plt = _plt()
    X, vocab = matrix if matrix is not None else term_matrix(sequences)
    present = (X > 0).tocsr()
    overall = np.asarray(present.mean(axis=0)).ravel()
    usable = np.flatnonzero(overall >= min_overall)
    ok = _ok(results)
    cols = 2 if len(ok) > 1 else 1
    rows = int(np.ceil(len(ok) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.4 * cols, (0.34 * top_terms + 1.8) * rows), squeeze=False)
    for ax in axes.ravel()[len(ok):]:
        ax.axis("off")
    clean = lambda t: " > ".join(x[:26] for x in t.replace("<START>", "START").replace("<END>", "END").split(" > "))
    for ax, a in zip(axes.ravel(), ok):
        lab = results[a].labels
        sizes = np.bincount(lab)
        order = [c for c in np.argsort(-sizes, kind="stable") if sizes[c] > 0]
        share = np.vstack([np.asarray(present[lab == c].mean(axis=0)).ravel() for c in order])        # clusters x terms
        w = sizes[order] / sizes.sum()
        spread = (w[:, None] * (share[:, usable] - overall[usable]) ** 2).sum(axis=0)                 # between-cluster variance
        pick = usable[np.argsort(-spread)[:top_terms]]
        ax.imshow(share[:, pick].T, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_yticks(range(len(pick))); ax.set_yticklabels([clean(vocab[j]) for j in pick], fontsize=7)
        ax.set_xticks(range(len(order))); ax.set_xticklabels([f"c{i}\n{s:.0%}" for i, s in enumerate(w)], fontsize=8)
        ax.xaxis.tick_top()
        for i in range(share.shape[0]):
            for j, t in enumerate(pick):
                ax.text(i, j, f"{share[i, t]:.0%}", ha="center", va="center", fontsize=6.5,
                        color="w" if share[i, t] > .6 else "k")
        ax.set_title(names[a], fontsize=10, pad=24)
    fig.suptitle("share of each cluster's sessions that contain the event / pair  (columns: clusters, largest first)", fontsize=9, y=1.0)
    _finish(fig, "cluster_profile")


def plot_transition_flow(sequences: Sequence[Sequence[str]], labels: np.ndarray, outcome: Optional[np.ndarray] = None,
                         event_map: Optional[Callable[[Sequence[str]], Sequence[str]]] = None,
                         max_states: int = 7, per_row: int = 3, title: str = ""):
    """
    The Markov chain of every cluster as a heat map: cell (row = "from", column = "to") is the probability that
    the NEXT event is "to" after "from". START = a session begins, END = a session ends (so the END column is
    where users leave). Colours are on the same 0-1 scale in every cluster.

    event_map : session -> session, to coarsen the events first (e.g. keep only "view", "cart"); with many
                different events the chain would have too many states to read. Only the `max_states` most
                frequent events are drawn.
    """
    plt = _plt()
    labels = np.asarray(labels)
    mapped = [list(s) for s in sequences] if event_map is None else [list(event_map(s)) for s in sequences]
    tm = TransitionModel(k=2).fit_kgrams(mapped).assign_labels(labels).fit_markov_chain()
    states = tm.states
    freq = {s: sum(e == s for sess in mapped for e in sess) for s in states if s not in (START, END)}
    keep = [START] + sorted(freq, key=freq.get, reverse=True)[:max_states] + [END]
    idx = [states.index(s) for s in keep]
    sizes = np.bincount(labels)
    order = [c for c in np.argsort(-sizes, kind="stable") if sizes[c] > 0]
    rows = int(np.ceil(len(order) / per_row))
    fig, axes = plt.subplots(rows, per_row, figsize=(4.4 * per_row, 3.9 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, c in zip(axes.ravel(), order):
        ax.axis("on")
        P = tm.transition_matrix(c)[np.ix_(idx, idx)]
        ax.imshow(P, vmin=0, vmax=1, cmap="Oranges")
        short = [s.replace("<START>", "START").replace("<END>", "END")[:12] for s in keep]
        ax.set_xticks(range(len(keep))); ax.set_xticklabels(short, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(keep))); ax.set_yticklabels(short, fontsize=7)
        for i in range(len(keep)):
            for j in range(len(keep)):
                if P[i, j] >= 0.005:
                    ax.text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if P[i, j] > .6 else "k")
        extra = f", {np.mean(np.asarray(outcome)[labels == c]):.1%} convert" if outcome is not None else ""
        ax.set_title(f"cluster {order.index(c)}: {sizes[c] / len(labels):.0%} of sessions{extra}", fontsize=9)
        ax.set_xlabel("to", fontsize=8); ax.set_ylabel("from", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    _finish(fig, "transition_flow")


def print_examples(results: Dict[str, Result], sequences: Sequence[Sequence[str]], names: Dict[str, str],
                   outcome: Optional[np.ndarray] = None, max_events: int = 12) -> None:
    """Print, for every approach and cluster (largest first), the representative session of the cluster."""
    for a in _ok(results):
        r = results[a]
        sizes = np.bincount(r.labels)
        print(f"\n{names[a]}")
        for rank, c in enumerate([c for c in np.argsort(-sizes, kind="stable") if sizes[c] > 0]):
            if c >= len(r.examples) or not r.examples[c]:
                continue
            s = list(sequences[r.examples[c][0]])
            conv = f", {np.mean(np.asarray(outcome)[r.labels == c]):.0%} convert" if outcome is not None else ""
            print(f"  cluster {rank} ({sizes[c] / len(r.labels):.0%}{conv}): " + " > ".join(s[:max_events]) +
                  (f" > ... (+{len(s) - max_events})" if len(s) > max_events else ""))


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------
def plot_metric_bars(quality, metrics: Sequence[str], names: Dict[str, str]):
    """One panel per metric: a bar for the mean over seeds of each approach and one dot per seed."""
    plt = _plt()
    metrics = [m for m in metrics if m in quality]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 3.4))
    for ax, m in zip(np.atleast_1d(axes), metrics):
        for j, a in enumerate(names):
            v = quality.loc[quality.approach == a, m].dropna()
            ax.bar(j, v.mean() if len(v) else 0, color=APPROACH_COLORS[a], alpha=.8)
            ax.scatter([j] * len(v), v, color="k", s=10, zorder=3)
        ax.axhline(0, color="k", lw=.6)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([SHORT[a] for a in names], fontsize=9)
        ax.set_title(METRIC_HELP.get(m, m).replace("  (", "\n("), fontsize=8); _clean(ax)
    _finish(fig, "metric_bars")


def plot_k_sweep(sweep, metrics: Sequence[str], names: Dict[str, str]):
    """The metrics against k for each approach: does a conclusion hold for more than one k?"""
    plt = _plt()
    metrics = [m for m in metrics if m in sweep]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics), 3.1))
    for ax, m in zip(np.atleast_1d(axes), metrics):
        for a in names:
            d = sweep[sweep.approach == a]
            ax.plot(d["K"], d[m], "o-", color=APPROACH_COLORS[a], label=SHORT[a])
        ax.set_xticks(sorted(sweep["K"].unique())); ax.set_xlabel("k asked for")
        ax.set_title(METRIC_HELP.get(m, m).replace("  (", "\n("), fontsize=8); _clean(ax)
    np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False)
    _finish(fig, "k_sweep")


def plot_agreement(A, title: str = "do two approaches group the sessions alike?  (ARI, 1 = identical)"):
    """Heat map of the Adjusted Rand Index between the labelings of every pair of approaches (same sessions)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(A.values, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(A))); ax.set_xticklabels([SHORT[n] for n in A.columns])
    ax.set_yticks(range(len(A))); ax.set_yticklabels([SHORT[n] for n in A.index])
    for i in range(len(A)):
        for j in range(len(A)):
            ax.text(j, i, f"{A.values[i, j]:.2f}", ha="center", va="center", color="w" if A.values[i, j] > .6 else "k")
    ax.set_title(title, fontsize=8)
    _finish(fig, "agreement")


# ---------------------------------------------------------------------------
# Scalability
# ---------------------------------------------------------------------------
def plot_scalability(grid, names: Dict[str, str], n_values: Sequence[int], min_mb: float = 1.0):
    """
    Three log-log panels against the number of sessions N: wall time, measured peak memory (only values above
    `min_mb`, smaller ones are noise) and the size of each approach's biggest structure computed from its shape.
    A straight line: the slope is the scaling exponent (1 = linear, 2 = quadratic). A cross = the run did not happen.
    """
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    panels = [("seconds", "wall time (s)", 0.0), ("peak_rss_mb", f"peak memory measured (MB, only > {min_mb:g})", min_mb),
              ("structure_mb", "biggest structure, from its shape (MB)", 0.0)]
    for ax, (col, title, floor) in zip(axes, panels):
        drawn = 0
        for a in names:
            d = grid[(grid.approach == a) & (grid.status == "ok") & (grid[col] > floor)]
            drawn += len(d)
            ax.plot(d["N"], d[col], "o-", color=APPROACH_COLORS[a], label=names[a])
            skipped = grid[(grid.approach == a) & (grid.status != "ok")]
            if len(skipped) and len(d):
                ax.scatter(skipped["N"], [d[col].iloc[-1]] * len(skipped), marker="x", color=APPROACH_COLORS[a])
        ax.set_xscale("log"); ax.set_xlabel("sessions N"); ax.set_title(title, fontsize=10)
        if drawn:
            ax.set_yscale("log")
        else:                                           # nothing above the noise floor: say so instead of an empty log axis
            ax.text(.5, .5, "no value above the floor\n(use larger N)", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks(list(n_values)); ax.set_xticklabels([f"{n:,}" for n in n_values], fontsize=8, rotation=45)
        ax.minorticks_off(); _clean(ax)
    axes[0].legend(fontsize=8, frameon=False)
    _finish(fig, "scalability")


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------
_SCORE_COLUMNS = [   # (column, label, better)
    ("time_exponent", "time exponent", "min"), ("structure_exponent", "memory exponent", "min"),
    ("seconds_common_N", "seconds at common N", "min"),
    ("sil_lev", "silhouette (edit dist.)", "max"), ("sil_kgram", "silhouette (k-gram)", "max"),
    ("stability", "stability", "max"),
    ("eta2_excess", "conversion beyond chance", "max"), ("pattern_lift", "pattern lift", "max"),
    ("repr_gain", "representative vs random", "max")]


def build_scorecard(quality, grid=None, names: Optional[Dict[str, str]] = None):
    """
    One row per approach with the headline number of each axis (means over seeds).
        scalability     : time exponent, memory exponent, seconds at the largest N where EVERY approach ran
        clustering      : silhouette in both common spaces, stability
        interpretability: conversion explained beyond chance, pattern lift, representative vs random member
    `repr_gain` = repr_dist_random - repr_dist (positive = the example describes its cluster better than a random member).
    """
    import pandas as pd
    approaches = list(names) if names else list(quality.approach.unique())
    q = quality.groupby("approach", sort=False).mean(numeric_only=True)
    q["repr_gain"] = q["repr_dist_random"] - q["repr_dist"]
    out = pd.DataFrame(index=approaches)
    if grid is not None and len(grid):
        out["time_exponent"] = fit_exponent(grid, "seconds")
        out["structure_exponent"] = fit_exponent(grid, "structure_mb")
        ran = grid[grid.status == "ok"].groupby("N")["approach"].nunique()
        full = [n for n, c in ran.items() if c == grid["approach"].nunique()]
        if full:
            n0 = max(full)
            out["seconds_common_N"] = grid[(grid.N == n0) & (grid.status == "ok")].set_index("approach")["seconds"]
            out.attrs["common_N"] = n0
    for c in ("sil_lev", "sil_kgram", "stability", "eta2_excess", "pattern_lift", "repr_gain"):
        if c in q:
            out[c] = q[c]
    out.index = [names[a] if names else a for a in approaches]
    return out


def style_scorecard(card):
    """Format the scorecard and shade the best value in each column green. Best is NOT the same as 'different':
    check the spread over seeds in the quality table before saying one approach is better."""
    labels = {c: l for c, l, _ in _SCORE_COLUMNS}
    best = {c: b for c, _, b in _SCORE_COLUMNS}
    sty = card.rename(columns=labels).style.format("{:.2f}", na_rep="-")
    for c in card.columns:
        sty = sty.highlight_min(subset=[labels[c]], color="#C8E6C9") if best[c] == "min" else \
            sty.highlight_max(subset=[labels[c]], color="#C8E6C9")
    return sty
