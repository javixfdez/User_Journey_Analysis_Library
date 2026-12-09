"""Smoke tests of the benchmark figures and of the parquet loader (the figures are checked by eye in the notebooks)."""
import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
pd = pytest.importorskip("pandas")

from journey_analyzer.benchmark import (APPROACHES, agreement_matrix, build_scorecard, evaluate_result, load_parquet_sessions,
                                        plot_agreement, plot_cluster_maps, plot_cluster_profile, plot_cluster_summary,
                                        plot_k_sweep, plot_metric_bars, plot_overview, plot_scalability,
                                        plot_transition_flow, prepare_sessions, print_examples, run_approach,
                                        scalability_grid, session_map, set_output_dir, style_scorecard)
from journey_analyzer.semantic.sbert import HashingEncoder, SBERTEncoder


@pytest.fixture(scope="module")
def runs():
    rng = np.random.default_rng(0)
    raw = []
    for i in range(240):
        base = ["view", "view", "cart", "purchase"] if i % 3 == 0 else ["view", "view", "view", "remove"]
        raw.append([e for e in base for _ in range(1 + rng.integers(0, 2))])
    S, y, _ = prepare_sessions(raw, ("purchase",))
    params = {"sbert": dict(encoder=SBERTEncoder(encoder=HashingEncoder()), rle=True), "gsdmm": dict(n_iter=5)}
    res = {a: run_approach(a, S, 3, 0, params.get(a, {})) for a in APPROACHES}
    return S, y, res, params


def test_all_figures_run_and_can_be_saved(runs, tmp_path):
    S, y, res, params = runs
    set_output_dir(tmp_path)
    coords, expl = session_map(S)
    assert coords.shape == (len(S), 2) and 0 < expl.sum() <= 1.0001
    plot_overview(S, y)
    plot_cluster_maps(coords, expl, res, y, APPROACHES)
    plot_cluster_summary(res, y, APPROACHES)
    plot_cluster_profile(res, S, APPROACHES)
    plot_transition_flow(S, res["transitions"].labels, y, event_map=lambda s: [e.split("_")[0] for e in s])
    print_examples(res, S, APPROACHES, y)
    plot_agreement(agreement_matrix(res))
    set_output_dir(None)
    assert {"overview", "cluster_maps", "cluster_summary", "cluster_profile", "transition_flow", "agreement"} <= \
        {p.stem for p in tmp_path.glob("*.png")}


def test_metric_figures_and_scorecard(runs):
    S, y, res, params = runs
    q = pd.DataFrame([{**evaluate_result(r, S, y, seed=0), "seed": 0} for r in res.values()])
    plot_metric_bars(q, ["eta2_excess", "pattern_lift"], APPROACHES)
    sweep = q.assign(K=3)
    plot_k_sweep(pd.concat([sweep, sweep.assign(K=4)]), ["eta2_excess"], APPROACHES)
    grid = scalability_grid(S, [60, 120, 240], 3, 0, params=params, max_n={})
    plot_scalability(grid, APPROACHES, [60, 120, 240])
    card = build_scorecard(q, grid, APPROACHES)
    assert list(card.index) == list(APPROACHES.values()) and "time_exponent" in card
    style_scorecard(card).to_html()


def test_load_parquet_sessions_samples_by_row_group(tmp_path):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa
    t = pa.table({"events": [[" View_A", "cart_B"]] * 100})
    pq.write_table(t, tmp_path / "s.parquet", row_group_size=40)
    allr = load_parquet_sessions(tmp_path / "s.parquet", "events", None, verbose=False)
    assert len(allr) == 100 and allr[0] == ["view_a", "cart_b"]
    part = load_parquet_sessions(tmp_path / "s.parquet", "events", 30, transform=lambda e: e.split("_")[0], verbose=False)
    assert 20 <= len(part) <= 40 and part[0] == ["view", "cart"]
