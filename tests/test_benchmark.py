"""Tests of the benchmark package: controls, shared preprocessing, runner and metrics."""
import numpy as np
import pytest

from journey_analyzer.benchmark import (APPROACHES, CONTROLS, CommonReference, agreement_matrix, cluster_cards,
                                        evaluate_result, fit_exponent, make_control, measure, outcome_separation,
                                        prepare_sessions, representativeness, run_approach, scalability_grid,
                                        size_profile, stability)
from journey_analyzer.benchmark.metrics import _eta2
from journey_analyzer.semantic.sbert import HashingEncoder, SBERTEncoder

ENC = lambda: SBERTEncoder(encoder=HashingEncoder())      # offline stand-in: no download in tests


@pytest.fixture(scope="module")
def data():
    X, y = make_control("dynamics", seed=0, n=300)
    S, out, kept = prepare_sessions(X, outcome_events=("purchase",))
    return S, out, y[kept]


# ---- controls --------------------------------------------------------------
@pytest.mark.parametrize("name", CONTROLS)
def test_controls_are_reproducible_and_labelled(name):
    a, ya = make_control(name, seed=3, n=60)
    b, yb = make_control(name, seed=3, n=60)
    assert a == b and np.array_equal(ya, yb)
    assert len(a) == len(ya) and all(len(s) >= 1 for s in a)
    assert make_control(name, seed=4, n=60)[0] != a           # the seed matters


def test_control_name_is_validated():
    with pytest.raises(ValueError):
        make_control("nope")


def test_synonym_control_uses_both_vocabularies():
    X, _ = make_control("synonyms", seed=0, n=300)
    events = {e for s in X for e in s}
    assert "login" in events and "sign_in" in events


# ---- preprocessing -----------------------------------------------------------
def test_prepare_strips_outcome_and_flags_it():
    X = [["view", "cart", "purchase"], ["view", "view"], ["purchase_x.y"], ["view"]]
    S, out, kept = prepare_sessions(X, outcome_events=("purchase",), min_len=2)
    assert S == [["view", "cart"], ["view", "view"]]
    assert out.tolist() == [1, 0] and kept.tolist() == [0, 1]    # 3rd is empty after stripping, 4th too short


def test_prepare_keeps_outcome_when_asked_and_respects_max_len():
    S, out, _ = prepare_sessions([["a", "purchase"], ["a"] * 9], strip_outcome=False, min_len=2, max_len=5)
    assert S == [["a", "purchase"]] and out.tolist() == [1]


def test_outcome_match_is_by_action_not_substring():
    S, out, _ = prepare_sessions([["view_purchase_guide", "view_x"]], outcome_events=("purchase",))
    assert out.tolist() == [0] and S == [["view_purchase_guide", "view_x"]]


# ---- runner ------------------------------------------------------------------
def test_measure_reports_time_and_memory():
    def alloc():
        a = np.ones(20_000_000)          # 160 MB, held long enough to be sampled
        import time; time.sleep(0.1)
        return a.sum()
    out, seconds, peak = measure(alloc)
    assert out == 20_000_000 and seconds >= 0.1
    assert peak > 100 or np.isnan(peak)  # NaN only if psutil is missing


@pytest.mark.parametrize("name", list(APPROACHES))
def test_every_approach_returns_a_valid_result(name, data):
    S, _, _ = data
    r = run_approach(name, S, 3, seed=0, params={"encoder": ENC()})
    assert r.ok and len(r.labels) == len(S) and r.seconds > 0
    assert 1 <= r.n_clusters_found <= 3
    assert len(r.examples) == r.n_clusters_found and all(len(e) >= 1 for e in r.examples)
    assert r.structure_mb > 0 and r.timings


def test_run_is_reproducible(data):
    S, _, _ = data
    a = run_approach("transitions", S, 3, seed=5)
    b = run_approach("transitions", S, 3, seed=5)
    assert np.array_equal(a.labels, b.labels)


def test_cap_and_memory_guard_are_recorded_not_raised(data):
    S, _, _ = data
    assert run_approach("alignment", S, 3, max_n={"alignment": 10}).status == "skipped (N > cap)"
    r = run_approach("alignment", S, 3, params={"max_matrix_gb": 1e-6}, max_n={})
    assert r.status == "MemoryError" and not r.ok and r.labels is None


def test_unknown_approach_raises(data):
    with pytest.raises(ValueError):
        run_approach("magic", data[0], 3)


def test_scalability_grid_shape_and_wall(data):
    S, _, _ = data
    g = scalability_grid(S, [60, 120, 10_000], 3, approaches=["alignment", "transitions"],
                         max_n={"alignment": 100}, verbose=False)
    assert set(g["approach"]) == {"alignment", "transitions"}
    assert 10_000 not in set(g["N"])                                 # larger than the pool: not run
    wall = g[(g.approach == "alignment") & (g.N == 120)].iloc[0]
    assert wall["status"] == "skipped (N > cap)"
    assert (g[g.status == "ok"]["seconds"] > 0).all()
    assert g["distinct_share"].between(0, 1).all()


def test_fit_exponent_recovers_a_known_slope():
    import pandas as pd
    N = np.array([100, 200, 400, 800])
    g = pd.DataFrame({"approach": "a", "N": N, "status": "ok", "seconds": 1e-6 * N ** 2})
    assert fit_exponent(g)["a"] == pytest.approx(2.0, abs=1e-6)
    assert np.isnan(fit_exponent(g.iloc[:2])["a"])                   # too few points


# ---- metrics -----------------------------------------------------------------
def test_eta2_known_values():
    y = np.array([1, 1, 0, 0], dtype=float)
    assert _eta2(np.array([0, 0, 1, 1]), y) == pytest.approx(1.0)     # clusters = outcome
    assert _eta2(np.array([0, 1, 0, 1]), y) == pytest.approx(0.0)     # unrelated
    assert np.isnan(_eta2(np.array([0, 1, 0, 1]), np.ones(4)))        # no variance in y


def test_outcome_separation_beats_random_only_for_real_structure(data):
    S, out, _ = data
    good = run_approach("transitions", S, 3, seed=0).labels
    rnd = np.random.default_rng(0).integers(0, 3, len(S))
    g, r = outcome_separation(good, out), outcome_separation(rnd, out)
    assert g["eta2_excess"] > 0.3 and abs(r["eta2_excess"]) < 0.1
    assert g["eta2_random_p95"] >= g["eta2_random"]


def test_size_profile():
    p = size_profile(np.array([0, 0, 0, 1]))
    assert p == {"k_found": 2, "largest_share": 0.75, "smallest_share": 0.25}


def test_common_reference_silhouette(data):
    S, _, truth = data
    ref = CommonReference(S, sample_size=150, seed=0)
    good = ref.silhouette(truth)
    rnd = ref.silhouette(np.random.default_rng(0).integers(0, 3, len(S)))
    assert good["sil_lev"] > rnd["sil_lev"] and good["sil_kgram"] > rnd["sil_kgram"]
    one = ref.silhouette(np.zeros(len(S), dtype=int))                 # single cluster: undefined, not a crash
    assert np.isnan(one["sil_lev"]) and np.isnan(one["sil_kgram"])


def test_stability_is_high_for_clear_structure_and_low_for_noise(data):
    S, _, _ = data
    assert stability("transitions", S, 3, seed=0) > 0.5
    rng = np.random.default_rng(0)
    noise = [[str(e) for e in rng.integers(0, 15, 8)] for _ in range(300)]
    assert stability("transitions", noise, 4, seed=0) < 0.3


def test_stability_is_nan_when_a_run_fails(data):
    S, _, _ = data
    assert np.isnan(stability("alignment", S, 3, max_n={"alignment": 10}))


def test_representativeness_is_better_than_random_for_good_examples(data):
    S, _, _ = data
    r = run_approach("alignment", S, 3, seed=0)                       # medoids = best possible representatives
    m = representativeness(S, r.labels, r.examples)
    assert m["repr_dist"] < m["repr_dist_random"]


def test_agreement_matrix_is_symmetric_with_unit_diagonal(data):
    S, _, _ = data
    res = {n: run_approach(n, S, 3, params={"encoder": ENC()}) for n in ("alignment", "transitions", "gsdmm")}
    M = agreement_matrix(res)
    assert np.allclose(np.diag(M), 1) and np.allclose(M, M.T)
    assert M.shape == (3, 3)


def test_cluster_cards_one_row_per_cluster_with_conversion(data):
    S, out, _ = data
    r = run_approach("transitions", S, 3, seed=0)
    cards = cluster_cards(r, S, out, cart_action="add_to_cart")
    assert len(cards) == r.n_clusters_found and cards["size"].sum() == len(S)
    # conversion rate in the card equals the direct computation
    c0 = np.flatnonzero(r.labels == 0)
    assert cards.loc[0, "conversion"] == pytest.approx(out[c0].mean())
    assert {"patterns", "top_entry", "top_dropoff", "p_reach_cart", "example"} <= set(cards.columns)


def test_cluster_cards_refuse_a_failed_run(data):
    S, _, _ = data
    r = run_approach("alignment", S, 3, max_n={"alignment": 5})
    with pytest.raises(ValueError):
        cluster_cards(r, S)


def test_evaluate_result_row_has_every_metric(data):
    S, out, truth = data
    r = run_approach("gsdmm", S, 3, seed=0)
    row = evaluate_result(r, S, out, truth, CommonReference(S, 120))
    for key in ("k_found", "ari_truth", "sil_lev", "sil_kgram", "eta2", "eta2_excess", "repr_dist",
                "repr_dist_random", "pattern_sharpness", "pattern_lift"):
        assert key in row and np.isfinite(row[key])
    assert evaluate_result(run_approach("alignment", S, 3, max_n={"alignment": 5}), S)["status"].startswith("skipped")


def test_dynamics_control_is_recovered_by_stage_2(data):
    """Sanity of the whole chain: the labelled control must be solvable, or ARI would mean nothing."""
    S, _, truth = data
    r = run_approach("transitions", S, 3, seed=0)
    assert evaluate_result(r, S, truth=truth)["ari_truth"] > 0.6


def test_stability_argument_order_matches_run_approach(data):
    """Regression: params/max_n are positional after seed, exactly like run_approach (a notebook call broke on this)."""
    S, _, _ = data
    v = stability("transitions", S, 3, 0, {"kgram_k": 2}, {"alignment": 3000})
    assert -1.0 <= v <= 1.0


def test_fit_exponent_ignores_values_below_resolution():
    import pandas as pd
    N = np.array([100, 200, 400, 800])
    mem = np.array([0.004, 0.004, 5.0, 20.0])               # first two are allocator noise
    g = pd.DataFrame({"approach": "a", "N": N, "status": "ok", "peak_rss_mb": mem})
    assert np.isnan(fit_exponent(g, "peak_rss_mb", min_value=1.0)["a"])      # only 2 usable points
    assert np.isfinite(fit_exponent(g, "peak_rss_mb")["a"])                  # default keeps them


def test_pattern_lift_is_zero_when_patterns_are_everywhere_but_sharpness_saturates():
    """Regression from real data (RetailRocket): view-only sessions of different lengths. Every cluster's top patterns
    ('view', 'view > view') occur in ~all sessions, so sharpness is ~1 for ANY labels, while lift stays ~0."""
    from journey_analyzer.benchmark import pattern_lift, pattern_sharpness
    rng = np.random.default_rng(0)
    S = [["view"] * int(rng.integers(2, 6)) for _ in range(400)]
    random_labels = rng.integers(0, 4, len(S))
    assert pattern_sharpness(S, random_labels) > 0.9
    assert abs(pattern_lift(S, random_labels)) < 0.15


def test_pattern_lift_is_high_for_real_structure(data):
    from journey_analyzer.benchmark import pattern_lift
    S, _, truth = data
    rnd = np.random.default_rng(0).integers(0, 3, len(S))
    assert pattern_lift(S, truth) > pattern_lift(S, rnd) + 0.2
