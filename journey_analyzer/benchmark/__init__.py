"""
benchmark - Compare the three stages (four approaches) under common parameters.

    controls   labelled synthetic datasets (dynamics / order / synonyms)
    data       load sessions from a parquet file
    plots      the figures of the notebooks
    runner     the four approaches behind one interface + time and memory measurement
    metrics    quality and interpretability metrics, shared preprocessing

Design and justification of every metric: docs/benchmark_metrics.md.
"""
from .controls import CONTROLS, make_control
from .metrics import (CommonReference, agreement_matrix, cluster_cards, evaluate_result, fit_exponent,
                      outcome_separation, pattern_lift, pattern_sharpness, prepare_sessions, representativeness,
                      size_profile, stability, term_matrix)
from .data import load_parquet_sessions
from .plots import (build_scorecard, plot_agreement, plot_cluster_maps, plot_cluster_profile, plot_cluster_summary,
                    plot_k_sweep, plot_metric_bars, plot_overview, plot_scalability, plot_transition_flow,
                    print_examples, session_map, set_output_dir, style_scorecard)
from .runner import APPROACHES, DEFAULT_MAX_N, Result, measure, run_approach, scalability_grid

__all__ = ["load_parquet_sessions", "build_scorecard", "plot_agreement", "plot_cluster_maps", "plot_cluster_profile",
           "plot_cluster_summary", "plot_k_sweep", "plot_metric_bars", "plot_overview", "plot_scalability",
           "plot_transition_flow", "print_examples", "session_map", "set_output_dir", "style_scorecard", "CONTROLS", "make_control", "APPROACHES", "DEFAULT_MAX_N", "Result", "measure", "run_approach",
           "scalability_grid", "CommonReference", "agreement_matrix", "cluster_cards", "evaluate_result",
           "fit_exponent", "outcome_separation", "pattern_lift", "pattern_sharpness", "prepare_sessions",
           "representativeness", "size_profile", "stability", "term_matrix"]
