"""
Tests for Stage 3 (STTM + SBERT). No internet or PyTorch needed: SBERT is replaced by
HashingEncoder (a bag-of-words stand-in). Real SBERT quality is checked in the notebooks.
"""
import sys

import numpy as np
import pytest
from scipy.special import gammaln

from journey_analyzer import SemanticNLPModel, TransitionModel
from journey_analyzer.evaluation import adjusted_rand_index
from journey_analyzer.semantic import (GSDMM, HashingEncoder, SBERTEncoder, build_term_matrix,
                                       distinctive_terms, make_terms, session_to_text, session_tokens)


def composition_control(n=30):
    """Two groups with disjoint events."""
    return ([["login", "page_view", "click"]] * n + [["product_view", "add_to_cart", "purchase"]] * n,
            np.array([0] * n + [1] * n))


def order_control(n=60, seed=0):
    """Same events, opposite order."""
    rng = np.random.default_rng(seed)
    fwd = ["page_view", "click", "product_view", "add_to_cart", "purchase"]
    seqs, y = [], []
    for label, t in enumerate((fwd, fwd[::-1])):
        for _ in range(n):
            s = [e for e in t if rng.random() > 0.1]
            seqs.append(s if len(s) >= 2 else list(t)); y.append(label)
    return seqs, np.array(y)


# ---- rendering ------------------------------------------------------------------------
def test_text_rendering():
    s = ["view_electronics.smartphone"] * 3 + ["cart_electronics.smartphone", "purchase_electronics.smartphone"]
    assert session_to_text(s, rle=True) == ("viewed electronics smartphone x3, added electronics smartphone to cart, "
                                            "purchased electronics smartphone")
    assert session_to_text(s, window=2) == "added electronics smartphone to cart, purchased electronics smartphone"
    assert session_to_text(["login", "page_view", "view_2053013555631882655", "transaction"]) == \
           "login, page view, viewed item, purchased item"
    assert session_to_text(["view", "cart", "view"], rle=True) == "viewed item, added item to cart, viewed item"
    assert session_tokens(["A", "b", "C"], window=2) == ["b", "c"] and session_to_text([]) == ""


# ---- terms ----------------------------------------------------------------------------
def test_terms_and_matrix():
    assert make_terms(["a", "b"], "unigram") == ["a", "b"]
    assert make_terms(["a", "b"], "bigram") == ["<START> > a", "a > b", "b > <END>"]
    X, vocab = build_term_matrix([["a", "a", "b"], ["b"]])
    assert X[0, vocab.index("a")] == 2 and X.shape == (2, 2)
    Xf, _ = build_term_matrix([["a", "unseen"]], vocabulary=["a", "b"])
    assert Xf.toarray().tolist() == [[1.0, 0.0]]


# ---- GSDMM ----------------------------------------------------------------------------
def test_gammaln_shortcut_equals_the_explicit_product():
    rng = np.random.default_rng(0)
    for _ in range(20):
        x, c = rng.uniform(0.1, 30), int(rng.integers(1, 7))
        assert gammaln(x + c) - gammaln(x) == pytest.approx(np.sum(np.log(x + np.arange(c))))


def test_gsdmm_recovers_groups_and_finds_its_own_number_of_clusters():
    seqs, y = composition_control()
    g = GSDMM(n_clusters=10, random_state=0).fit([make_terms(s) for s in seqs])
    assert adjusted_rand_index(g.labels_, y) == pytest.approx(1.0)
    assert g.n_clusters_found_ == 2 < 10                              # k is only an upper bound
    assert list(g.cluster_sizes_) == sorted(g.cluster_sizes_, reverse=True)
    again = GSDMM(n_clusters=10, random_state=0).fit([make_terms(s) for s in seqs])
    assert np.array_equal(g.labels_, again.labels_)                   # same seed, same result


def test_event_pairs_see_order_single_events_do_not():
    seqs, y = order_control()
    uni = GSDMM(6, random_state=0).fit([make_terms(s, "unigram") for s in seqs])
    bi = GSDMM(6, random_state=0).fit([make_terms(s, "bigram") for s in seqs])
    a_uni, a_bi = adjusted_rand_index(uni.labels_, y), adjusted_rand_index(bi.labels_, y)
    assert a_uni < 0.2 and a_bi > 0.5 and a_bi - a_uni > 0.4          # GSDMM over-fragments, so not 1.0


def test_gsdmm_validation():
    for bad in (dict(n_clusters=0), dict(n_clusters=3, alpha=0)):
        with pytest.raises(ValueError):
            GSDMM(**bad)


# ---- SBERT wrapper -------------------------------------------------------------------
def test_encoder_dedups_keeps_order_and_is_lazy():
    calls = []

    class Spy(HashingEncoder):
        def encode(self, texts, **kw):
            calls.append(list(texts)); return super().encode(texts, **kw)

    enc = SBERTEncoder(encoder=Spy(32))
    emb = enc.encode(["a b", "c d", "a b", "a b", "c d"])
    assert calls[0] == ["a b", "c d"] and enc.n_unique_ == 2 and enc.n_texts_ == 5
    assert np.allclose(emb[0], emb[2]) and not np.allclose(emb[0], emb[1])
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0)
    assert "torch" not in sys.modules                                # importing/constructing never loads PyTorch
    SBERTEncoder()


def test_stand_in_encoder_is_lexical():
    v = HashingEncoder(256).encode(["login", "sign in", "a b c", "c b a"])
    assert abs(v[0] @ v[1]) < 0.5                                    # synonyms unrelated
    assert v[2] @ v[3] == pytest.approx(1.0)                         # order invisible


# ---- SemanticNLPModel ------------------------------------------------------------------
def make(seqs, **kw):
    return SemanticNLPModel(encoder=HashingEncoder(128), **kw).fit_texts(seqs)


@pytest.mark.parametrize("method", ["sbert", "gsdmm"])
def test_both_methods_separate_the_composition_control(method):
    seqs, y = composition_control()
    sm = make(seqs)
    res = sm.cluster(2 if method == "sbert" else 8, method, random_state=0)
    assert adjusted_rand_index(sm.labels_, y) == pytest.approx(1.0) and res["n_clusters_found"] == 2
    assert sm.silhouette_score(sample_size=40) > 0.5
    assert set(sm.timings_) >= {"texts", "cluster"}


def test_bag_of_words_embedding_is_blind_to_order_but_pair_terms_are_not():
    seqs, y = order_control()
    sm = make(seqs)
    sm.cluster(2, "sbert", random_state=0)
    assert adjusted_rand_index(sm.labels_, y) < 0.2
    sm.cluster(4, "gsdmm", random_state=0)
    assert adjusted_rand_index(sm.labels_, y) > 0.5


def test_describe_gives_terms_and_real_example_sessions():
    seqs, _ = composition_control(20)
    sm = make(seqs); sm.cluster(2, "gsdmm", random_state=0)
    d = sm.describe(top_n=3, n_examples=2)
    assert [c["size"] for c in d] == [20, 20]
    for c in d:
        assert len(c["examples"]) == 2 and all(e in seqs for e in c["examples"])
        assert c["top_terms"][0]["in_cluster"] == pytest.approx(1.0) and isinstance(c["example_texts"][0], str)


def test_distinctive_terms_prefer_cluster_specific_terms():
    X, vocab = build_term_matrix([["common", "x"]] * 5 + [["common", "y"]] * 5)
    top = distinctive_terms(X, vocab, np.array([0] * 5 + [1] * 5), top_n=1)
    assert top[0][0]["term"] == "x" and top[1][0]["term"] == "y"


def test_profile_applies_the_stage_2_markov_profile_to_any_clusters():
    seqs, _ = composition_control(20)
    sm = make(seqs); sm.cluster(2, "sbert", random_state=0)
    tm = sm.profile()
    assert isinstance(tm, TransitionModel) and np.array_equal(tm.labels_, sm.labels_)
    assert sorted(tm.conversion_probability("purchase", c)["<START>"] for c in (0, 1)) == pytest.approx([0.0, 1.0])


def test_profile_event_map_coarsens_states():
    seqs = [["view_a.x", "cart_a.x"]] * 10 + [["view_b.y", "cart_b.y"]] * 10 + [["view_c.z"] * 3] * 10
    sm = make(seqs); sm.cluster(3, "sbert", random_state=0)
    assert "cart" not in sm.profile().states
    coarse = sm.profile(event_map=lambda s: [e.split("_")[0] for e in s])
    assert set(coarse.states) == {"<START>", "view", "cart", "<END>"}
    assert sorted(coarse.conversion_probability("cart", c)["<START>"] for c in range(3)) == pytest.approx([0, 1, 1])


def test_errors_and_reset():
    sm = SemanticNLPModel(encoder=HashingEncoder())
    with pytest.raises(ValueError, match="fit_texts"):
        sm.cluster(2)
    sm.fit_texts(composition_control(5)[0])
    for bad in (lambda: sm.cluster(2, "nope"), lambda: sm.cluster(0), lambda: sm.describe()):
        with pytest.raises(ValueError):
            bad()
    sm.cluster(2, "sbert", random_state=0)
    sm.fit_texts(composition_control(6)[0])
    assert sm.labels_ is None and sm.embeddings is None


# ---- TransitionModel.assign_labels (added for the shared profile) --------------------
def test_assign_labels_feeds_the_markov_layer_and_validates():
    seqs, y = composition_control(10)
    tm = TransitionModel(k=2).fit_kgrams(seqs).assign_labels(y).fit_markov_chain()
    assert tm.cluster_method_ == "external" and tm.dropoff_rates(0)["click"] == 1.0
    assert tm.silhouette_score() > 0.9
    with pytest.raises(ValueError, match="one label per session"):
        tm.assign_labels([0, 1])
    with pytest.raises(ValueError, match=">= 0"):
        tm.assign_labels([-1] * len(seqs))
