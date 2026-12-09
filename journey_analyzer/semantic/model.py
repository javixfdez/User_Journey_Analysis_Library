"""
model.py - SemanticNLPModel: Stage 3 of the library (STTM + SBERT).

Two ways to cluster sessions as TEXT, both from the project plan
-----------------------------------------------------------------
"gsdmm"  Short-text topic model (STTM). A session is a tiny document of terms
         (events and event pairs); GSDMM assigns ONE topic per session, which is a
         clustering. k is only an upper bound: the model finds its own number.
"sbert"  Sentence-BERT embedding of the session written as a sentence, then the
         spherical k-means already used in Stage 2.

Typical flow (mirrors Stage 2)
------------------------------
    sm = SemanticNLPModel(encoder=SBERTEncoder(), window=None, rle=True)
    sm.fit_texts(sequences)            # sessions -> text and terms
    sm.cluster(5, "sbert")             # or sm.cluster(10, "gsdmm")
    sm.describe()                      # what is each cluster about?
    tm = sm.profile()                  # the Stage 2 Markov profile of these clusters

Attributes ending in "_" exist after fitting; underscore attributes are internal.
"""

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import sparse

from ..alignment.kmedoids import silhouette_samples_from_distances
from ..transitions.kmeans import spherical_kmeans
from .describe import distinctive_terms, exemplar_indices
from .gsdmm import GSDMM
from .rendering import session_to_text, session_tokens
from .sbert import SBERTEncoder
from .terms import TERM_MODES, build_term_matrix, make_terms

__all__ = ["SemanticNLPModel"]


def _l2(A: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(A, axis=1, keepdims=True)
    return np.divide(A, n, out=np.zeros_like(A), where=n > 0)


class SemanticNLPModel:
    """
    Parameters
    ----------
    encoder   : object with `.encode(list_of_text) -> (N, d)` unit rows. Default SBERTEncoder().
    window    : keep only the last `window` events (None = whole session).
    rle       : write runs of the same event once ("viewed x3").
    term_mode : "unigram" | "bigram" | "both" terms for GSDMM and the descriptions.
                Single events cannot see order; event pairs can (see terms.py).
    """

    def __init__(self, encoder: Any = None, window: Optional[int] = None, rle: bool = False,
                 term_mode: str = "both"):
        if term_mode not in TERM_MODES:
            raise ValueError(f"term_mode must be one of {TERM_MODES}.")
        self._encoder = encoder
        self.window, self.rle, self.term_mode = window, rle, term_mode
        self._sequences: List[Sequence[str]] = []
        self._texts: List[str] = []
        self._X = None                      # sessions x terms (counts)
        self._vocab: List[str] = []
        self._emb: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.method_: Optional[str] = None
        self.n_clusters_found_: Optional[int] = None
        self.timings_: Dict[str, float] = {}

    # ---- step 1: text and terms ------------------------------------------------
    def fit_texts(self, sequences: Sequence[Sequence[str]]) -> "SemanticNLPModel":
        """Write every session as a sentence (for SBERT) and as a bag of terms (for GSDMM)."""
        seqs = [list(s) for s in sequences]
        if len(seqs) < 2:
            raise ValueError("Need at least 2 sequences.")
        t0 = time.perf_counter()
        self._sequences = seqs
        self._texts = [session_to_text(s, self.window, self.rle) for s in seqs]
        docs = [make_terms(session_tokens(s, self.window), self.term_mode) for s in seqs]
        self._X, self._vocab = build_term_matrix(docs)
        self.timings_ = {"texts": time.perf_counter() - t0}
        self._emb = self.labels_ = self.method_ = self.n_clusters_found_ = None
        return self

    # ---- step 2: clustering ----------------------------------------------------
    def cluster(self, k: int, method: str = "sbert", random_state: Optional[int] = None,
                **params) -> Dict[str, Any]:
        """
        method="sbert": embeddings + spherical k-means with exactly k clusters.
        method="gsdmm": k is an UPPER BOUND; the number found is in `n_clusters_found_`.
        params (gsdmm only): alpha, beta, n_iter.
        Clusters are numbered from the largest to the smallest.
        """
        if self._X is None:
            raise ValueError("Call fit_texts(sequences) first.")
        if method not in ("sbert", "gsdmm"):
            raise ValueError("method must be 'sbert' or 'gsdmm'.")
        if k < 1:
            raise ValueError("k must be >= 1.")
        if method == "sbert":
            if self._emb is None:
                self._embed()
            t0 = time.perf_counter()
            labels, _, _, _ = spherical_kmeans(sparse.csr_matrix(self._emb), k, rng=np.random.default_rng(random_state))
        else:
            t0 = time.perf_counter()
            labels = GSDMM(n_clusters=k, random_state=random_state, **params).fit_matrix(self._X, self._vocab).labels_
        self.timings_["cluster"] = time.perf_counter() - t0
        self.labels_, self.method_ = labels, method
        self.n_clusters_found_ = int(labels.max()) + 1
        return {"labels": labels, "sizes": np.bincount(labels), "n_clusters_found": self.n_clusters_found_}

    def _embed(self) -> None:
        if self._encoder is None:
            self._encoder = SBERTEncoder()
        t0 = time.perf_counter()
        self._emb = np.asarray(self._encoder.encode(self._texts), dtype=np.float32)
        self.timings_["embed"] = time.perf_counter() - t0

    # ---- step 3: quality and description ---------------------------------------
    def silhouette_score(self, sample_size: int = 2000, random_state: int = 0) -> float:
        """
        Mean silhouette (cosine) on a random sample, in the method's own space
        (SBERT embeddings, or GSDMM term counts). NOT comparable with Stage 1/2 values:
        use `profile()` + TransitionModel.silhouette_score() for a common reference.
        """
        self._need_labels()
        n = len(self._sequences)
        idx = np.random.default_rng(random_state).choice(n, size=min(n, sample_size), replace=False)
        F = self._features()
        F = F[idx].toarray() if sparse.issparse(F) else np.asarray(F[idx], dtype=float)
        F = _l2(F)
        D = np.clip(1.0 - F @ F.T, 0.0, 2.0)
        np.fill_diagonal(D, 0.0)
        lab = self.labels_[idx]
        if len(np.unique(lab)) < 2:
            raise ValueError("The sample holds a single cluster; silhouette is undefined.")
        return float(silhouette_samples_from_distances(D, lab).mean())

    def describe(self, top_n: int = 5, n_examples: int = 2) -> List[Dict[str, Any]]:
        """Per cluster: size, mean length, distinctive terms and the sessions closest to its centre."""
        self._need_labels()
        terms = distinctive_terms(self._X, self._vocab, self.labels_, top_n)
        ex = exemplar_indices(self._features(), self.labels_, n_examples)
        out = []
        for c in range(self.n_clusters_found_):
            members = np.flatnonzero(self.labels_ == c)
            out.append({"cluster": c, "size": int(len(members)), "share": len(members) / len(self._sequences),
                        "mean_length": float(np.mean([len(self._sequences[i]) for i in members])),
                        "top_terms": terms[c], "example_indices": ex[c].tolist(),
                        "examples": [self._sequences[i] for i in ex[c]],
                        "example_texts": [self._texts[i] for i in ex[c]]})
        return out

    def profile(self, k_gram: int = 2, event_map=None):
        """
        The Stage 2 Markov profile (drop-off, conversion, paths) of THESE clusters.
        event_map: optional function session -> session applied before the chains are fitted,
        e.g. `lambda s: [e.split("_")[0] for e in s]` to profile actions instead of categories
        (with category tokens the chain has thousands of states).
        """
        self._need_labels()
        from ..transitions.model import TransitionModel         # local import: avoids a package cycle
        seqs = self._sequences if event_map is None else [list(event_map(s)) for s in self._sequences]
        return TransitionModel(k=k_gram).fit_kgrams(seqs).assign_labels(self.labels_).fit_markov_chain()

    # ---- read-only views and helpers -------------------------------------------
    @property
    def texts(self) -> List[str]:
        return list(self._texts)

    @property
    def embeddings(self) -> Optional[np.ndarray]:
        return self._emb

    def _features(self):
        return self._emb if self.method_ == "sbert" else self._X

    def _need_labels(self) -> None:
        if self.labels_ is None:
            raise ValueError("No clustering yet. Call cluster() first.")
