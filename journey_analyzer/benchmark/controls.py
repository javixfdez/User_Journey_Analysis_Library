"""
controls.py - Labelled synthetic datasets for the benchmark.

WHY: on real data there is no ground truth, so ARI cannot be computed. These controls
have KNOWN groups and each one favours a different kind of method, which keeps the
benchmark from rewarding only the approach that matches how the data were generated:

    "dynamics"  3 groups with different transition behaviour (buyer / browser / bouncer
                Markov chains). Any method can work; Stage 2's home ground.
    "order"     2 groups with the SAME events in opposite order. Needs order-aware methods.
    "synonyms"  "dynamics", but half the sessions use synonyms (login -> sign_in).
                Needs word meaning: only an encoder that knows language can bridge it.

Every control is seeded, so a seed always reproduces the same sessions.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

__all__ = ["make_control", "CONTROLS", "CHAINS", "SYNONYMS"]

# transition probabilities of each behaviour; "<S>" = start, "END" = end of session
CHAINS: Dict[str, dict] = {
    "buyer": {"<S>": {"login": 1.0}, "login": {"product_view": 0.8, "page_view": 0.2},
              "page_view": {"product_view": 0.8, "click": 0.2}, "click": {"product_view": 0.7, "END": 0.3},
              "product_view": {"add_to_cart": 0.6, "product_view": 0.2, "page_view": 0.2},
              "add_to_cart": {"purchase": 0.8, "product_view": 0.2}, "purchase": {"logout": 0.7, "END": 0.3},
              "logout": {"END": 1.0}},
    "browser": {"<S>": {"login": 0.5, "page_view": 0.5}, "login": {"page_view": 1.0},
                "page_view": {"click": 0.5, "page_view": 0.25, "product_view": 0.15, "END": 0.1},
                "click": {"page_view": 0.6, "click": 0.3, "END": 0.1},
                "product_view": {"page_view": 0.7, "click": 0.2, "END": 0.1}},
    "bouncer": {"<S>": {"login": 0.6, "page_view": 0.4}, "login": {"page_view": 0.7, "logout": 0.3},
                "page_view": {"END": 0.6, "logout": 0.4}, "logout": {"END": 1.0}},
}
SYNONYMS = {"login": "sign_in", "logout": "sign_out", "page_view": "browse", "product_view": "item_detail",
            "click": "tap", "add_to_cart": "basket_add", "purchase": "checkout_done"}
CONTROLS = ("dynamics", "order", "synonyms")


def _walk(chain: dict, rng: np.random.Generator, max_len: int = 20) -> List[str]:
    seq, state = [], "<S>"
    while len(seq) < max_len:
        options = chain[state]
        state = str(rng.choice(list(options), p=list(options.values())))
        if state == "END":
            break
        seq.append(state)
    return seq


def make_control(name: str, seed: int = 0, n: int = 600) -> Tuple[List[List[str]], np.ndarray]:
    """
    Return (sessions, true group labels as integers 0..g-1) with about `n` sessions in total.
    Sessions are shuffled, so the first N of them are a random sample.
    """
    if name not in CONTROLS:
        raise ValueError(f"name must be one of {CONTROLS}.")
    rng = np.random.default_rng(seed)
    X: List[List[str]] = []
    y: List[int] = []
    if name in ("dynamics", "synonyms"):
        groups = list(CHAINS)
        for g, chain in enumerate(groups):
            for _ in range(n // len(groups)):
                X.append(_walk(CHAINS[chain], rng)); y.append(g)
        if name == "synonyms":
            sub = np.random.default_rng(seed + 100)
            X = [[SYNONYMS[e] for e in s] if sub.random() < 0.5 else s for s in X]
    else:
        forward = ["page_view", "click", "product_view", "add_to_cart", "purchase"]
        for g, template in enumerate((forward, forward[::-1])):
            for _ in range(n // 2):
                s = [e for e in template if rng.random() > 0.1]          # 10% of events dropped
                X.append(s if len(s) >= 2 else list(template)); y.append(g)
    perm = rng.permutation(len(X))
    return [X[i] for i in perm], np.asarray(y)[perm]
