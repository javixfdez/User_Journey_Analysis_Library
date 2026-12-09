"""
rendering.py - Turn a session (list of event tokens) into text for NLP models.

WHY THIS STEP EXISTS
--------------------
A language model reads a STRING, so how we write the session down decides what it
can learn. Two simple choices are exposed, and both come from the project plan
(Experiment 4, "journey coherence"):

  window : keep only the LAST n events. Mean pooling averages all words, so a long
           session is dominated by its repeated browsing; the end of the session
           (cart, purchase, exit) is what usually matters.
  rle    : collapse a run of the same event ("viewed x3"), so a loop does not drown
           the rest of the session.

Token format understood (the one produced by the preprocessing notebooks):
    "view_electronics.smartphone" -> "viewed electronics smartphone"
    "cart_..." -> "added ... to cart",  "purchase_..." / "transaction" -> "purchased ..."
    "login", "page_view" (no known action) -> plain words: "login", "page view"
    numeric category ("view_2053013555631882655") or no category -> "viewed item"
Natural wording is used because SBERT was trained on ordinary sentences.
"""

import re
from typing import List, Sequence

__all__ = ["session_tokens", "session_to_text"]

_TEMPLATES = {
    "view": "viewed {c}", "cart": "added {c} to cart", "addtocart": "added {c} to cart",
    "add_to_cart": "added {c} to cart", "purchase": "purchased {c}", "transaction": "purchased {c}",
}
_ACTIONS = sorted(_TEMPLATES, key=len, reverse=True)       # longest first
_NUMERIC = re.compile(r"^\d+$")


def session_tokens(session: Sequence[str], window: int = None) -> List[str]:
    """Event tokens (lower-case), keeping only the last `window` events if given."""
    toks = [str(e).strip().lower() for e in session]
    return toks[-window:] if window else toks


def _event_text(token: str) -> str:
    for action in _ACTIONS:
        if token == action or token.startswith(action + "_"):
            category = token[len(action) + 1:]
            phrase = "item" if (not category or _NUMERIC.match(category)) else \
                category.replace(".", " ").replace("_", " ")
            return _TEMPLATES[action].format(c=phrase)
    return token.replace(".", " ").replace("_", " ")


def session_to_text(session: Sequence[str], window: int = None, rle: bool = False) -> str:
    """The text the encoder sees, e.g. 'viewed electronics smartphone x3, added electronics smartphone to cart'."""
    items: List[List] = []
    for t in session_tokens(session, window):
        if rle and items and items[-1][0] == t:
            items[-1][1] += 1
        else:
            items.append([t, 1])
    return ", ".join(_event_text(t) + (f" x{n}" if n > 1 else "") for t, n in items)
