# journey_analyzer/semantic/__init__.py
# Stage 3 (STTM + SBERT). Importing is cheap: PyTorch / sentence-transformers load only on first use.
from .describe import distinctive_terms, exemplar_indices
from .gsdmm import GSDMM
from .model import SemanticNLPModel
from .rendering import session_to_text, session_tokens
from .sbert import HashingEncoder, SBERTEncoder
from .terms import build_term_matrix, make_terms

__all__ = ["SemanticNLPModel", "GSDMM", "SBERTEncoder", "HashingEncoder",
           "session_to_text", "session_tokens", "make_terms", "build_term_matrix",
           "distinctive_terms", "exemplar_indices"]
