"""OPERA-RAG: on-premise, privacy-preserving, resource-aware RAG.

Reference implementation of the framework specified in Section 3 of the paper.
"""

from .config import OperaRagConfig, validation_config  # noqa: F401
from .pipeline import OperaRag  # noqa: F401

__version__ = "1.0.0"
