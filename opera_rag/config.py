"""Configuration for the OPERA-RAG reference implementation.

The defaults encode the framework specification of Section 3 of the paper.
Every value that appears in an audit event is sourced from this object, so the
audit log is a faithful record of the configuration that produced an answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Literal, Optional

# --------------------------------------------------------------------------
# Framework defaults (Section 3)
# --------------------------------------------------------------------------

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

DEFAULT_EMBEDDING = "Snowflake/snowflake-arctic-embed-m-v1.5"
DEFAULT_EMBEDDING_QUANTIZATION = "fp32"

DEFAULT_GENERATOR = "qwen2.5:7b-instruct-q4_K_M"
DEFAULT_GENERATOR_QUANTIZATION = "Q4_K_M"

DEFAULT_RRF_K = 60
DEFAULT_TOP_K = 5

AUDIT_SCHEMA_VERSION = "1.0"
DEFAULT_POLICY_ID = "opera-rag-default-v1"
DEFAULT_RETENTION_DAYS = 365


@dataclass
class IngestionConfig:
    """Section 3.2 — ingestion and indexing."""

    source_dir: Path = Path("docs")
    extractor: Literal["docling", "pypdf"] = "docling"
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    separators: list[str] = field(default_factory=lambda: list(DEFAULT_SEPARATORS))


@dataclass
class EmbeddingConfig:
    """Section 3.2 — embedding backend."""

    backend: Literal["sentence-transformers", "lsa-stub"] = "sentence-transformers"
    model_id: str = DEFAULT_EMBEDDING
    quantization: str = DEFAULT_EMBEDDING_QUANTIZATION
    batch_size: int = 16
    # arctic-embed is trained with an asymmetric query prefix
    query_prefix: str = "Represent this sentence for searching relevant passages: "


@dataclass
class RetrievalConfig:
    """Section 3.3 — hybrid retrieval with reciprocal rank fusion."""

    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    rrf_k: int = DEFAULT_RRF_K
    top_k: int = DEFAULT_TOP_K
    candidate_k: int = 20  # per-arm depth before fusion
    reranker_id: Optional[str] = None


@dataclass
class GenerationConfig:
    """Section 3.4 — generation with a quantized small language model."""

    backend: Literal["ollama", "extractive-stub"] = "ollama"
    model_id: str = DEFAULT_GENERATOR
    quantization: str = DEFAULT_GENERATOR_QUANTIZATION
    prompt_template: Literal["plain", "structured", "claim_first"] = "structured"
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int = 42
    ollama_host: str = "http://127.0.0.1:11434"
    timeout_s: int = 600


@dataclass
class GovernanceConfig:
    """Section 3.6 — governance and observability."""

    enabled: bool = True
    audit_path: Path = Path("audit/opera_rag_audit.jsonl")
    policy_id: str = DEFAULT_POLICY_ID
    retention_days: int = DEFAULT_RETENTION_DAYS
    # 'hash-only' stores digests of query and answer; 'retain-text' stores the
    # plaintext as well and is intended for consented or non-personal workloads.
    redaction_mode: Literal["hash-only", "retain-text"] = "hash-only"
    # Salt for pseudonymous identifiers. In deployment this is read from the
    # environment and rotated per retention period.
    identifier_salt: str = "opera-rag-reference-salt"
    hash_chain: bool = True


@dataclass
class OperaRagConfig:
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    governance: GovernanceConfig = field(default_factory=GovernanceConfig)
    index_dir: Path = Path("index/lancedb")
    table_name: str = "opera_rag_chunks"

    def to_dict(self) -> dict:
        d = asdict(self)

        def _stringify(obj):
            if isinstance(obj, dict):
                return {k: _stringify(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_stringify(v) for v in obj]
            if isinstance(obj, Path):
                return str(obj)
            return obj

        return _stringify(d)


def validation_config(base: OperaRagConfig | None = None) -> OperaRagConfig:
    """Return a configuration that runs without any model download.

    This exists so the pipeline and, above all, the governance layer can be
    exercised end to end on a machine with no access to model weights. The
    substituted components are labelled as stubs in the audit event so that a
    validation run can never be mistaken for a deployment run.
    """
    cfg = base or OperaRagConfig()
    cfg.ingestion.extractor = "pypdf"
    cfg.embedding.backend = "lsa-stub"
    cfg.embedding.model_id = "lsa-tfidf-256d-STUB"
    cfg.embedding.quantization = "fp32"
    cfg.generation.backend = "extractive-stub"
    cfg.generation.model_id = "extractive-baseline-STUB"
    cfg.generation.quantization = "none"
    return cfg
