"""Section 3.6 — governance and observability.

This module is the architectural hook that Experiment 9 demonstrates. It turns
each request into one structured, schema-validated, tamper-evident audit event,
derives the client-facing transparency payload from that same event, and
asserts that no data left the deployment boundary.

Three properties are deliberate:

1.  The audit record is *derived*, not *duplicated*. The transparency payload
    returned to the user is a projection of the stored event, so what a user is
    told and what an auditor later reads cannot drift apart.
2.  Personal and content data are stored as digests by default. The event
    proves which text was used without retaining that text.
3.  Events are chained by hash. Deleting or altering a past event breaks the
    chain, which converts the log from a record that is merely written into a
    record that can be checked.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import AUDIT_SCHEMA_VERSION, GovernanceConfig

GENESIS_HASH = "0" * 64


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pseudonymize(identifier: str, salt: str) -> str:
    """Salted digest of a user identifier (data minimisation, ISO/IEC 42001)."""
    return hashlib.sha256(f"{salt}|{identifier}".encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


# --------------------------------------------------------------------------
# Event construction
# --------------------------------------------------------------------------


@dataclass
class AuditEvent:
    """The OPERA-RAG audit event, version 1.0.

    Field names from the Section 3.6 specification are preserved verbatim.
    Fields added during Experiment 9 are grouped at the end.
    """

    # --- specification fields (Section 3.6) ---
    event_id: str
    timestamp: str
    model_id: str
    model_quantization: str
    embedding_id: str
    embedding_quantization: str
    retrieved_chunks: list[dict[str, Any]]
    ragas_scores: Optional[dict[str, float]]
    judge_id: Optional[str]
    user_id_hash: str
    latency_ms: int
    egress: bool

    # --- fields added in Experiment 9 ---
    schema_version: str = AUDIT_SCHEMA_VERSION
    query_hash: str = ""
    query_text: Optional[str] = None
    answer_hash: str = ""
    answer_chars: int = 0
    refusal: bool = False
    retriever_id: str = ""
    rrf_k: Optional[int] = None
    top_k: int = 0
    reranker_id: Optional[str] = None
    prompt_template_id: str = ""
    prompt_template_hash: str = ""
    extractor_id: str = ""
    chunk_size: int = 0
    chunk_overlap: int = 0
    corpus_fingerprint: str = ""
    index_id: str = ""
    timing_ms: dict[str, float] = field(default_factory=dict)
    peak_rss_mb: Optional[float] = None
    egress_targets: list[str] = field(default_factory=list)
    policy_id: str = ""
    retention_days: int = 0
    redaction_mode: str = ""
    prev_event_hash: str = GENESIS_HASH
    event_hash: str = ""

    def canonical_json(self, exclude_hash: bool = True) -> str:
        d = self.to_dict()
        if exclude_hash:
            d.pop("event_hash", None)
        return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)

    def seal(self) -> "AuditEvent":
        """Compute the integrity digest over every other field."""
        self.event_hash = hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()
        return self


# --------------------------------------------------------------------------
# Emitter
# --------------------------------------------------------------------------


class AuditLogger:
    """Append-only, hash-chained JSON Lines audit log."""

    def __init__(self, cfg: GovernanceConfig):
        self.cfg = cfg
        self.path = Path(cfg.audit_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._prev_hash = self._load_tail_hash()

    def _load_tail_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return GENESIS_HASH
        last = None
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last = line
        if last is None:
            return GENESIS_HASH
        return json.loads(last).get("event_hash", GENESIS_HASH)

    def emit(self, event: AuditEvent) -> tuple[AuditEvent, int]:
        """Seal, append and flush one event. Returns the event and bytes written."""
        if self.cfg.hash_chain:
            event.prev_event_hash = self._prev_hash
        event.seal()
        line = json.dumps(event.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
        payload = line.encode("utf-8")
        with self.path.open("ab") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        self._prev_hash = event.event_hash
        return event, len(payload)

    # -- verification ------------------------------------------------------

    def verify_chain(self) -> dict[str, Any]:
        """Recompute every digest and every link. Used as the audit-time check."""
        prev = GENESIS_HASH
        n = 0
        broken: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                n += 1
                d = json.loads(line)
                stored = d.get("event_hash", "")
                body = {k: v for k, v in d.items() if k != "event_hash"}
                recomputed = hashlib.sha256(
                    json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                if recomputed != stored:
                    broken.append({"line": lineno, "reason": "digest mismatch"})
                if d.get("prev_event_hash") != prev:
                    broken.append({"line": lineno, "reason": "chain break"})
                prev = stored
        return {"events": n, "valid": not broken, "violations": broken}


# --------------------------------------------------------------------------
# EU AI Act Article 13 transparency payload
# --------------------------------------------------------------------------


def transparency_payload(event: AuditEvent, chunk_titles: dict[str, str] | None = None) -> dict[str, Any]:
    """Project the stored audit event into the disclosure returned to the client.

    Article 13 requires that a deployed system's operation be sufficiently
    transparent for a user to interpret its output. The payload therefore
    discloses the system's identity and version, the evidence used, the quality
    scores attached to the answer, the performance actually delivered, and the
    data-handling posture. It is computed from the event so that the disclosure
    and the record are the same object seen from two sides.
    """
    titles = chunk_titles or {}
    return {
        "disclosure_version": "1.0",
        "generated_by_ai": True,
        "system": {
            "name": "OPERA-RAG",
            "generator_model": event.model_id,
            "generator_quantization": event.model_quantization,
            "embedding_model": event.embedding_id,
            "retrieval_strategy": event.retriever_id,
            "corpus_fingerprint": event.corpus_fingerprint[:16],
        },
        "evidence": [
            {
                "rank": c["rank"],
                "source_document": titles.get(c["chunk_id"], c.get("source_doc", "")),
                "chunk_id": c["chunk_id"],
                "content_digest": c["hash"][:16],
                "fusion_score": c["score"],
                "retrieved_by": c.get("fusion_sources", []),
            }
            for c in event.retrieved_chunks
        ],
        "quality": {
            "automated_scores": event.ragas_scores,
            "scored_by": event.judge_id,
            "answer_declined": event.refusal,
            "caveat": (
                "Scores are produced by an automated evaluator, not a human "
                "reviewer, and describe the answer's grounding in the retrieved "
                "evidence rather than its real-world correctness."
            ),
        },
        "performance": {"end_to_end_latency_ms": event.latency_ms},
        "data_handling": {
            "left_deployment_boundary": event.egress,
            "external_recipients": event.egress_targets,
            "query_retained_as": event.redaction_mode,
            "retention_days": event.retention_days,
            "policy_id": event.policy_id,
        },
        "audit_reference": {"event_id": event.event_id, "event_hash": event.event_hash[:16]},
    }


# --------------------------------------------------------------------------
# Egress assertion
# --------------------------------------------------------------------------

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def classify_egress(endpoints: list[str]) -> tuple[bool, list[str]]:
    """Return (egress_occurred, external_targets) for the endpoints contacted.

    Any endpoint that is not loopback counts as egress. The framework's claim of
    zero egress is asserted per request rather than argued in prose.
    """
    external = []
    for ep in endpoints:
        host = ep.split("//")[-1].split("/")[0].split(":")[0]
        if host not in _LOCAL_HOSTS:
            external.append(ep)
    return (len(external) > 0), external


def new_event_id() -> str:
    return str(uuid.uuid4())
