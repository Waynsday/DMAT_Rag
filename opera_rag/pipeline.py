"""End-to-end OPERA-RAG request pipeline with integrated audit emission."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from .audit import (
    AuditEvent,
    AuditLogger,
    classify_egress,
    new_event_id,
    pseudonymize,
    sha256_hex,
    transparency_payload,
    utc_now_iso,
)
from .config import OperaRagConfig
from .embed import build_embedder
from .generate import ExtractiveStubGenerator, build_generator, render_prompt
from .ingest import chunk_documents, corpus_fingerprint, extract
from .retrieve import HybridRetriever


def _peak_rss_mb() -> Optional[float]:
    try:
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kilobytes, macOS reports bytes.
        import sys

        return round(kb / 1024, 1) if sys.platform != "darwin" else round(kb / 1024 / 1024, 1)
    except Exception:
        return None


class OperaRag:
    def __init__(self, cfg: OperaRagConfig):
        self.cfg = cfg
        docs = extract(cfg.ingestion.source_dir, cfg.ingestion.extractor)
        self.chunks = chunk_documents(docs, cfg.ingestion)
        self.corpus_fingerprint = corpus_fingerprint(self.chunks)
        self.n_documents = len(docs)
        self.embedder = build_embedder(cfg.embedding)
        self.retriever = HybridRetriever(
            self.chunks, self.embedder, cfg.retrieval, cfg.index_dir, cfg.table_name
        )
        self.generator = build_generator(cfg.generation)
        self.audit = AuditLogger(cfg.governance) if cfg.governance.enabled else None

    # ------------------------------------------------------------------
    def answer(
        self,
        query: str,
        user_id: str = "anonymous",
        ragas_scores: Optional[dict[str, float]] = None,
        judge_id: Optional[str] = None,
        emit_audit: bool = True,
    ) -> dict[str, Any]:
        cfg = self.cfg
        t0 = time.perf_counter()

        t_r0 = time.perf_counter()
        retrieved, diagnostics = self.retriever.retrieve(query)
        t_retrieval = (time.perf_counter() - t_r0) * 1000

        prompt, prompt_hash = render_prompt(cfg.generation.prompt_template, query, retrieved)

        t_g0 = time.perf_counter()
        if isinstance(self.generator, ExtractiveStubGenerator):
            self.generator.bind_context(retrieved)
        gen = self.generator.generate(prompt)
        t_generation = (time.perf_counter() - t_g0) * 1000

        endpoints = [cfg.generation.ollama_host] if cfg.generation.backend == "ollama" else []
        egress, external = classify_egress(endpoints)

        t_total_no_audit = (time.perf_counter() - t0) * 1000

        event: Optional[AuditEvent] = None
        payload: Optional[dict[str, Any]] = None
        audit_bytes = 0
        t_audit = 0.0

        if emit_audit and self.audit is not None:
            t_a0 = time.perf_counter()
            gov = cfg.governance
            event = AuditEvent(
                event_id=new_event_id(),
                timestamp=utc_now_iso(),
                model_id=self.generator.model_id,
                model_quantization=self.generator.quantization,
                embedding_id=self.embedder.model_id,
                embedding_quantization=self.embedder.quantization,
                retrieved_chunks=[
                    {
                        "chunk_id": c.chunk_id,
                        "hash": c.hash,
                        "rank": c.rank,
                        "score": c.score,
                        "source_doc": c.source_doc,
                        "dense_rank": c.dense_rank,
                        "bm25_rank": c.bm25_rank,
                        "fusion_sources": c.fusion_sources,
                    }
                    for c in retrieved
                ],
                ragas_scores=ragas_scores,
                judge_id=judge_id,
                user_id_hash=pseudonymize(user_id, gov.identifier_salt),
                latency_ms=int(round(t_total_no_audit)),
                egress=egress,
                query_hash=sha256_hex(query),
                query_text=query if gov.redaction_mode == "retain-text" else None,
                answer_hash=sha256_hex(gen.answer),
                answer_chars=len(gen.answer),
                refusal=gen.refusal,
                retriever_id=f"{cfg.retrieval.mode}-rrf" if cfg.retrieval.mode == "hybrid" else cfg.retrieval.mode,
                rrf_k=cfg.retrieval.rrf_k if cfg.retrieval.mode == "hybrid" else None,
                top_k=cfg.retrieval.top_k,
                reranker_id=cfg.retrieval.reranker_id,
                prompt_template_id=cfg.generation.prompt_template,
                prompt_template_hash=prompt_hash,
                extractor_id=cfg.ingestion.extractor,
                chunk_size=cfg.ingestion.chunk_size,
                chunk_overlap=cfg.ingestion.chunk_overlap,
                corpus_fingerprint=self.corpus_fingerprint,
                index_id=self.retriever.index_id,
                timing_ms={
                    "retrieval": round(t_retrieval, 2),
                    "generation": round(t_generation, 2),
                    "evaluation": 0.0,
                },
                peak_rss_mb=_peak_rss_mb(),
                egress_targets=external,
                policy_id=gov.policy_id,
                retention_days=gov.retention_days,
                redaction_mode=gov.redaction_mode,
            )
            event, audit_bytes = self.audit.emit(event)
            t_audit = (time.perf_counter() - t_a0) * 1000
            payload = transparency_payload(event)

        return {
            "answer": gen.answer,
            "retrieved": retrieved,
            "diagnostics": diagnostics,
            "prompt": prompt,
            "audit_event": event,
            "transparency": payload,
            "timing_ms": {
                "retrieval": t_retrieval,
                "generation": t_generation,
                "audit": t_audit,
                "total_excluding_audit": t_total_no_audit,
                "total_including_audit": t_total_no_audit + t_audit,
            },
            "audit_bytes": audit_bytes,
        }
