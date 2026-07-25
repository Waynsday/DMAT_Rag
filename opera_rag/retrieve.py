"""Sections 3.2 and 3.3 — LanceDB index, BM25 index, and RRF fusion.

The retriever is hybrid by default. Both arms are always executed and always
recorded, so an audit event shows not only which chunks were used but which
retrieval arm surfaced them and at what rank. That per-arm attribution is what
lets a reviewer reconstruct why a particular piece of evidence was in context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .config import RetrievalConfig
from .embed import Embedder
from .ingest import Chunk

_TOKEN = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source_doc: str
    hash: str
    rank: int
    score: float
    dense_rank: Optional[int]
    bm25_rank: Optional[int]
    fusion_sources: list[str]


class BM25Index:
    """Okapi BM25 over the chunk collection (k1 = 1.5, b = 0.75)."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunk_ids = [c.chunk_id for c in chunks]
        self.docs = [_tokenize(c.text) for c in chunks]
        self.doc_len = np.array([len(d) for d in self.docs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if len(self.doc_len) else 0.0
        self.vocab: dict[str, int] = {}
        postings: list[dict[int, int]] = []
        for doc in self.docs:
            counts: dict[int, int] = {}
            for tok in doc:
                idx = self.vocab.setdefault(tok, len(self.vocab))
                counts[idx] = counts.get(idx, 0) + 1
            postings.append(counts)
        n_docs, n_terms = len(self.docs), len(self.vocab)
        self.tf = np.zeros((n_docs, n_terms), dtype=np.float32)
        for i, counts in enumerate(postings):
            for j, c in counts.items():
                self.tf[i, j] = c
        df = (self.tf > 0).sum(axis=0).astype(np.float32)
        self.idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        q_idx = [self.vocab[t] for t in _tokenize(query) if t in self.vocab]
        if not q_idx:
            return []
        tf = self.tf[:, q_idx]
        denom = tf + self.k1 * (1 - self.b + self.b * (self.doc_len[:, None] / (self.avgdl or 1.0)))
        scores = ((tf * (self.k1 + 1)) / np.where(denom == 0, 1e-9, denom) * self.idf[q_idx]).sum(axis=1)
        order = np.argsort(-scores)[:k]
        return [(self.chunk_ids[i], float(scores[i])) for i in order if scores[i] > 0]


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        cfg: RetrievalConfig,
        index_dir: Path,
        table_name: str,
    ):
        import lancedb

        self.cfg = cfg
        self.embedder = embedder
        self.by_id = {c.chunk_id: c for c in chunks}

        vectors = embedder.encode_documents([c.text for c in chunks])
        rows = [
            {
                "chunk_id": c.chunk_id,
                "text": c.text,
                "source_doc": c.source_doc,
                "hash": c.hash,
                "vector": vectors[i].tolist(),
            }
            for i, c in enumerate(chunks)
        ]
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(index_dir))
        if table_name in self.db.table_names():
            self.db.drop_table(table_name)
        self.table = self.db.create_table(table_name, data=rows)
        self.index_id = f"lancedb::{table_name}"
        self.bm25 = BM25Index(chunks)

    def _dense(self, query: str, k: int) -> list[tuple[str, float]]:
        qv = self.embedder.encode_query(query)
        res = self.table.search(qv.tolist()).limit(k).to_list()
        # LanceDB returns L2 distance; convert to a similarity for reporting.
        return [(r["chunk_id"], float(1.0 / (1.0 + r["_distance"]))) for r in res]

    def retrieve(self, query: str) -> tuple[list[RetrievedChunk], dict]:
        ck = self.cfg.candidate_k
        dense = self._dense(query, ck) if self.cfg.mode in ("hybrid", "dense") else []
        lexical = self.bm25.search(query, ck) if self.cfg.mode in ("hybrid", "bm25") else []

        dense_rank = {cid: i + 1 for i, (cid, _) in enumerate(dense)}
        bm25_rank = {cid: i + 1 for i, (cid, _) in enumerate(lexical)}

        # Reciprocal rank fusion, Section 3.3
        k_const = self.cfg.rrf_k
        fused: dict[str, float] = {}
        for cid, r in dense_rank.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k_const + r)
        for cid, r in bm25_rank.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k_const + r)

        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[: self.cfg.top_k]
        out: list[RetrievedChunk] = []
        for rank, (cid, score) in enumerate(ordered, start=1):
            c = self.by_id[cid]
            sources = []
            if cid in dense_rank:
                sources.append("dense")
            if cid in bm25_rank:
                sources.append("bm25")
            out.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=c.text,
                    source_doc=c.source_doc,
                    hash=c.hash,
                    rank=rank,
                    score=round(score, 6),
                    dense_rank=dense_rank.get(cid),
                    bm25_rank=bm25_rank.get(cid),
                    fusion_sources=sources,
                )
            )

        diagnostics = {
            "dense_candidates": len(dense),
            "bm25_candidates": len(lexical),
            "fused_pool": len(fused),
            "overlap": len(set(dense_rank) & set(bm25_rank)),
        }
        return out, diagnostics
