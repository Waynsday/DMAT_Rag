"""Section 3.2 — document extraction and chunking.

Two extraction backends are provided behind one interface. Docling is the
framework default because it preserves document structure; the PyPDF backend is
a dependency-light fallback used when Docling cannot be installed. Whichever
backend runs is recorded in the audit event.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import IngestionConfig


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source_doc: str
    ordinal: int

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------


def _extract_docling(paths: Iterable[Path]) -> list[tuple[str, str]]:
    from docling.document_converter import DocumentConverter  # type: ignore

    converter = DocumentConverter()
    out = []
    for p in paths:
        result = converter.convert(str(p))
        out.append((p.name, result.document.export_to_text()))
    return out


def _extract_pypdf(paths: Iterable[Path]) -> list[tuple[str, str]]:
    from pypdf import PdfReader

    out = []
    for p in paths:
        reader = PdfReader(str(p))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
        out.append((p.name, text))
    return out


def extract(source_dir: Path, extractor: str) -> list[tuple[str, str]]:
    paths = sorted(Path(source_dir).glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"no PDF files under {source_dir}")
    if extractor == "docling":
        try:
            return _extract_docling(paths)
        except ImportError:
            raise RuntimeError(
                "extractor='docling' requested but docling is not installed; "
                "install it or set extractor='pypdf'"
            )
    return _extract_pypdf(paths)


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------


def _split_recursive(text: str, size: int, overlap: int, separators: list[str]) -> list[str]:
    """Recursive character splitter equivalent to the one used in Experiments 1-5.

    Reimplemented here rather than imported from LangChain so that the reference
    implementation carries no orchestration-framework dependency.
    """
    if len(text) <= size:
        return [text] if text.strip() else []

    sep = ""
    for candidate in separators:
        if candidate and candidate in text:
            sep = candidate
            break

    if sep == "":
        pieces = [text[i : i + size] for i in range(0, len(text), size - overlap)]
        return [p for p in pieces if p.strip()]

    parts = text.split(sep)
    chunks: list[str] = []
    buf = ""
    for part in parts:
        candidate = part if not buf else buf + sep + part
        if len(candidate) <= size:
            buf = candidate
            continue
        if buf:
            chunks.append(buf)
            tail = buf[-overlap:] if overlap else ""
            buf = (tail + sep + part) if tail else part
        else:
            chunks.extend(_split_recursive(part, size, overlap, separators[1:] or [""]))
            buf = ""
    if buf.strip():
        chunks.append(buf)
    return [c for c in chunks if c.strip()]


def chunk_documents(docs: list[tuple[str, str]], cfg: IngestionConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source_doc, text in docs:
        pieces = _split_recursive(text, cfg.chunk_size, cfg.chunk_overlap, list(cfg.separators))
        for i, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    chunk_id=f"{source_doc}::{i:05d}",
                    text=piece,
                    source_doc=source_doc,
                    ordinal=i,
                )
            )
    return chunks


def corpus_fingerprint(chunks: list[Chunk]) -> str:
    """Stable digest over the indexed corpus.

    Recorded in every audit event so that an answer can be tied to the exact
    corpus state that produced it, which is what makes a retrospective audit
    meaningful after the corpus has been updated.
    """
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda c: c.chunk_id):
        h.update(c.chunk_id.encode("utf-8"))
        h.update(c.hash.encode("utf-8"))
    return h.hexdigest()
