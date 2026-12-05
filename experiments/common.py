"""Shared machinery for the OPERA-RAG experiment runners (Experiments 3, 4, 6, 7, 8).

Design rules, all of which exist to keep the paper honest:

* Every runner writes only under ``results/<experiment>/`` in the project root.
* Every long loop appends to a JSONL checkpoint and skips work already done, so
  an interrupted run resumes instead of restarting.
* ``--validation`` swaps in stub components (LSA encoder, extractive generator,
  hash-based judge). Validation output is written to ``results/_validation/``
  and stamped ``VALIDATION``; it proves the code path and must never be
  reported as a result.
* Each results directory carries a ``manifest.json`` describing the machine and
  the software that produced it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opera_rag.config import EmbeddingConfig, IngestionConfig, RetrievalConfig  # noqa: E402
from opera_rag.embed import build_embedder  # noqa: E402
from opera_rag.generate import render_prompt  # noqa: E402
from opera_rag.ingest import Chunk, chunk_documents, corpus_fingerprint, extract  # noqa: E402
from opera_rag.retrieve import HybridRetriever, RetrievedChunk  # noqa: E402

CORPUS_DIR = ROOT / "docs" / "E2.2_docs"
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA
OLLAMA = OLLAMA.replace("//0.0.0.0", "//127.0.0.1")  # a listen address is not a connect address on Windows

GEN_QWEN = "qwen2.5:7b-instruct-q4_K_M"
GEN_LLAMA = "llama3.1:8b-instruct-q4_K_M"
GEN_MISTRAL = "mistral:7b-instruct-q4_K_M"
CLOUD_JUDGE = "gpt-4o-mini"
# Context window requested from Ollama for every local call. Set explicitly because Ollama's default
# differs between versions and a prompt longer than the window is truncated without any error.
NUM_CTX = 8192
ARCTIC = "Snowflake/snowflake-arctic-embed-m-v1.5"
ARCTIC_PREFIX = "Represent this sentence for searching relevant passages: "


# --------------------------------------------------------------------------
# Paths, checkpoints, manifest
# --------------------------------------------------------------------------

def results_dir(name: str, validation: bool) -> Path:
    base = ROOT / "results" / ("_validation" if validation else "")
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_env() -> None:
    """Read KEY=VALUE lines from ``.env`` in the project root into os.environ."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8-sig").splitlines():  # -sig: Notepad on Windows may add a BOM
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def done_keys(path: Path, fields: Iterable[str]) -> set[tuple]:
    fields = list(fields)
    return {tuple(r.get(f) for f in fields) for r in read_jsonl(path)}


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def platform_tag() -> str:
    return f"{platform.system().lower()}-{platform.machine().lower()}"


def ollama_processes_rss_mb() -> float:
    """Resident memory of every running Ollama process, in MB (0 if none)."""
    import psutil

    total = 0
    for p in psutil.process_iter(["name", "memory_info"]):
        try:
            if "ollama" in (p.info["name"] or "").lower():
                total += p.info["memory_info"].rss
        except Exception:
            continue
    return round(total / 2**20, 1)


def ollama_memory_mb() -> dict:
    """Memory Ollama reports for its loaded models: total, and the part held in GPU memory.

    On a machine with a discrete GPU the model lives in VRAM, which resident-set size does
    not count, so this is the figure to report there. On Apple silicon memory is unified
    and Ollama reports the whole model as GPU-resident.
    """
    try:
        import requests

        models = requests.get(f"{OLLAMA}/api/ps", timeout=5).json().get("models", [])
        return {"ollama_model_mb": round(sum(m.get("size", 0) for m in models) / 2**20, 1),
                "ollama_vram_mb": round(sum(m.get("size_vram", 0) for m in models) / 2**20, 1)}
    except Exception:
        return {"ollama_model_mb": None, "ollama_vram_mb": None}


def self_rss_mb() -> float:
    import psutil

    return round(psutil.Process().memory_info().rss / 2**20, 1)


def torch_device() -> str:
    """Where the sentence-transformers encoders and the reranker run on this machine."""
    try:
        import torch

        if torch.cuda.is_available():
            return f"cuda ({torch.cuda.get_device_name(0)})"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "unknown (torch not importable)"


def write_manifest(out: Path, validation: bool, extra: Optional[dict] = None) -> dict:
    import psutil

    m = {
        "label": "VALIDATION (stub components) - NOT A RESULT" if validation else "MEASURED",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "platform_tag": platform_tag(),
        "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "python": sys.version.split()[0],
        "packages": {},
        "ollama": None,
    }
    for pkg in ("numpy", "lancedb", "sentence_transformers", "torch", "scipy", "faiss", "chromadb", "qdrant_client"):
        try:
            m["packages"][pkg] = __import__(pkg).__version__
        except Exception:
            pass
    m["torch_device"] = torch_device()
    m["ollama_num_ctx"] = NUM_CTX
    m["local_judge_output"] = JUDGE_OUTPUT
    if not validation:
        try:
            import requests

            m["ollama"] = {
                "version": requests.get(f"{OLLAMA}/api/version", timeout=5).json().get("version"),
                "models": {
                    x["name"]: x.get("digest", "")[:12]
                    for x in requests.get(f"{OLLAMA}/api/tags", timeout=5).json().get("models", [])
                },
            }
        except Exception as e:  # recorded, not fatal
            m["ollama"] = {"error": str(e)}
    if extra:
        m.update(extra)
    write_json(out / "manifest.json", m)
    return m


def bootstrap_ci(values, stat=np.median, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    v = np.asarray(list(values), dtype=float)
    if len(v) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(v, size=len(v), replace=True)) for _ in range(n_boot)]
    return float(stat(v)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


# --------------------------------------------------------------------------
# Corpus, embedding, retrieval
# --------------------------------------------------------------------------

def load_chunks(validation: bool, corpus_dir: Path = CORPUS_DIR) -> list[Chunk]:
    cfg = IngestionConfig(source_dir=corpus_dir, extractor="pypdf" if validation else "docling")
    chunks = chunk_documents(extract(cfg.source_dir, cfg.extractor), cfg)
    if not chunks:
        raise SystemExit(f"No chunks produced from {corpus_dir}; are the PDFs there?")
    if corpus_dir == CORPUS_DIR:
        check_corpus(chunks, validation)
    return chunks


def check_corpus(chunks: list[Chunk], validation: bool) -> None:
    """Stop if this machine's chunks are not the ones the question set was written from.

    Questions carry the chunk ids they were written from (the relevance labels of Experiment 4
    and the hit rate of Experiment 7). If extraction differs here, those labels point at the
    wrong text and nothing downstream would notice, so the run is refused instead.
    """
    qdir = ROOT / "results" / ("_validation" if validation else "") / "question_set"
    man, qpath = qdir / "manifest.json", qdir / "questions.jsonl"
    if not (man.exists() and qpath.exists()):
        return  # no question set yet (it is about to be built)
    want = json.loads(man.read_text(encoding="utf-8")).get("corpus_fingerprint")
    have = corpus_fingerprint(chunks)
    # Extractions that were compared chunk by chunk with the question set's and accepted as equivalent
    # (same chunk ids, differences documented) are listed, with the evidence, in corpus_equivalents.json.
    eq = qdir / "corpus_equivalents.json"
    accepted = {e["fingerprint"] for e in json.loads(eq.read_text(encoding="utf-8"))} if eq.exists() else set()
    if want and want != have and have not in accepted:
        log = ROOT / "results" / ("_validation" if validation else "") / "_logs"
        log.mkdir(parents=True, exist_ok=True)
        dump = log / f"chunks_{platform_tag()}.jsonl"
        dump.write_text("\n".join(json.dumps({"chunk_id": c.chunk_id, "hash": c.hash, "text": c.text}, ensure_ascii=False)
                                  for c in chunks), encoding="utf-8")
        raise SystemExit(
            "CORPUS MISMATCH: the chunks extracted on this machine differ from the ones the question set was\n"
            f"written from.\n  question set: {want}\n  this machine: {have} ({len(chunks)} chunks)\n"
            f"This machine's chunks were saved to {dump} for diagnosis. Nothing was run. Tell Claude.")


def embedding_cfg(validation: bool, model_id: str = ARCTIC, query_prefix: str = ARCTIC_PREFIX) -> EmbeddingConfig:
    if validation:
        return EmbeddingConfig(backend="lsa-stub", model_id="lsa-tfidf-256d-STUB", query_prefix="")
    return EmbeddingConfig(model_id=model_id, query_prefix=query_prefix)


def build_index(chunks: list[Chunk], validation: bool, index_dir: Path) -> HybridRetriever:
    emb = build_embedder(embedding_cfg(validation))
    return HybridRetriever(chunks, emb, RetrievalConfig(candidate_k=20), index_dir, "opera_rag_chunks")


@dataclass(frozen=True)
class Strategy:
    """One retrieval strategy of Experiments 6 and 7."""

    name: str
    mode: str  # dense | bm25 | rrf | cc
    rrf_k: int = 60
    alpha: float = 0.5
    rerank: bool = False


STRATEGIES = {
    "dense": Strategy("dense", "dense"),
    "bm25": Strategy("bm25", "bm25"),
    "hybrid_rrf60": Strategy("hybrid_rrf60", "rrf", rrf_k=60),
    "hybrid_rrf10": Strategy("hybrid_rrf10", "rrf", rrf_k=10),
    "hybrid_cc05": Strategy("hybrid_cc05", "cc", alpha=0.5),
    "hybrid_rrf60_rerank": Strategy("hybrid_rrf60_rerank", "rrf", rrf_k=60, rerank=True),
}

_RERANKER = None


def _rerank(query: str, cands: list[tuple[str, float]], by_id: dict, validation: bool) -> list[tuple[str, float]]:
    global _RERANKER
    if validation:  # stub: order by token overlap, labelled by the manifest
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        return sorted(
            ((cid, float(len(q & set(re.findall(r"[a-z0-9]+", by_id[cid].text.lower()))))) for cid, _ in cands),
            key=lambda kv: (-kv[1], kv[0]),
        )
    if _RERANKER is None:
        from sentence_transformers import CrossEncoder

        _RERANKER = CrossEncoder("BAAI/bge-reranker-base")
    scores = _RERANKER.predict([(query, by_id[cid].text) for cid, _ in cands])
    return sorted(zip([c for c, _ in cands], map(float, scores)), key=lambda kv: (-kv[1], kv[0]))


def _minmax(pairs: list[tuple[str, float]]) -> dict[str, float]:
    if not pairs:
        return {}
    s = np.array([p[1] for p in pairs], dtype=float)
    lo, hi = s.min(), s.max()
    return {cid: (float((x - lo) / (hi - lo)) if hi > lo else 1.0) for (cid, _), x in zip(pairs, s)}


def retrieve(hr: HybridRetriever, query: str, strat: Strategy, top_k: int, validation: bool = False) -> list[RetrievedChunk]:
    """Run one strategy over the shared LanceDB and BM25 indices."""
    ck = hr.cfg.candidate_k
    dense = hr._dense(query, ck) if strat.mode != "bm25" else []
    lex = hr.bm25.search(query, ck) if strat.mode != "dense" else []
    d_rank = {cid: i + 1 for i, (cid, _) in enumerate(dense)}
    b_rank = {cid: i + 1 for i, (cid, _) in enumerate(lex)}
    if strat.mode == "dense":
        fused = dict(dense)
    elif strat.mode == "bm25":
        fused = dict(lex)
    elif strat.mode == "rrf":
        fused = {}
        for ranks in (d_rank, b_rank):
            for cid, r in ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (strat.rrf_k + r)
    elif strat.mode == "cc":  # convex combination of min-max normalised scores
        dn, bn = _minmax(dense), _minmax(lex)
        fused = {c: strat.alpha * dn.get(c, 0.0) + (1 - strat.alpha) * bn.get(c, 0.0) for c in set(dn) | set(bn)}
    else:
        raise ValueError(strat.mode)
    ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    if strat.rerank:
        ordered = _rerank(query, ordered[:ck], hr.by_id, validation)
    out = []
    for rank, (cid, score) in enumerate(ordered[:top_k], start=1):
        c = hr.by_id[cid]
        out.append(
            RetrievedChunk(cid, c.text, c.source_doc, c.hash, rank, round(float(score), 6), d_rank.get(cid), b_rank.get(cid),
                           [s for s, r in (("dense", d_rank), ("bm25", b_rank)) if cid in r])
        )
    return out


# --------------------------------------------------------------------------
# Language-model clients
# --------------------------------------------------------------------------

def ollama_generate(model: str, prompt: str, max_tokens: int = 512, seed: int = 42, stream_timing: bool = False,
                    json_schema: Optional[dict] = None) -> dict:
    """Call a locally served model. With ``stream_timing`` also measure time to first token."""
    import requests

    body = {"model": model, "prompt": prompt, "stream": stream_timing,
            "options": {"temperature": 0.0, "num_predict": max_tokens, "seed": seed, "num_ctx": NUM_CTX}}
    if json_schema is not None:  # constrained decoding: the reply must be JSON matching this schema
        body["format"] = json_schema
    t0 = time.perf_counter()
    if not stream_timing:
        r = requests.post(f"{OLLAMA}/api/generate", json=body, timeout=900)
        r.raise_for_status()
        d = r.json()
        return {"text": d.get("response", "").strip(), "seconds": time.perf_counter() - t0, "ttft": None,
                "prompt_tokens": d.get("prompt_eval_count", 0), "completion_tokens": d.get("eval_count", 0)}
    ttft, parts, last = None, [], {}
    with requests.post(f"{OLLAMA}/api/generate", json=body, timeout=900, stream=True) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            d = json.loads(line)
            if d.get("response"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                parts.append(d["response"])
            if d.get("done"):
                last = d
    return {"text": "".join(parts).strip(), "seconds": time.perf_counter() - t0, "ttft": ttft,
            "prompt_tokens": last.get("prompt_eval_count", 0), "completion_tokens": last.get("eval_count", 0)}


def openai_generate(model: str, prompt: str, max_tokens: int = 512, json_mode: bool = False) -> dict:
    """The single deliberate egress point of the methodology (question set and judge J1)."""
    import requests

    load_env()
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set. Put it in dmat_dev/.env as OPENAI_API_KEY=...")
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    t0 = time.perf_counter()
    for attempt in range(6):
        r = requests.post("https://api.openai.com/v1/chat/completions", json=body,
                          headers={"Authorization": f"Bearer {key}"}, timeout=120)
        if r.status_code in (429, 500, 502, 503):
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        d = r.json()
        u = d.get("usage", {})
        return {"text": d["choices"][0]["message"]["content"].strip(), "seconds": time.perf_counter() - t0, "ttft": None,
                "prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0)}
    raise RuntimeError(f"OpenAI request failed after retries: {r.status_code} {r.text[:200]}")


def stub_generate(prompt: str, chunks: list[RetrievedChunk]) -> dict:
    text = "[VALIDATION STUB] " + (" ".join(chunks[0].text.split())[:300] if chunks else "I do not know.")
    return {"text": text, "seconds": 0.001, "ttft": 0.0005, "prompt_tokens": len(prompt.split()), "completion_tokens": len(text.split())}


def generate(model: str, prompt: str, chunks: list[RetrievedChunk], validation: bool, stream_timing: bool = False) -> dict:
    if validation:
        return stub_generate(prompt, chunks)
    return ollama_generate(model, prompt, stream_timing=stream_timing)


def build_prompt(template: str, question: str, chunks: list[RetrievedChunk]) -> str:
    return render_prompt(template, question, chunks)[0]


_ANSWER = re.compile(r"ANSWER:\s*(.*?)(?:\n\s*(?:EVIDENCE|CHECK|JUSTIFICATION|SUPPORT)\s*:|\Z)", re.S | re.I)


def answer_text(raw: str) -> str:
    """The answer proper, without the structured template's EVIDENCE / CHECK scaffolding."""
    m = _ANSWER.search(raw)
    return (m.group(1) if m else raw).strip()


# --------------------------------------------------------------------------
# Judge
# --------------------------------------------------------------------------

_SCALE = """Return a JSON object with a "score" field (0.0 to 1.0) where:
- 1.0 = {hi}
- 0.5 = {mid}
- 0.0 = {lo}

Response format: {{{{"score": 0.XX}}}}"""

# Faithfulness and answer relevancy reproduce the Experiment 5 (E2.2) rubric so that the
# cloud reference in Experiment 6 scores on the same instrument as the 2025 baseline.
JUDGE_PROMPTS = {
    "faithfulness": """You are evaluating whether an answer is faithful to the provided context.
An answer is faithful if all claims in the answer can be directly supported by the context,
or if the answer explicitly states uncertainty when the context doesn't contain the information.

**Context:**
{context}

**Answer:**
{answer}

Evaluate the faithfulness of the answer to the context. Consider:
1. Are all factual claims in the answer supported by the context?
2. Does the answer make up information not in the context?
3. If the answer says "I don't know", is this appropriate given the context?

""" + _SCALE.format(hi="All claims are fully supported by context",
                    mid="Some claims supported, some not, or answer is partially faithful",
                    lo="Answer contains unsupported claims or hallucinations"),
    "answer_relevancy": """You are evaluating how relevant an answer is to a given question.

**Question:**
{question}

**Answer:**
{answer}

Evaluate the relevancy of the answer to the question. Consider:
1. Does the answer directly address the question?
2. Is the answer on-topic and related to what was asked?
3. Does the answer provide information that helps answer the question?

""" + _SCALE.format(hi="Answer is highly relevant and directly addresses the question",
                    mid="Answer is somewhat relevant but may be tangential",
                    lo="Answer is not relevant to the question"),
    "context_precision": """You are evaluating whether retrieved contexts are relevant to a question.

**Question:**
{question}

**Retrieved Contexts:**
{context}

For each context, determine if it is relevant to answering the question. The score is the
proportion of the retrieved contexts that are relevant.

""" + _SCALE.format(hi="All contexts are highly relevant to the question",
                    mid="Some contexts are relevant, some are not",
                    lo="None or very few contexts are relevant to the question"),
    "context_recall": """You are evaluating whether retrieved contexts contain the information needed for a reference answer.

**Reference answer:**
{reference}

**Retrieved Contexts:**
{context}

Determine how much of the information in the reference answer can be found in the retrieved contexts.

""" + _SCALE.format(hi="Every statement in the reference answer is supported by the contexts",
                    mid="About half of the reference answer is supported by the contexts",
                    lo="None of the reference answer is supported by the contexts"),
    "answer_correctness": """You are evaluating whether an answer is correct with respect to a reference answer.

**Question:**
{question}

**Reference answer:**
{reference}

**Answer:**
{answer}

Compare the answer with the reference answer for factual agreement and completeness.

""" + _SCALE.format(hi="Answer is factually consistent with the reference and complete",
                    mid="Answer is partially correct or incomplete",
                    lo="Answer contradicts the reference or does not answer the question"),
}
METRICS = list(JUDGE_PROMPTS)
# Local judges are held to the same output contract as the cloud judge (which runs in JSON mode):
# the reply must be the object {"score": <number>}. Without this, a judge that reasons before it
# scores is cut off by the token limit and its score is lost (first run: 81% of J3 replies).
JUDGE_OUTPUT = "json_schema"
SCORE_SCHEMA = {"type": "object", "properties": {"score": {"type": "number"}}, "required": ["score"]}
_SCORE = re.compile(r'"score"\s*:\s*([01](?:\.\d+)?)')


def parse_score(text: str) -> Optional[float]:
    m = _SCORE.search(text)
    if not m:
        return None
    return min(1.0, max(0.0, float(m.group(1))))


def judge_once(judge_model: str, metric: str, item: dict, validation: bool, seed: int = 42) -> dict:
    """Score one (answer, metric) with one judge. Returns score (None if unparseable) and cost."""
    ctx = "\n\n".join(f"Context {i + 1}:\n{t}" for i, t in enumerate(item["contexts"]))
    prompt = JUDGE_PROMPTS[metric].format(context=ctx, answer=item["answer"], question=item["question"],
                                          reference=item.get("reference", ""))
    if validation:  # deterministic pseudo-score; exists only to exercise the analysis code
        h = hashlib.sha256(f"{judge_model}|{metric}|{item['question']}|{item['answer']}|{seed}".encode()).digest()
        base = hashlib.sha256(f"{metric}|{item['question']}|{item['answer']}".encode()).digest()[0] / 255
        return {"score": round(min(1.0, max(0.0, 0.8 * base + 0.2 * h[0] / 255)), 2), "seconds": 0.001,
                "prompt_tokens": len(prompt.split()), "completion_tokens": 6, "raw": "STUB"}
    if judge_model.startswith("gpt-"):
        r = openai_generate(judge_model, prompt, max_tokens=40, json_mode=True)
    else:
        r = ollama_generate(judge_model, prompt, max_tokens=40, seed=seed, json_schema=SCORE_SCHEMA)
    return {"score": parse_score(r["text"]), "seconds": r["seconds"], "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"], "raw": r["text"][:120]}


# --------------------------------------------------------------------------
# Question set
# --------------------------------------------------------------------------

def load_questions(validation: bool, n: Optional[int] = None, seed: int = 7) -> list[dict]:
    """Load the question set; with ``n`` return a subsample stratified by question type."""
    path = results_dir("question_set", validation) / "questions.jsonl"
    qs = read_jsonl(path)
    if not qs:
        raise SystemExit(f"{path} is missing. Run: python -m experiments.questions build")
    if n is None or n >= len(qs):
        return qs
    rng = np.random.default_rng(seed)
    by_type: dict[str, list[dict]] = {}
    for q in qs:
        by_type.setdefault(q["type"], []).append(q)
    out = []
    for t, items in sorted(by_type.items()):
        take = max(1, round(n * len(items) / len(qs)))
        out += [items[i] for i in sorted(rng.choice(len(items), size=min(take, len(items)), replace=False))]
    return out[:n]


def progress(it: Iterable, total: int, label: str) -> Iterator:
    t0 = time.time()
    for i, x in enumerate(it, start=1):
        yield x
        if i % 10 == 0 or i == total:
            el = time.time() - t0
            eta = el / i * (total - i)
            print(f"  [{label}] {i}/{total}  elapsed {el / 60:.1f} min  eta {eta / 60:.1f} min", flush=True)


def label_exclusions(exp6_dir: Path) -> set:
    """Labelled items left out of the human-anchored analysis; listed with the reason in label_exclusions.json."""
    f = exp6_dir / "label_exclusions.json"
    if not f.exists():
        return set()
    return {(e["retriever"], e["generator"], e["qid"]) for e in json.loads(f.read_text(encoding="utf-8"))["excluded"]}
