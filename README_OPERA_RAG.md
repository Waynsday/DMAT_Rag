# OPERA-RAG reference implementation

Reference implementation of the framework specified in Section 3 of
*OPERA-RAG: A Reference Framework for On-Premise, Privacy-Preserving,
Resource-Aware Retrieval-Augmented Generation with Integrated Offline
Evaluation*.

```
opera_rag/
  config.py      framework defaults (Section 3); every audited field originates here
  ingest.py      Docling / PyPDF extraction, recursive character chunking (1000/200)
  embed.py       snowflake-arctic-embed-m-v1.5 via sentence-transformers
  retrieve.py    LanceDB dense index + BM25 lexical index + RRF fusion (k = 60)
  generate.py    Ollama-served quantized SLM, three Jinja2 prompt templates
  audit.py       Section 3.6 audit event, hash chain, Article 13 payload, egress check
  pipeline.py    request path with integrated audit emission
  server.py      FastAPI surface: /query, /ws, /governance/*
schemas/
  opera_rag_audit_event.schema.json    Supplementary S4
scripts/
  make_exp9_figures.py                 renders Figures 6 and 7 from a results dir
notebooks/2_target_stack/Exp9_Governance_AuditWalkthrough.ipynb   Experiment 9 - governance and audit walkthrough
```

## Running Experiment 9 on the M3 (canonical run)

The results reported in Section 5.6 must come from the declared hardware. Run
the following on the M3 Air, in the `dmat_dev` project root.

**Step 1 — confirm Ollama is serving and the generator is pulled.**

```bash
ollama --version
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama list                     # confirm the tag appears
curl -s http://127.0.0.1:11434/api/tags | head -c 200
```

**Step 2 — build the project environment.**

```bash
uv sync --python 3.12          # creates .venv from pyproject.toml + uv.lock
```

Python is pinned to 3.12 in `pyproject.toml`: Torch and Docling wheels are not
reliably available on 3.13+, and the machine's default `python3` is 3.14, which
uv would otherwise select. `requirements-opera.txt` remains as the standalone
dependency list for the reference implementation, but `uv sync` is authoritative
for this repository.

`docling`, `sentence-transformers` and `lancedb` are the heavy ones; the first
run also downloads `snowflake-arctic-embed-m-v1.5` (about 430 MB) from Hugging
Face, so this step needs network access. Everything after it is offline.

**Step 3 — select the kernel and run the walkthrough.**

Register the venv as a Jupyter kernel once:

```bash
.venv/bin/python -m ipykernel install --user \
    --name dmat-dev --display-name "Python 3.12 (dmat-dev)"
```

Then open `notebooks/2_target_stack/Exp9_Governance_AuditWalkthrough.ipynb`, select the
**Python 3.12 (dmat-dev)** kernel, and run all cells. Its setup cell moves to the project root itself.
Selecting any other interpreter is the failure mode to watch for: the system
Python 3.14 has none of these packages, and the resulting `ModuleNotFoundError`
points at whichever import happens to come first rather than at the real cause.

Expect roughly 20 to 40 minutes: index construction is a few minutes, and the
50 paired trials (`TRIALS` in Part 0) each invoke the 7B generator twice.

**Step 4 — return the results directory.** The files needed for the paper are

```
results/exp9_m3/exp9_summary.json               all measured quantities
results/exp9_m3/exp9_audit_event.json           Figure 6 source
results/exp9_m3/exp9_transparency_payload.json  Figure 7 source
results/exp9_m3/audit_log.jsonl                 Supplementary S5
```

## Validation mode

`opera_rag.config.validation_config()` substitutes a TF-IDF/SVD encoder for the
sentence encoder and an extractive baseline for the generator, so the pipeline
and the governance layer
can be exercised on a machine with no model weights. Artefacts produced this way
are labelled `VALIDATION (stub components)` in `exp9_summary.json` and the stub
identifiers appear in the audit events themselves. They are evidence that the
code path works; they are not deployment results and must not be reported as
such.

## Serving

```bash
python -c "
from opera_rag.config import OperaRagConfig
from opera_rag.server import app, init_engine
import uvicorn
cfg = OperaRagConfig(); cfg.ingestion.source_dir='docs/E2.2_docs'
init_engine(cfg); uvicorn.run(app, host='127.0.0.1', port=8000)
"
```

`GET /governance/verify` recomputes the audit log's hash chain and reports any
event whose digest or link no longer holds.
