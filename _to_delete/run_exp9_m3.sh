#!/usr/bin/env bash
# Experiment 9 on the M3 — canonical run for Section 5.6.
#
#   cd ~/Desktop/Wayne/02_Work/02_DLSU/ISL/DMAT/DMAT_Research/dmat_dev
#   bash scripts/run_exp9_m3.sh
#
# Everything lands in results/exp9_m3/ and figures/ inside the project folder,
# which is where Claude picks it up.

set -uo pipefail

MODEL="qwen2.5:7b-instruct-q4_K_M"
DOCS="docs/E2.2_docs"
OUT="results/exp9_m3"
TRIALS=50

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die() { printf '\n\033[31mFAILED: %s\033[0m\n' "$*"; exit 1; }

cd "$(dirname "$0")/.." || die "cannot find project root"
say "project root: $(pwd)"

# ---------------------------------------------------------------- 1. Ollama
say "1/5  checking Ollama"
command -v ollama >/dev/null || die "ollama not on PATH — install from https://ollama.com then re-run"
curl -sf http://127.0.0.1:11434/api/tags >/dev/null || {
  echo "    ollama server not responding, starting it in the background..."
  (ollama serve >/tmp/ollama_exp9.log 2>&1 &)
  sleep 5
  curl -sf http://127.0.0.1:11434/api/tags >/dev/null || die "could not reach ollama at 127.0.0.1:11434"
}
if ollama list | grep -q "${MODEL%%:*}.*${MODEL##*:}"; then
  echo "    $MODEL already present"
else
  echo "    pulling $MODEL (about 4.7 GB, one time)..."
  ollama pull "$MODEL" || die "ollama pull failed"
fi

# ------------------------------------------------------------ 2. dependencies
say "2/5  installing dependencies"
if command -v uv >/dev/null; then
  PIP="uv pip install"
  PY=".venv/bin/python"
  [ -d .venv ] || uv venv
else
  PIP="python3 -m pip install"
  PY="python3"
fi
$PIP "sentence-transformers>=3.0" "lancedb>=0.24" "jsonschema>=4.21" \
     "jinja2>=3.1" "requests>=2.31" "pypdf>=5.0" "matplotlib>=3.8" \
  || die "dependency install failed"
$PY -c "import docling" 2>/dev/null || {
  echo "    docling missing, installing (large)..."
  $PIP "docling>=2.0" || die "docling install failed"
}

# --------------------------------------------------------------- 3. corpus
say "3/5  checking corpus"
N=$(ls -1 "$DOCS"/*.pdf 2>/dev/null | wc -l | tr -d ' ')
[ "$N" -gt 0 ] || die "no PDFs under $DOCS"
echo "    $N PDF(s) in $DOCS"
[ "$N" -lt 9 ] && echo "    note: the December corpus had 9 documents; $((9-N)) are missing (see Section 4.1)"

# ------------------------------------------------------------ 4. experiment
say "4/5  running Experiment 9  (expect 20-40 min; the 7B model is invoked $((TRIALS*2+1)) times)"
$PY scripts/run_exp9.py --docs "$DOCS" --out "$OUT" --trials "$TRIALS" \
  || die "run_exp9.py failed — see the traceback above"

# --------------------------------------------------------------- 5. figures
say "5/5  rendering Figures 3 and 4"
$PY scripts/make_exp9_figures.py --results "$OUT" --out ../figures || die "figure generation failed"

say "done"
cat <<EOF

Artefacts written:
  $OUT/exp9_summary.json               all measured quantities
  $OUT/exp9_audit_event.json           Figure 3 source
  $OUT/exp9_transparency_payload.json  Figure 4 source
  $OUT/audit_log.jsonl                 Supplementary S5
  ../figures/Figure6_audit_event.{png,pdf}
  ../figures/Figure7_transparency_payload.{png,pdf}

Tell Claude "exp 9 is done" and it will pull these in and complete Section 5.6.
EOF
