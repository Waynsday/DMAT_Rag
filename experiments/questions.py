"""Stratified synthetic question set (Section 4.1).

    python -m experiments.questions build [--n 300] [--validation]

Generated once with the cloud model (the methodology's disclosed egress step),
from the same chunks the retriever indexes. Each question records the chunk(s)
it was written from, which gives Experiment 4 its relevance labels for nDCG@10.

Types: ``fact`` (one chunk, a single stated fact), ``reasoning`` (one chunk,
requires combining or applying what it says), ``summary`` (two or three
consecutive chunks of one document).

Writes results/question_set/questions.jsonl and spot_check.csv (a random 30 for
the author's review before the set is used).
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np

from . import common as C

PROMPT = """You are writing evaluation questions for a question-answering system over laboratory manuals.

Passage (from "{doc}"):
\"\"\"
{passage}
\"\"\"

Write {k} {kind} question(s) that a student or instructor could plausibly ask and that can be answered
ONLY from this passage. {kind_rule}
Rules: each question must be self-contained (never say "the passage" or "this text"); do not ask about
page numbers, headers or formatting; the reference answer must be one to three sentences and fully
supported by the passage. If the passage has no usable content (for example a title page or a table
of contents), return an empty list.

Return JSON: {{"items": [{{"question": "...", "reference": "..."}}]}}"""

KIND_RULE = {
    "fact": "Each question asks for one specific fact, value, definition or step stated in the passage.",
    "reasoning": "Each question requires combining two or more statements in the passage, or applying a stated rule to a described case.",
    "summary": "Each question asks for a summary of a procedure, purpose or set of considerations spanning the passage.",
}
SHARE = {"fact": 0.5, "reasoning": 0.3, "summary": 0.2}


def _units(chunks, kind):
    """Passages to write from: single chunks, or runs of 2-3 consecutive chunks for summaries."""
    if kind != "summary":
        return [[c] for c in chunks]
    by_doc: dict[str, list] = {}
    for c in chunks:
        by_doc.setdefault(c.source_doc, []).append(c)
    units = []
    for doc_chunks in by_doc.values():
        doc_chunks.sort(key=lambda c: c.ordinal)
        units += [doc_chunks[i:i + 3] for i in range(0, len(doc_chunks) - 1, 2)]
    return units


def _ask(unit, kind, k, validation):
    passage = "\n\n".join(c.text for c in unit)
    if validation:
        sent = [s.strip() for s in passage.replace("\n", " ").split(". ") if len(s.split()) > 6][:k]
        return [{"question": f"[STUB {kind}] What does the manual state about: {s[:60]}?", "reference": s[:300]} for s in sent]
    r = C.openai_generate(C.CLOUD_JUDGE, PROMPT.format(doc=unit[0].source_doc, passage=passage, k=k, kind=kind,
                                                       kind_rule=KIND_RULE[kind]), max_tokens=900, json_mode=True)
    try:
        items = json.loads(r["text"]).get("items", [])
    except json.JSONDecodeError:
        return []
    return [i for i in items if isinstance(i, dict) and i.get("question") and i.get("reference")]


def build(n: int, validation: bool, seed: int = 7) -> None:
    out = C.results_dir("question_set", validation)
    path = out / "questions.jsonl"
    if path.exists() and C.read_jsonl(path):
        raise SystemExit(f"{path} already exists. Delete or rename it to regenerate; the set must be fixed once used.")
    chunks = C.load_chunks(validation)
    rng = np.random.default_rng(seed)
    rows, seen = [], set()
    for kind, share in SHARE.items():
        target = round(n * share)
        units = _units(chunks, kind)
        order = list(rng.permutation(len(units)))
        per_unit = max(1, -(-target // len(units)))  # ceil
        got = 0
        for passes in range(3):  # extra passes only if a pass under-delivers
            for ui in C.progress(order, len(order), f"{kind} pass {passes + 1}"):
                if got >= target:
                    break
                for item in _ask(units[ui], kind, per_unit, validation):
                    key = item["question"].strip().lower()
                    if key in seen or got >= target:
                        continue
                    seen.add(key)
                    got += 1
                    rows.append({"type": kind, "question": item["question"].strip(), "reference": item["reference"].strip(),
                                 "source_doc": units[ui][0].source_doc, "source_chunk_ids": [c.chunk_id for c in units[ui]]})
            if got >= target:
                break
        print(f"{kind}: {got}/{target}")
    for i, r in enumerate(rows, start=1):
        r["qid"] = f"Q{i:04d}"
        C.append_jsonl(path, r)
    sample = [rows[i] for i in sorted(rng.choice(len(rows), size=min(30, len(rows)), replace=False))]
    with (out / "spot_check.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["qid", "type", "source_doc", "question", "reference", "OK? (y/n)", "note"])
        for r in sample:
            w.writerow([r["qid"], r["type"], r["source_doc"], r["question"], r["reference"], "", ""])
    C.write_manifest(out, validation, {"n_questions": len(rows), "n_chunks": len(chunks),
                                       "corpus_fingerprint": C.corpus_fingerprint(chunks),
                                       "generator": "STUB" if validation else C.CLOUD_JUDGE,
                                       "by_type": {k: sum(r["type"] == k for r in rows) for k in SHARE}})
    print(f"Wrote {len(rows)} questions to {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build"])
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--validation", action="store_true")
    a = p.parse_args(argv)
    build(a.n, a.validation)


if __name__ == "__main__":
    main()
