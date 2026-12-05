"""Experiment 9: governance and audit walkthrough, as a script.

    python -m experiments.exp9_governance run

Serves requests through the opera_rag reference implementation and tests the audit record:
  A. the audit event for a representative query, validated against the published JSON Schema;
  B. the transparency payload derived from that event;
  C. the cost of the governance layer (paired latency with and without audit emission, the cost of
     each audit operation, bytes per event and projected storage);
  D. the privacy and integrity controls: content minimisation, identifier pseudonymisation,
     egress, and tamper evidence.

The measurement code is the script that produced the M3 run (results/exp9_m3), unchanged. This entry
point only chooses where results go, results/exp9/<platform>/ so that runs from different machines
sit side by side and the M3 record is never overwritten, adds the standard manifest, and renders
Figures 6 and 7 into that folder. Nothing leaves the machine.

--validation uses stub components and writes to results/_validation/exp9/<platform>/.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from opera_rag.audit import AuditLogger, transparency_payload  # noqa: F401
from opera_rag.config import OperaRagConfig, validation_config
from opera_rag.pipeline import OperaRag

from . import common as C

REPRESENTATIVE_QUERY = "What is the recommended sitting posture for office work?"

WORKLOAD = [
    "What is the purpose of ergonomics in workplace design?",
    "What are the key factors to consider when evaluating workstation ergonomics?",
    "How should a computer monitor be positioned for optimal ergonomics?",
    "What is the recommended sitting posture for office work?",
    "What are common ergonomic risk factors in manual handling?",
]


def validate_against_schema(event: dict, schema_path: Path) -> dict:
    try:
        import jsonschema
    except ImportError:
        return {"checked": False, "reason": "jsonschema not installed"}
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    errors = [
        {"path": list(e.absolute_path), "message": e.message}
        for e in validator.iter_errors(event)
    ]
    return {"checked": True, "valid": not errors, "errors": errors}


def measure_overhead(engine: OperaRag, trials: int) -> dict:
    """Paired measurement of the governance layer's cost.

    Each query is served twice, once with audit emission and once without, and
    the two are compared per query so that variation in retrieval and generation
    cancels out.
    """
    with_audit, without_audit, audit_stage, event_bytes = [], [], [], []
    for i in range(trials):
        q = WORKLOAD[i % len(WORKLOAD)]
        r_off = engine.answer(q, user_id=f"bench-{i}", emit_audit=False)
        without_audit.append(r_off["timing_ms"]["total_excluding_audit"])
        r_on = engine.answer(q, user_id=f"bench-{i}", emit_audit=True)
        with_audit.append(r_on["timing_ms"]["total_including_audit"])
        audit_stage.append(r_on["timing_ms"]["audit"])
        event_bytes.append(r_on["audit_bytes"])

    def stats(xs):
        xs_sorted = sorted(xs)
        return {
            "n": len(xs),
            "mean": round(statistics.fmean(xs), 3),
            "median": round(statistics.median(xs), 3),
            "p95": round(xs_sorted[max(0, int(0.95 * len(xs)) - 1)], 3),
            "min": round(min(xs), 3),
            "max": round(max(xs), 3),
        }

    median_bytes = statistics.median(event_bytes)
    return {
        "trials": trials,
        "request_latency_ms_audit_disabled": stats(without_audit),
        "request_latency_ms_audit_enabled": stats(with_audit),
        "audit_stage_ms": stats(audit_stage),
        "audit_overhead_fraction_of_request": round(
            statistics.median(audit_stage) / statistics.median(with_audit), 5
        ),
        "event_bytes": stats(event_bytes),
        "projected_storage_mb_per_1000_queries": round(median_bytes * 1000 / 1024 / 1024, 3),
        "projected_storage_mb_per_1e6_queries": round(median_bytes * 1_000_000 / 1024 / 1024, 1),
    }


def measure_audit_breakdown(event, out_dir: Path, reps: int = 200) -> dict:
    """Attribute the audit stage's cost to its three constituent operations.

    Separating these matters operationally: serialisation and digesting are
    fixed costs of the schema, whereas the synchronous flush is a durability
    choice an operator can relax if the threat model permits.
    """
    import hashlib
    import os

    d = event.to_dict()
    body = {k: v for k, v in d.items() if k != "event_hash"}

    t = time.perf_counter()
    for _ in range(reps):
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    t_serialise = (time.perf_counter() - t) / reps * 1000

    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    t = time.perf_counter()
    for _ in range(reps):
        hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    t_digest = (time.perf_counter() - t) / reps * 1000

    line = (json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

    p_nosync = out_dir / "_bench_nosync.jsonl"
    p_nosync.unlink(missing_ok=True)
    t = time.perf_counter()
    with p_nosync.open("ab") as fh:
        for _ in range(reps):
            fh.write(line)
            fh.flush()
    t_append = (time.perf_counter() - t) / reps * 1000
    p_nosync.unlink(missing_ok=True)

    p_sync = out_dir / "_bench_sync.jsonl"
    p_sync.unlink(missing_ok=True)
    t = time.perf_counter()
    with p_sync.open("ab") as fh:
        for _ in range(reps):
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
    t_append_sync = (time.perf_counter() - t) / reps * 1000
    p_sync.unlink(missing_ok=True)

    return {
        "repetitions": reps,
        "serialise_ms": round(t_serialise, 4),
        "digest_ms": round(t_digest, 4),
        "append_buffered_ms": round(t_append, 4),
        "append_durable_fsync_ms": round(t_append_sync, 4),
        "fsync_share_of_durable_write": round(
            max(t_append_sync - t_append, 0) / t_append_sync, 4
        )
        if t_append_sync
        else None,
    }


def check_content_minimisation(log_path: Path, queries: list[str], answers: list[str]) -> dict:
    """Confirm no plaintext query or answer reached the audit log."""
    raw = log_path.read_text(encoding="utf-8")
    leaked_q = [q for q in queries if q in raw]
    leaked_a = [a[:80] for a in answers if len(a) > 40 and a[:80] in raw]
    return {
        "log_bytes": len(raw.encode("utf-8")),
        "plaintext_queries_found": len(leaked_q),
        "plaintext_answers_found": len(leaked_a),
        "content_minimisation_holds": not leaked_q and not leaked_a,
    }


def check_tamper_evidence(log_path: Path, cfg) -> dict:
    """Alter one stored field and confirm the chain verification detects it."""
    from opera_rag.config import GovernanceConfig

    tampered = log_path.with_suffix(".tampered.jsonl")
    lines = [l for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(lines) < 3:
        return {"checked": False, "reason": "insufficient events"}
    target = len(lines) // 2
    d = json.loads(lines[target])
    original_latency = d["latency_ms"]
    d["latency_ms"] = original_latency + 1  # a one-millisecond edit
    lines[target] = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")

    clean = AuditLogger(GovernanceConfig(audit_path=log_path)).verify_chain()
    dirty = AuditLogger(GovernanceConfig(audit_path=tampered)).verify_chain()
    tampered.unlink(missing_ok=True)
    return {
        "checked": True,
        "clean_log": clean,
        "after_single_field_edit": dirty,
        "tamper_detected": (not dirty["valid"]) and clean["valid"],
        "edit_applied": f"latency_ms {original_latency} -> {original_latency + 1} at event {target + 1}",
    }


def run(a) -> None:
    args = argparse.Namespace(docs=C.CORPUS_DIR, out=C.results_dir("exp9", a.validation) / C.platform_tag(),
                              trials=a.trials, validation=a.validation)
    args.out.mkdir(parents=True, exist_ok=True)
    audit_path = args.out / "audit_log.jsonl"
    if audit_path.exists():
        audit_path.unlink()          # the hash chain must start empty

    cfg = OperaRagConfig()
    cfg.ingestion.source_dir = args.docs
    cfg.index_dir = args.out / "lancedb"
    cfg.governance.audit_path = audit_path
    if args.validation:
        cfg = validation_config(cfg)
        cfg.ingestion.source_dir = args.docs
        cfg.index_dir = args.out / "lancedb"
        cfg.governance.audit_path = audit_path

    print(f"[exp9] building index from {args.docs} ...")
    t0 = time.perf_counter()
    engine = OperaRag(cfg)
    build_s = time.perf_counter() - t0
    print(f"[exp9] {engine.n_documents} documents -> {len(engine.chunks)} chunks in {build_s:.1f}s")

    # ---- A. representative query -------------------------------------
    print(f"[exp9] serving representative query ...")
    result = engine.answer(REPRESENTATIVE_QUERY, user_id="lab-user-014")
    event = result["audit_event"]
    payload = result["transparency"]

    (args.out / "exp9_audit_event.json").write_text(
        json.dumps(event.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out / "exp9_transparency_payload.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    schema_path = C.ROOT / "schemas" / "opera_rag_audit_event.schema.json"
    schema_check = validate_against_schema(event.to_dict(), schema_path)
    print(f"[exp9] schema validation: {schema_check}")

    # ---- C. overhead --------------------------------------------------
    print(f"[exp9] measuring governance overhead over {args.trials} paired trials ...")
    overhead = measure_overhead(engine, args.trials)
    overhead["stage_breakdown_ms"] = measure_audit_breakdown(event, args.out)

    # ---- D. controls --------------------------------------------------
    queries = [REPRESENTATIVE_QUERY] + WORKLOAD
    answers = [result["answer"]]
    minimisation = check_content_minimisation(audit_path, queries, answers)
    tamper = check_tamper_evidence(audit_path, cfg)

    ident = event.user_id_hash
    pseudonymisation = {
        "user_id_hash": ident,
        "digest_length_bits": len(ident) * 4,
        "raw_identifier_present_in_log": "lab-user-014" in audit_path.read_text(encoding="utf-8"),
        "salted": True,
    }
    egress_control = {
        "egress": event.egress,
        "egress_targets": event.egress_targets,
        "generation_endpoint": cfg.generation.ollama_host if cfg.generation.backend == "ollama" else "in-process",
    }

    summary = {
        "experiment": "Experiment 9 - governance and audit walkthrough",
        "mode": "VALIDATION (stub components)" if args.validation else "deployment",
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "corpus": {
            "source_dir": str(args.docs),
            "documents": engine.n_documents,
            "chunks": len(engine.chunks),
            "fingerprint": engine.corpus_fingerprint,
            "index_build_seconds": round(build_s, 2),
        },
        "configuration": cfg.to_dict(),
        "schema_validation": schema_check,
        "overhead": overhead,
        "controls": {
            "content_minimisation": minimisation,
            "identifier_pseudonymisation": pseudonymisation,
            "egress": egress_control,
            "tamper_evidence": tamper,
        },
        "representative_query": {
            "query": REPRESENTATIVE_QUERY,
            "event_id": event.event_id,
            "answer_chars": event.answer_chars,
            "retrieved": [
                {
                    "rank": c["rank"],
                    "source_doc": c["source_doc"],
                    "score": c["score"],
                    "dense_rank": c["dense_rank"],
                    "bm25_rank": c["bm25_rank"],
                }
                for c in event.retrieved_chunks
            ],
            "retrieval_diagnostics": result["diagnostics"],
        },
    }
    (args.out / "exp9_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out / "exp9_answer.txt").write_text(result["answer"], encoding="utf-8")


    C.write_manifest(args.out, a.validation, {"experiment": "exp9", "n_chunks": len(engine.chunks),
                                              "corpus_fingerprint": engine.corpus_fingerprint, "trials": args.trials})
    fig = subprocess.run([sys.executable, str(C.ROOT / "scripts" / "make_exp9_figures.py"), "--results", str(args.out),
                          "--out", str(args.out / "figures")], capture_output=True, text=True)
    print(fig.stdout.strip() or fig.stderr.strip()[-400:])
    o = summary["overhead"]
    print(f"schema valid: {schema_check.get('valid')} | audit stage median {o['audit_stage_ms']['median']} ms "
          f"({100 * o['audit_overhead_fraction_of_request']:.3f}% of a request) | {o['event_bytes']['median']} bytes/event")
    print(f"content minimisation holds: {minimisation['content_minimisation_holds']} | tamper detected: {tamper.get('tamper_detected')}")
    print(f"wrote {args.out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["run"])
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--validation", action="store_true")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
