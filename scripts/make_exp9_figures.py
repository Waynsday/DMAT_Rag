#!/usr/bin/env python3
"""Render Figures 6 and 7 for Section 5.6 from an Experiment 9 results directory.

    python scripts/make_exp9_figures.py --results results/exp9_m3 --out ../figures

Figure 6 is the captured audit event with the governance annotation alongside
each field group. Figure 7 is the Article 13 transparency payload returned to
the client. Both are typeset as monospace listings so the reader can read the
actual record rather than a redrawn abstraction of it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

MONO = {"family": "DejaVu Sans Mono", "size": 6.6}
ANN = {"family": "DejaVu Sans", "size": 6.4}

# Field-group annotations for Figure 6. Each entry is (first field of the group,
# annotation text). Kept in sync with Table 6 of Section 3.6.
ANNOTATIONS = [
    ("schema_version", "Record version — reproducibility"),
    ("model_id", "System identity and version\nISO/IEC 42001 config. control; Art. 13 disclosure"),
    ("retrieved_chunks", "Evidence provenance: which chunk, which arm, what rank\nISO/IEC 42001 traceability; Art. 13 interpretability"),
    ("ragas_scores", "Automated quality signal and its evaluator\nISO/IEC 42001 performance monitoring"),
    ("user_id_hash", "Salted digest — accountability without personal data\nGDPR Art. 32 / data minimisation"),
    ("latency_ms", "Delivered performance"),
    ("egress", "Per-request assertion that no data left the boundary"),
    ("query_hash", "Content recorded as digests, not plaintext"),
    ("corpus_fingerprint", "Ties the answer to the exact corpus state"),
    ("policy_id", "Retention and redaction policy in force"),
    ("prev_event_hash", "Hash chain — a single altered field breaks verification"),
]


def _abbrev(obj, max_list=1, max_str=40):
    if isinstance(obj, dict):
        return {k: _abbrev(v, max_list, max_str) for k, v in obj.items()}
    if isinstance(obj, list):
        out = [_abbrev(v, max_list, max_str) for v in obj[:max_list]]
        if len(obj) > max_list:
            out.append(f"... {len(obj) - max_list} more")
        return out
    if isinstance(obj, str) and len(obj) > max_str:
        return obj[: max_str - 3] + "..."
    return obj


def listing_figure(data: dict, title: str, out_base: Path, annotations=None, width=7.0):
    text = json.dumps(_abbrev(data), indent=2, ensure_ascii=False)
    lines = text.split("\n")
    line_h = 0.098
    height = max(2.5, len(lines) * line_h + 0.55)

    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    box_w = 0.545 if annotations else 0.96
    ax.add_patch(
        FancyBboxPatch(
            (0.02, 0.02),
            box_w,
            0.96,
            boxstyle="round,pad=0.006",
            linewidth=0.6,
            edgecolor="0.35",
            facecolor="0.975",
            transform=ax.transAxes,
        )
    )

    top = 0.965
    y_of_field: dict[str, float] = {}
    for i, line in enumerate(lines):
        y = top - (i + 0.75) * (line_h / height)
        ax.text(0.032, y, line, va="center", ha="left", fontdict=MONO, color="0.12")
        stripped = line.strip()
        if stripped.startswith('"'):
            key = stripped.split('"')[1]
            y_of_field.setdefault(key, y)

    if annotations:
        present = [(f, n) for f, n in annotations if f in y_of_field]
        # Place labels in the order the fields appear in the record (top to bottom); the
        # collision pass below assumes descending anchors and misplaces every label otherwise.
        present.sort(key=lambda fn: -y_of_field[fn[0]])
        anchors = [y_of_field[f] for f, _ in present]
        # Push overlapping labels apart, top-down, so no two collide.
        min_gap = (ANN["size"] * 2.35 / 72) / height
        placed: list[float] = []
        for i, y in enumerate(anchors):
            target = y
            if placed and placed[-1] - target < min_gap:
                target = placed[-1] - min_gap
            placed.append(target)
        for (field, note), y_anchor, y_label in zip(present, anchors, placed):
            ax.annotate(
                note,
                xy=(box_w + 0.022, y_anchor),
                xytext=(box_w + 0.062, y_label),
                va="center",
                ha="left",
                fontfamily=ANN["family"],
                fontsize=ANN["size"],
                color="0.25",
                arrowprops=dict(
                    arrowstyle="-",
                    lw=0.5,
                    color="0.6",
                    shrinkA=0,
                    shrinkB=2,
                    connectionstyle="angle,angleA=0,angleB=90,rad=3",
                ),
            )

    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out_base.with_suffix('.png')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    event = json.loads((args.results / "exp9_audit_event.json").read_text(encoding="utf-8"))
    payload = json.loads((args.results / "exp9_transparency_payload.json").read_text(encoding="utf-8"))

    listing_figure(
        event,
        "audit event",
        args.out / "Figure6_audit_event",
        annotations=ANNOTATIONS,
        width=7.2,
    )
    listing_figure(
        payload,
        "transparency payload",
        args.out / "Figure7_transparency_payload",
        annotations=None,
        width=5.4,
    )


if __name__ == "__main__":
    main()
