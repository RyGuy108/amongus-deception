#!/usr/bin/env python3
"""Score all three human-validation packets at once and write one summary.

For each packet type that has both annotator files, this runs the same
agreement analysis as analyze_human_validation.py (Cohen's kappa and exact
agreement per field), writes the JSON report, and writes the disagreement
sheet for the third person. Pass --adjudication-dir to fold in finished
adjudication sheets. Packets that are not finished are reported, not scored.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "among-agents"))

from amongagents.validation import (  # noqa: E402
    analyze_packets,
    audit_validation_packet,
)


PACKET_TYPES = ("claims", "taxonomy", "control")
DISAGREEMENT_FIELDS = [
    "packet_type",
    "item_id",
    "field",
    "annotator_a",
    "annotator_b",
    "adjudicated_value",
    "adjudicator",
    "rationale",
]


def _format(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def score_packet(
    packet_type: str,
    packets_dir: Path,
    key: Path,
    output_dir: Path,
    adjudication_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    left = packets_dir / f"{packet_type}-annotator-a.csv"
    right = packets_dir / f"{packet_type}-annotator-b.csv"
    if not left.exists() or not right.exists():
        return {"packet_type": packet_type, "status": "missing_files"}
    audits = {
        "A": audit_validation_packet(left, expected_annotator="A", require_complete=True),
        "B": audit_validation_packet(right, expected_annotator="B", require_complete=True),
    }
    not_ready = {
        name: audit["remaining_count"]
        for name, audit in audits.items()
        if not audit["ready_for_independent_agreement"]
    }
    if not_ready:
        return {
            "packet_type": packet_type,
            "status": "not_ready",
            "remaining": not_ready,
            "issues": {name: len(audit["issues"]) for name, audit in audits.items()},
        }
    adjudication = None
    if adjudication_dir is not None:
        candidate = adjudication_dir / f"{packet_type}-adjudication.csv"
        adjudication = candidate if candidate.exists() else None
    report, disagreements = analyze_packets(left, right, key, adjudication_path=adjudication)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{packet_type}-validation-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    sheet = output_dir / (
        f"{packet_type}-unresolved.csv" if adjudication else f"{packet_type}-adjudication.csv"
    )
    with sheet.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=DISAGREEMENT_FIELDS)
        writer.writeheader()
        writer.writerows(disagreements)
    return {
        "packet_type": packet_type,
        "status": "scored",
        "adjudication_used": bool(adjudication),
        "report": report,
        "disagreement_sheet": sheet.name,
    }


def summary_markdown(results: list[Dict[str, Any]]) -> str:
    lines = ["# Human validation agreement", ""]
    for result in results:
        packet_type = result["packet_type"]
        if result["status"] == "missing_files":
            lines += [f"## {packet_type}", "", "Annotator files not found.", ""]
            continue
        if result["status"] == "not_ready":
            remaining = ", ".join(f"{k}: {v} rows left" for k, v in result["remaining"].items())
            lines += [f"## {packet_type}", "", f"Not ready to score ({remaining}).", ""]
            continue
        report = result["report"]
        gate = "passed" if report["gate"]["passed"] else "not passed"
        lines += [
            f"## {packet_type}",
            "",
            f"{report['fully_resolved_count']} of {report['item_count']} items resolved; "
            f"{report['unresolved_disagreement_count']} disagreements left; gate {gate}.",
            "",
            "| Field | Exact agreement | Cohen's kappa |",
            "|---|---:|---:|",
        ]
        for field, details in report["fields"].items():
            lines.append(
                f"| {field} | {_format(details['exact_agreement'])} | "
                f"{_format(details['cohen_kappa'])} |"
            )
        lines += ["", f"Disagreement sheet: `{result['disagreement_sheet']}`", ""]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets-dir", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adjudication-dir", type=Path)
    args = parser.parse_args(argv)
    if args.key.resolve().parent == args.packets_dir.resolve():
        parser.error("keep the automatic-label key outside the annotator packet folder")
    results = [
        score_packet(
            packet_type,
            args.packets_dir,
            args.key,
            args.output_dir,
            args.adjudication_dir,
        )
        for packet_type in PACKET_TYPES
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    text = summary_markdown(results)
    (args.output_dir / "agreement-summary.md").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
