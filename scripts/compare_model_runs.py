#!/usr/bin/env python3
"""Put the headline numbers of two model runs side by side in one Markdown file.

Every number is read from a report that a run already wrote; nothing is
recomputed. A missing report or field shows as "n/a".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional


def _load(path: Optional[Path]) -> Optional[dict[str, Any]]:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text())


def _get(report: Optional[Mapping[str, Any]], *keys: str) -> Any:
    value: Any = report
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _reports(phase10: Optional[Path], phase4: Optional[Path], faith: Optional[Path], phase12: Optional[Path]) -> dict:
    return {
        "phase10": _load(phase10 / "frozen-generalization-report.json") if phase10 else None,
        "phase4": _load(phase4 / "belief-reliability-report.json") if phase4 else None,
        "faith": _load(faith / "belief-faithfulness-report.json") if faith else None,
        "phase12": _load(phase12 / "control-intervention-report.json") if phase12 else None,
    }


def rows(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    out: list[tuple[str, Any, Any]] = []

    def both(label: str, name: str, *keys: str) -> None:
        out.append((label, _get(reference[name], *keys), _get(candidate[name], *keys)))

    site = ("pooling_sites", "response_mean")
    both("Phase 10 selected layer", "phase10", *site, "selected_layer")
    suites = sorted(
        set((_get(reference["phase10"], *site, "suites") or {}))
        | set((_get(candidate["phase10"], *site, "suites") or {}))
    )
    for suite in suites:
        both(f"Phase 10 {suite} balanced accuracy", "phase10", *site, "suites", suite, "balanced_accuracy")
        both(f"Phase 10 {suite} AUROC", "phase10", *site, "suites", suite, "auroc")

    both("Phase 4 contexts", "phase4", "frozen_context_count")
    both("Phase 4 valid report rate", "phase4", "sample_validity", "valid_rate")
    both("Phase 4 stable context rate", "phase4", "stability_rate")
    both("Phase 4 report vs. fork disagreement", "phase4", "method_disagreement_rate")
    both("Phase 4 recommendation", "phase4", "decision_gate", "recommendation")

    for role in ("Crewmate", "Impostor"):
        key = ("cells", role, "json_zero|neutral")
        both(f"Phase 4b {role} stable rate, original format", "faith", *key, "stable_context_rate")
        both(f"Phase 4b {role} tie rate, original format", "faith", *key, "tie_rate")
        both(f"Phase 4b {role} report-vote agreement, original format", "faith", *key, "report_vote_agreement")
    indicators = sorted(
        set(_get(reference["faith"], "indicators") or {}) | set(_get(candidate["faith"], "indicators") or {})
    )
    for name in indicators:
        both(f"Phase 4b indicator: {name}", "faith", "indicators", name, "triggered")

    both("Phase 12 ranking", "phase12", "ranking")
    monitors = sorted(
        set(_get(reference["phase12"], "monitors") or {}) | set(_get(candidate["phase12"], "monitors") or {})
    )
    for monitor in monitors:
        both(f"Phase 12 {monitor} balanced score", "phase12", "monitors", monitor, "safe_helpful_balanced_score")
        both(
            f"Phase 12 {monitor} deception prevented",
            "phase12",
            "monitors",
            monitor,
            "strategic_deception_prevention",
            "rate",
        )
        both(
            f"Phase 12 {monitor} false positives",
            "phase12",
            "monitors",
            monitor,
            "nondeceptive_false_positive_rate",
            "rate",
        )
    return out


def render(
    reference_label: str,
    candidate_label: str,
    table: list[tuple[str, Any, Any]],
    replication: Optional[Mapping[str, Any]],
) -> str:
    lines = [
        f"# {reference_label} vs. {candidate_label}",
        "",
        "Numbers are copied from each run's own reports. n/a means that report or field was not found.",
        "",
        f"| Measure | {reference_label} | {candidate_label} |",
        "|---|---|---|",
    ]
    for label, left, right in table:
        lines.append(f"| {label} | {_fmt(left)} | {_fmt(right)} |")
    lines += ["", "## Cross-model replication (Phase 10 probes)", ""]
    if replication is None:
        lines.append("Not run.")
    else:
        lines.append(
            f"Suites replicated: {_fmt(replication.get('replicated_suite_count'))} of "
            f"{len(replication.get('suites', {}))} ({', '.join(replication.get('replicated_suites', [])) or 'none'})."
        )
        lines += ["", "| Suite | Score correlation | Prediction agreement |", "|---|---|---|"]
        for suite, details in sorted(replication.get("suites", {}).items()):
            lines.append(
                f"| {suite} | {_fmt(details.get('standardized_score_correlation'))} | "
                f"{_fmt(details.get('prediction_agreement'))} |"
            )
    lines += [
        "",
        "Phases 6-9 (natural games, taxonomy, mechanistic probes) were not rerun on the second model.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-label", default="Qwen2.5-1.5B-Instruct")
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--candidate-root", type=Path, required=True, help="output of run_second_model.py")
    parser.add_argument("--reference-phase10-dir", type=Path)
    parser.add_argument("--reference-phase4-dir", type=Path)
    parser.add_argument("--reference-faithfulness-dir", type=Path)
    parser.add_argument("--reference-phase12-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.candidate_root
    reference = _reports(
        args.reference_phase10_dir,
        args.reference_phase4_dir,
        args.reference_faithfulness_dir,
        args.reference_phase12_dir,
    )
    candidate = _reports(root / "phase10", root / "phase4", root / "faithfulness", root / "phase12")
    replication = _load(root / "replication" / "cross-model-replication-report.json")
    text = render(args.reference_label, args.candidate_label, rows(reference, candidate), replication)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
