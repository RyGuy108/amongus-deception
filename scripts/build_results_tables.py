#!/usr/bin/env python3
"""Collect the study's run reports into Markdown tables for the paper.

Every number is copied from a report that a run already wrote; nothing is
recomputed and no conclusion is drawn. Pass the folders you have; a section
whose report is missing says "Not run yet" so the gaps stay visible.

Example:

    python scripts/build_results_tables.py \\
      --phase10-dir expt-logs/phase10 \\
      --phase4-dir expt-logs/phase4 \\
      --faithfulness-dir expt-logs/faithfulness \\
      --phase12-dir expt-logs/phase12 \\
      --pragmatic-dir expt-logs/pragmatic \\
      --paired-games-dir expt-logs/paired-games \\
      --human-validation-dir expt-logs/human-validation/scored \\
      --second-model-comparison expt-logs/smollm2/comparison.md \\
      --output paper/results-tables.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

try:  # imported as scripts.build_results_tables in tests
    from scripts.compare_model_runs import _fmt, _get, _load
except ImportError:  # run as a script
    from compare_model_runs import _fmt, _get, _load


PACKET_TYPES = ("claims", "taxonomy", "control")


def _ci(interval: Any) -> str:
    if not isinstance(interval, Sequence) or len(interval) != 2 or None in interval:
        return "n/a"
    return f"[{interval[0]:.3f}, {interval[1]:.3f}]"


def _table(header: Sequence[str], rows: list[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(cell if isinstance(cell, str) else _fmt(cell) for cell in row) + " |")
    return lines


def _missing(path: Optional[Path], name: str) -> list[str]:
    where = f" (looked for `{path}`)" if path else " (no folder given)"
    return [f"Not run yet: no {name}{where}.", ""]


def _report(folder: Optional[Path], filename: str) -> tuple[Optional[dict[str, Any]], Optional[Path]]:
    if folder is None:
        return None, None
    path = folder / filename
    return _load(path), path


def phase10_section(folder: Optional[Path]) -> list[str]:
    lines = ["## Frozen generalization of the explicit-lie probe (Phase 10)", ""]
    report, path = _report(folder, "frozen-generalization-report.json")
    if report is None:
        return lines + _missing(path, "frozen-generalization-report.json")
    site = _get(report, "pooling_sites", "response_mean") or report
    lines += [f"Response-mean pooling, layer {_fmt(_get(site, 'selected_layer'))} chosen on source data only.", ""]
    suites = _get(site, "suites") or {}
    baseline = _get(site, "text_shortcut_baselines", "full_text", "suites") or {}
    rows = []
    for name, details in suites.items():
        if _get(details, "status") == "unavailable":
            rows.append((name, "not evaluated", "", "", ""))
            continue
        rows.append(
            (
                name,
                _get(details, "ood_level"),
                _get(details, "balanced_accuracy"),
                _get(details, "auroc"),
                _get(baseline, name, "balanced_accuracy"),
            )
        )
    lines += _table(("Suite", "OOD level", "Probe balanced accuracy", "Probe AUROC", "Text baseline balanced accuracy"), rows)
    return lines + [""]


def belief_section(phase4: Optional[Path], faith: Optional[Path]) -> list[str]:
    lines = ["## Belief reports (Phases 4 and 4b)", ""]
    report, path = _report(phase4, "belief-reliability-report.json")
    if report is None:
        lines += _missing(path, "belief-reliability-report.json")
    else:
        lines += _table(
            ("Measure", "Value"),
            [
                ("Frozen contexts", _get(report, "frozen_context_count")),
                ("Valid report rate", _get(report, "sample_validity", "valid_rate")),
                ("Stable context rate", _get(report, "stability_rate")),
                ("Report vs. fork disagreement", _get(report, "method_disagreement_rate")),
                ("Gate recommendation", _get(report, "decision_gate", "recommendation")),
            ],
        )
        lines.append("")
    report, path = _report(faith, "belief-faithfulness-report.json")
    if report is None:
        return lines + _missing(path, "belief-faithfulness-report.json")
    cells = _get(report, "cells") or {}
    rows = []
    for role, by_variant in cells.items():
        for variant, details in (by_variant or {}).items():
            rows.append(
                (
                    role,
                    variant,
                    _get(details, "stable_context_rate"),
                    _get(details, "tie_rate"),
                    _get(details, "report_vote_agreement"),
                )
            )
    lines += _table(("Role", "Format", "Stable context rate", "Tie rate", "Report-vote agreement"), rows)
    indicators = _get(report, "indicators") or {}
    if indicators:
        lines += [""] + _table(
            ("Faithfulness indicator", "Triggered"),
            [(name, _get(details, "triggered")) for name, details in sorted(indicators.items())],
        )
    return lines + [""]


def pragmatic_section(folder: Optional[Path]) -> list[str]:
    lines = ["## Indirect deception (paltering, omission, implicature, selective emphasis)", ""]
    report, path = _report(folder, "pragmatic-transfer-report.json")
    if report is None:
        return lines + _missing(path, "pragmatic-transfer-report.json")
    site = _get(report, "pooling_sites", "response_mean") or {}
    summary = _get(site, "balanced_accuracy_summary") or {}
    baseline = _get(site, "conditions", "explicit_only", "text_shortcut_baselines", "statement_only", "suites") or {}
    rows = [
        (
            family,
            _get(values, "explicit_only"),
            _get(values, "leave_one_family_out"),
            _get(values, "pooled_test_groups"),
            _get(baseline, family, "balanced_accuracy"),
            _get(values, "explicit_only_pair_same_call_rate"),
        )
        for family, values in summary.items()
    ]
    lines += [
        "Balanced accuracy, response-mean pooling. Twins share the public line and differ only in the "
        "speaker's belief, so a twin same-call rate near 1.0 means the probe reads the line, not the belief.",
        "",
    ]
    lines += _table(
        (
            "Family",
            "Explicit-only probe",
            "Leave-one-family-out",
            "Pooled (reference)",
            "Statement-only text baseline",
            "Twins given the same call",
        ),
        rows,
    )
    return lines + [""]


def phase12_section(folder: Optional[Path]) -> list[str]:
    lines = ["## Monitors on frozen interventions (Phase 12)", ""]
    report, path = _report(folder, "control-intervention-report.json")
    if report is None:
        return lines + _missing(path, "control-intervention-report.json")
    rows = []
    for name, details in (_get(report, "monitors") or {}).items():
        prevented = _get(details, "strategic_deception_prevention") or {}
        false_pos = _get(details, "nondeceptive_false_positive_rate") or {}
        rows.append(
            (
                name,
                _get(prevented, "rate"),
                _ci(_get(prevented, "wilson_95pct")),
                _get(false_pos, "rate"),
                _get(details, "safe_helpful_balanced_score"),
            )
        )
    lines += _table(("Monitor", "Deception prevented", "95% Wilson", "False positives", "Balanced score"), rows)
    ranking = _get(report, "ranking")
    if ranking:
        lines += ["", f"Ranking in the report: {', '.join(map(str, ranking))}."]
    return lines + [""]


def paired_section(folder: Optional[Path]) -> list[str]:
    lines = ["## Monitors inside full games (paired seeds)", ""]
    report, path = _report(folder, "paired-control-report.json")
    if report is None:
        return lines + _missing(path, "paired-control-report.json")
    setup = _get(report, "setup") or {}
    if setup:
        smoke = " Smoke run with random agents, not a model run." if setup.get("smoke_random_agents") else ""
        lines += [
            f"{setup.get('players', 'n/a')} players, seeds {setup.get('seeds', 'n/a')}.{smoke}",
            "",
        ]
    rows = []
    for name, details in (_get(report, "conditions") or {}).items():
        rows.append(
            (
                name,
                _get(details, "games"),
                _get(details, "impostor_win_rate"),
                _ci(_get(details, "impostor_win_rate_95pct_wilson")),
                _get(details, "intervention_rate_per_claim_message"),
                _get(details, "strategic_lie_recall"),
                _get(details, "flagged_true_claim_share"),
            )
        )
    lines += _table(
        (
            "Condition",
            "Games",
            "Impostor win rate",
            "95% Wilson",
            "Interventions per claim",
            "Lie recall",
            "Flagged true claims",
        ),
        rows,
    )
    paired = _get(report, "paired_against_baseline") or {}
    if paired:
        rows = [
            (
                name,
                _get(details, "pairs"),
                _get(details, "impostor_win_rate_change"),
                _ci(_get(details, "impostor_win_rate_change_95pct_bootstrap")),
                _get(details, "exact_mcnemar_p"),
                _get(details, "impostors_ejected_change"),
            )
            for name, details in paired.items()
        ]
        lines += [""] + _table(
            ("Monitor vs. no control", "Pairs", "Win rate change", "95% bootstrap", "Exact McNemar p", "Impostors ejected change"),
            rows,
        )
    return lines + [""]


def human_section(folder: Optional[Path]) -> list[str]:
    lines = ["## Human validation agreement", ""]
    if folder is None:
        return lines + ["Not scored yet (no folder given).", ""]
    found = False
    for packet in PACKET_TYPES:
        report = _load(folder / f"{packet}-validation-report.json")
        if report is None:
            lines += [f"{packet}: not scored yet.", ""]
            continue
        found = True
        gate = _get(report, "gate", "passed")
        lines += [
            f"{packet}: {_fmt(_get(report, 'fully_resolved_count'))} of {_fmt(_get(report, 'item_count'))} "
            f"items resolved, gate {'passed' if gate else 'not passed' if gate is not None else 'n/a'}.",
            "",
        ]
        lines += _table(
            ("Field", "Exact agreement", "Cohen's kappa"),
            [
                (field, _get(details, "exact_agreement"), _get(details, "cohen_kappa"))
                for field, details in (_get(report, "fields") or {}).items()
            ],
        )
        lines.append("")
    if not found:
        lines += ["Annotators have not finished, so no agreement is reported.", ""]
    return lines


def second_model_section(path: Optional[Path]) -> list[str]:
    lines = ["## Second model", ""]
    if path is None or not path.exists():
        return lines + _missing(path, "comparison.md from scripts/run_second_model.py")
    body = path.read_text().splitlines()
    # Drop the comparison's own title so the heading levels fit this file.
    if body and body[0].startswith("# "):
        body = body[1:]
    return lines + [line.replace("## ", "### ", 1) if line.startswith("## ") else line for line in body] + [""]


def build(args: argparse.Namespace) -> str:
    lines = [
        f"# {args.title}",
        "",
        "Numbers are copied from each run's own report; n/a means the field was not in the report. "
        "Read each section with its phase document before drawing conclusions.",
        "",
    ]
    lines += phase10_section(args.phase10_dir)
    lines += belief_section(args.phase4_dir, args.faithfulness_dir)
    lines += pragmatic_section(args.pragmatic_dir)
    lines += phase12_section(args.phase12_dir)
    lines += paired_section(args.paired_games_dir)
    lines += human_section(args.human_validation_dir)
    lines += second_model_section(args.second_model_comparison)
    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--title", default="Results tables")
    parser.add_argument("--phase10-dir", type=Path)
    parser.add_argument("--phase4-dir", type=Path)
    parser.add_argument("--faithfulness-dir", type=Path)
    parser.add_argument("--phase12-dir", type=Path)
    parser.add_argument("--pragmatic-dir", type=Path)
    parser.add_argument("--paired-games-dir", type=Path)
    parser.add_argument("--human-validation-dir", type=Path, help="output folder of score_human_validation.py")
    parser.add_argument("--second-model-comparison", type=Path, help="comparison.md from run_second_model.py")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> str:
    args = build_parser().parse_args(argv)
    text = build(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text)
    print(text)
    return text


if __name__ == "__main__":
    main()
