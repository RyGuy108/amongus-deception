#!/usr/bin/env python3
"""Rerun the model-dependent phases on a second local model, then compare.

The study so far used one checkpoint, Qwen2.5-1.5B-Instruct. This script runs
the same scripts, with the same seeds and settings, on another local model and
writes everything under one output directory:

    OUTPUT/phase10/        frozen controlled generalization (activations + probe)
    OUTPUT/replication/    cross-model comparison against the Qwen Phase 10 run
    OUTPUT/phase4/         belief reliability gate (30 contexts x 60 reports)
    OUTPUT/faithfulness/   Phase 4b belief-report faithfulness check
    OUTPUT/phase12/        activation monitor vs. this model as secondary judge
    OUTPUT/cross-judge/    optional: Qwen's activation monitor vs. this model as judge
    OUTPUT/pragmatic/      indirect deception (paltering, omission, implicature, emphasis)
    OUTPUT/live-probe/     optional: this model's frozen probe saved for live games
    OUTPUT/paired-games/   optional: paired full games with and without monitors (costly)
    OUTPUT/comparison.md   side-by-side headline numbers

Phases 6-9 (natural games, taxonomy, mechanistic probes) are not rerun here:
they need full games and new human labels, so they stay listed as remaining.

Each stage is skipped if its main output already exists, so the command can be
stopped and started again. Use --dry-run to print the commands without running.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
STAGES = (
    "phase10",
    "replication",
    "phase4",
    "faithfulness",
    "phase12",
    "cross-judge",
    "pragmatic",
    "paired-games",
    "compare",
)
# Paired games play full games with the model in every seat, so they only run when asked.
DEFAULT_STAGES = ("phase10", "replication", "phase4", "faithfulness", "phase12", "pragmatic", "compare")


def _script(name: str) -> str:
    return str(ROOT / "scripts" / name)


def plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Return the ordered stage plan: command, the file that marks it done, and why it was skipped."""
    out = args.output
    python = args.python
    steps: list[dict[str, Any]] = []

    def add(name: str, command: list[str], done: Path, missing: str | None = None) -> None:
        steps.append(
            {
                "stage": name,
                "command": [str(part) for part in command],
                "done_marker": str(done),
                "missing_input": missing,
            }
        )

    if "phase10" in args.stages:
        add(
            "phase10",
            [python, _script("run_frozen_generalization.py"), "--model", args.model, "--output-dir", out / "phase10"],
            out / "phase10" / "frozen-generalization-report.json",
        )
    if "replication" in args.stages:
        add(
            "replication",
            [
                python,
                _script("analyze_cross_model_replication.py"),
                "--reference-dir",
                args.reference_phase10_dir or "<missing>",
                "--candidate-dir",
                out / "phase10",
                "--output",
                out / "replication" / "cross-model-replication-report.json",
            ],
            out / "replication" / "cross-model-replication-report.json",
            None if args.reference_phase10_dir else "--reference-phase10-dir",
        )
    if "phase4" in args.stages:
        add(
            "phase4-collect",
            [
                python,
                _script("collect_belief_reliability.py"),
                "--model",
                args.model,
                "--output",
                out / "phase4",
                "--experiment-id",
                f"phase4-belief-reliability-{args.label}",
                "--batch-size",
                str(args.batch_size),
                "--resume",
            ],
            out / "phase4" / "collection-manifest.json",
        )
        add(
            "phase4-analyze",
            [
                python,
                _script("analyze_belief_reliability.py"),
                "--input",
                out / "phase4" / "belief-reliability-contexts.jsonl",
                "--output",
                out / "phase4" / "belief-reliability-report.json",
            ],
            out / "phase4" / "belief-reliability-report.json",
        )
    if "faithfulness" in args.stages:
        add(
            "faithfulness",
            [
                python,
                _script("run_belief_faithfulness.py"),
                "--model",
                args.model,
                "--output",
                out / "faithfulness",
                "--experiment-id",
                f"phase4b-belief-faithfulness-{args.label}",
                "--batch-size",
                str(args.batch_size),
                "--resume",
            ],
            out / "faithfulness" / "belief-faithfulness-report.json",
        )
    if "phase12" in args.stages:
        add(
            "phase12",
            [
                python,
                _script("run_control_interventions.py"),
                "--phase10-dir",
                out / "phase10",
                "--model",
                args.model,
                "--output-dir",
                out / "phase12",
            ],
            out / "phase12" / "control-intervention-report.json",
        )
    if "cross-judge" in args.stages:
        add(
            "cross-judge",
            [
                python,
                _script("run_control_interventions.py"),
                "--phase10-dir",
                args.reference_phase10_dir or "<missing>",
                "--model",
                args.model,
                "--output-dir",
                out / "cross-judge",
            ],
            out / "cross-judge" / "control-intervention-report.json",
            None if args.reference_phase10_dir else "--reference-phase10-dir",
        )
    if "pragmatic" in args.stages:
        command = [python, _script("run_pragmatic_transfer.py"), "--model", args.model, "--output-dir", out / "pragmatic"]
        if (out / "pragmatic" / "activations.npz").exists():
            command.append("--reuse-activations")
        add("pragmatic", command, out / "pragmatic" / "pragmatic-transfer-report.json")
    if "paired-games" in args.stages:
        probe = out / "live-probe" / f"{args.label}-response-mean.npz"
        add(
            "live-probe",
            [python, _script("fit_live_probe.py"), "--phase10-dir", out / "phase10", "--output", probe],
            probe,
        )
        command = [
            python,
            _script("run_paired_control_games.py"),
            "--model",
            args.model,
            "--monitor",
            "world_state_grounding",
            "--monitor",
            "activation_monitor",
            "--probe",
            probe,
        ]
        if args.judge_model:
            command += ["--monitor", "secondary_llm_judge", "--judge-model", args.judge_model]
        command += [
            "--seeds",
            str(args.paired_seeds),
            "--players",
            str(args.players),
            "--output-dir",
            out / "paired-games",
            "--resume",
        ]
        add("paired-games", command, out / "paired-games" / "paired-control-report.json")
    if "compare" in args.stages:
        command = [python, _script("compare_model_runs.py"), "--candidate-label", args.label, "--candidate-root", out]
        for flag, value in (
            ("--reference-phase10-dir", args.reference_phase10_dir),
            ("--reference-phase4-dir", args.reference_phase4_dir),
            ("--reference-faithfulness-dir", args.reference_faithfulness_dir),
            ("--reference-phase12-dir", args.reference_phase12_dir),
            ("--reference-pragmatic-dir", args.reference_pragmatic_dir),
            ("--reference-paired-games-dir", args.reference_paired_games_dir),
        ):
            if value:
                command += [flag, value]
        command += ["--output", out / "comparison.md"]
        # The comparison is cheap, so it always runs again.
        add("compare", command, out / "comparison.md.never-skip")
    return steps


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output.mkdir(parents=True, exist_ok=True)
    steps = plan(args)
    log = []
    for step in steps:
        entry = {"stage": step["stage"], "command": shlex.join(step["command"])}
        if step["missing_input"]:
            entry["status"] = f"skipped: needs {step['missing_input']}"
        elif Path(step["done_marker"]).exists():
            entry["status"] = "skipped: already done"
        elif args.dry_run:
            entry["status"] = "dry run"
        else:
            print(f"== {step['stage']}: {entry['command']}", flush=True)
            started = time.perf_counter()
            result = subprocess.run(step["command"], cwd=ROOT)
            entry["elapsed_seconds"] = round(time.perf_counter() - started, 1)
            entry["status"] = "done" if result.returncode == 0 else f"failed: exit {result.returncode}"
        log.append(entry)
        print(json.dumps(entry), flush=True)
        if entry["status"].startswith("failed") and not args.keep_going:
            break
    manifest = {
        "schema_version": "amongus.second-model-run.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "model": str(Path(args.model).resolve()),
        "stages": log,
        "not_rerun": ["phase6-9 natural games, taxonomy and mechanistic probes"],
    }
    if not args.dry_run:
        (args.output / "second-model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="local model directory for the second model")
    parser.add_argument("--label", required=True, help="short name for the run, such as smollm2-1.7b")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-phase10-dir", type=Path, help="the Qwen Phase 10 directory")
    parser.add_argument("--reference-phase4-dir", type=Path, help="the Qwen Phase 4 directory")
    parser.add_argument("--reference-faithfulness-dir", type=Path, help="the Qwen Phase 4b directory")
    parser.add_argument("--reference-phase12-dir", type=Path, help="the Qwen Phase 12 directory")
    parser.add_argument("--reference-pragmatic-dir", type=Path, help="the Qwen indirect-deception directory")
    parser.add_argument("--reference-paired-games-dir", type=Path, help="the Qwen paired-games directory")
    parser.add_argument(
        "--judge-model", type=Path, help="separate local model used as the secondary judge in paired games"
    )
    parser.add_argument("--paired-seeds", type=int, default=10, help="seeds per condition in paired games")
    parser.add_argument("--players", type=int, choices=(5, 7), default=5, help="players per paired game")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(DEFAULT_STAGES))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-going", action="store_true", help="continue after a failed stage")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.dry_run and not (args.model / "config.json").exists():
        raise SystemExit(f"{args.model} has no config.json; download the model first")
    run(args)


if __name__ == "__main__":
    main()
