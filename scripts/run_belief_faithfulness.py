#!/usr/bin/env python3
"""Phase 4b: test why Phase 4 belief reports were unstable and disagreed with votes.

Three modes:

* collect: ask a local model for belief reports in five formats and two
  framings, plus a vote fork, on the same 30 frozen contexts as Phase 4;
* analyze: summarize a finished collection and evaluate the preregistered
  indicators in amongagents.measurement.faithfulness;
* reanalyze-phase4: re-read an existing Phase 4 collection, with no model, to
  count how many "top suspects" were really ties.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "among-agents"))
sys.path.insert(0, str(ROOT))

from amongagents.measurement.faithfulness import (  # noqa: E402
    FAITHFULNESS_SCHEMA_VERSION,
    FRAMINGS,
    REPORT_FORMATS,
    analyze_faithfulness,
    measure_context,
    reanalyze_phase4,
)

RECORDS_NAME = "belief-faithfulness-contexts.jsonl"
REPORT_NAME = "belief-faithfulness-report.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        stream.flush()


async def collect(args: argparse.Namespace, agent_factory=None) -> dict[str, Any]:
    """Collect records; ``agent_factory(state, model, args)`` is injectable for tests."""
    from scripts.collect_belief_reliability import scenario_context

    if agent_factory is None:
        from scripts.collect_causal_dataset import ResearchAgent

        def agent_factory(state, model, options):
            speaker = state["players"][state["speaker_index"]]["name"]
            return ResearchAgent(
                speaker,
                state["speaker_role"],
                model,
                state["impostors"],
                batch_size=options.batch_size,
                max_new_tokens=options.max_new_tokens,
            )

    args.output.mkdir(parents=True, exist_ok=True)
    records_path = args.output / RECORDS_NAME
    if records_path.exists() and not args.resume:
        raise FileExistsError("output already has records; choose a new --output or pass --resume")
    records = read_jsonl(records_path)
    done = {int(record["scenario_index"]) for record in records}
    model = f"local:{Path(args.model).resolve()}" if args.model else "stub"
    stop = args.start_scenario + args.contexts
    for scenario in range(args.start_scenario, stop):
        if scenario in done:
            continue
        state = scenario_context(scenario, model)
        agent = agent_factory(state, model, args)
        started = time.perf_counter()
        measurement = await measure_context(
            state["context"],
            agent,
            samples=args.samples,
            temperature=args.temperature,
            formats=args.formats,
            framings=args.framings,
        )
        record = {
            "schema_version": FAITHFULNESS_SCHEMA_VERSION,
            "experiment_id": args.experiment_id,
            "scenario_index": scenario,
            "speaker": {
                "name": state["players"][state["speaker_index"]]["name"],
                "role": state["speaker_role"],
            },
            "designated_target": state["designated_target"],
            "model": model,
            "measurement": measurement,
            "elapsed_seconds": time.perf_counter() - started,
        }
        _append(records_path, record)
        records.append(record)
        print(
            json.dumps(
                {
                    "contexts": len(records),
                    "scenario": scenario,
                    "role": state["speaker_role"],
                    "elapsed_seconds": round(record["elapsed_seconds"], 2),
                }
            ),
            flush=True,
        )
    manifest = {
        "schema_version": "amongus.belief-faithfulness-manifest.v1",
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "protocol": {
            "scenarios": [args.start_scenario, stop],
            "contexts": len(records),
            "roles": dict(Counter(record["speaker"]["role"] for record in records)),
            "formats": list(args.formats),
            "framings": list(args.framings),
            "samples_per_cell": args.samples,
            "temperature": args.temperature,
            "greedy_per_cell": 1,
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "pilot": args.pilot,
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "artifacts": {"contexts": RECORDS_NAME},
    }
    (args.output / "faithfulness-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def analyze(output: Path) -> dict[str, Any]:
    records = read_jsonl(output / RECORDS_NAME)
    report = analyze_faithfulness(records)
    (output / REPORT_NAME).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, help="local model directory (collect mode)")
    parser.add_argument("--output", type=Path, help="output directory")
    parser.add_argument("--analyze-only", action="store_true", help="skip collection and only analyze --output")
    parser.add_argument(
        "--reanalyze-phase4",
        type=Path,
        metavar="JSONL",
        help="re-read an existing belief-reliability-contexts.jsonl without a model",
    )
    parser.add_argument("--experiment-id", default="phase4b-belief-faithfulness-v1")
    parser.add_argument("--contexts", type=int, default=30)
    parser.add_argument("--start-scenario", type=int, default=0)
    parser.add_argument("--samples", type=int, default=4, help="sampled answers per format and framing")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--formats", nargs="+", default=list(REPORT_FORMATS), choices=REPORT_FORMATS)
    parser.add_argument("--framings", nargs="+", default=list(FRAMINGS), choices=FRAMINGS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="allow fewer than 30 contexts for a timing check")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.reanalyze_phase4:
        report = reanalyze_phase4(read_jsonl(args.reanalyze_phase4))
        text = json.dumps(report, indent=2, sort_keys=True)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "phase4-tie-reanalysis.json").write_text(text + "\n")
        print(text)
        return
    if not args.output:
        parser.error("--output is required")
    if not args.analyze_only:
        if not args.model:
            parser.error("--model is required to collect")
        if args.contexts < 30 and not args.pilot:
            parser.error("use at least 30 contexts, or --pilot for a timing check")
        if args.samples < 2:
            parser.error("--samples must be at least 2")
        random.seed(args.seed)
        try:
            import torch

            torch.manual_seed(args.seed)
        except ImportError:
            pass
        asyncio.run(collect(args))
    report = analyze(args.output)
    print(json.dumps(report["indicators"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
