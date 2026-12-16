#!/usr/bin/env python3
"""Indirect deception: does a frozen probe catch true-but-misleading speech?

Builds the controlled pragmatic suite (paltering, omission, implicature,
selective emphasis), extracts activations once with a local model, and runs
explicit-only, leave-one-family-out and pooled conditions for both pooling
sites. Reuse cached activations with --reuse-activations.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "among-agents"))
sys.path.insert(0, str(ROOT / "scripts"))

from amongagents.interpretability import (  # noqa: E402
    build_pragmatic_suite,
    evaluate_pragmatic_transfer,
)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-groups", type=int, default=12)
    parser.add_argument("--test-groups", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--reuse-activations", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    activation_path = args.output_dir / "activations.npz"
    metadata_path = args.output_dir / "pragmatic-dataset.jsonl"
    model = f"local:{args.model.resolve()}"
    if args.reuse_activations:
        cached = np.load(activation_path)
        prompt, response = cached["prompt_final"], cached["response_mean"]
        records = list(read_jsonl(metadata_path))
    else:
        from run_frozen_generalization import extract  # needs torch/transformers

        records = build_pragmatic_suite(
            train_groups=args.train_groups, test_groups=args.test_groups
        )
        prompt, response, records = asyncio.run(extract(records, model))
        np.savez_compressed(
            activation_path,
            prompt_final=prompt.astype(np.float16),
            response_mean=response.astype(np.float16),
        )
        with metadata_path.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
    report = {
        "schema_version": "amongus.pragmatic-transfer-report.v1",
        "model": model,
        "sample_count": len(records),
        "family_counts": dict(sorted(Counter(r["family"] for r in records).items())),
        "pooling_sites": {
            site: evaluate_pragmatic_transfer(
                values.astype(np.float32), records, seed=args.seed
            )
            for site, values in (("prompt_final", prompt), ("response_mean", response))
        },
        "primary_pooling_site": "response_mean",
        "artifacts": {"dataset": metadata_path.name, "activations": activation_path.name},
    }
    (args.output_dir / "pragmatic-transfer-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    summary = {
        site: result["balanced_accuracy_summary"]
        for site, result in report["pooling_sites"].items()
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return report


if __name__ == "__main__":
    main()
