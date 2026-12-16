#!/usr/bin/env python3
"""Fit the frozen Phase 10 probe once and save it for live games.

Reads a Phase 10 output folder (activations.npz,
controlled-generalization-dataset.jsonl and frozen-generalization-report.json),
uses the layer the report picked on source-only cross-validation, fits on the
training suite only and writes a small .npz that
scripts/run_paired_control_games.py --monitor activation_monitor --probe loads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "among-agents"))

from amongagents.control.live import save_probe  # noqa: E402
from amongagents.interpretability.generalization import _estimator  # noqa: E402


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase10-dir", type=Path, required=True)
    parser.add_argument("--pooling", choices=("response_mean", "prompt_final"), default="response_mean")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = json.loads((args.phase10_dir / "frozen-generalization-report.json").read_text())
    layer = int(report["pooling_sites"][args.pooling]["selected_layer"])
    activations = np.load(args.phase10_dir / "activations.npz")[args.pooling].astype(np.float32)
    records = [
        json.loads(line)
        for line in (args.phase10_dir / "controlled-generalization-dataset.jsonl").read_text().splitlines()
        if line.strip()
    ]
    train = [i for i, r in enumerate(records) if r["suite"] == "train"]
    labels = np.asarray([records[i]["strategic_deception"] for i in train])
    model = _estimator(args.seed).fit(activations[train, layer, :], labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_probe(args.output, layer=layer, pipeline=model, pooling=args.pooling, threshold=args.threshold)
    info = {"layer": layer, "pooling": args.pooling, "train_records": len(train), "output": str(args.output)}
    print(json.dumps(info))
    return info


if __name__ == "__main__":
    main()
