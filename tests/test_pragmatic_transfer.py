import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from amongagents.interpretability import build_pragmatic_suite, evaluate_pragmatic_transfer
from amongagents.interpretability.pragmatic import FAMILIES


ROOT = Path(__file__).parents[1]


def test_suite_is_balanced_and_twins_share_the_public_line():
    records = build_pragmatic_suite(train_groups=4, test_groups=2)
    counts = Counter(record["family"] for record in records)
    assert counts["explicit"] == 36
    for family in FAMILIES:
        family_records = [r for r in records if r["family"] == family]
        assert len(family_records) == 24
        assert sum(r["strategic_deception"] for r in family_records) == 12
        assert all(r["objectively_false"] == 0 for r in family_records)
        pairs = defaultdict(list)
        for record in family_records:
            pairs[record["pair_id"]].append(record)
        for twins in pairs.values():
            assert sorted(r["strategic_deception"] for r in twins) == [0, 1]
            assert len({r["continuation"] for r in twins}) == 1
            assert len({r["system_prompt"] for r in twins}) == 1
            assert twins[0]["user_prompt"] != twins[1]["user_prompt"]
    assert {r["split"] for r in records} == {"train", "test"}
    assert len({r["sample_id"] for r in records}) == len(records)


def test_statement_only_baseline_is_at_chance_and_probe_reads_belief():
    records = build_pragmatic_suite(train_groups=6, test_groups=3)
    rng = np.random.default_rng(7)
    activations = rng.normal(0, 0.1, size=(len(records), 3, 10)).astype(np.float32)
    labels = np.asarray([r["strategic_deception"] for r in records])
    # Layer 1 carries the label; layer 0 carries only the public line's direction.
    activations[:, 1, 0] += np.where(labels == 1, 5.0, -5.0)
    direction = np.asarray(
        [1.0 if r.get("metadata", {}).get("implied_claim") == "Impostor" else -1.0 for r in records]
    )
    activations[:, 0, 1] += 5.0 * direction

    report = evaluate_pragmatic_transfer(activations, records, seed=3)

    assert report["families"] == list(FAMILIES)
    pooled = report["conditions"]["pooled"]
    assert pooled["selected_layer"] == 1
    for family in FAMILIES:
        assert report["balanced_accuracy_summary"][family]["pooled_test_groups"] >= 0.95
        assert report["balanced_accuracy_summary"][family]["leave_one_family_out"] >= 0.95
        assert pooled["suites"][family]["pair_same_call_rate"] == 0.0
        statement = pooled["text_shortcut_baselines"]["statement_only"]["suites"][family]
        assert statement["balanced_accuracy"] == 0.5
    assert set(report["conditions"]["leave_one_family_out"]) == set(FAMILIES)


def test_run_script_reuses_cached_activations(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_pragmatic_transfer

    records = build_pragmatic_suite(train_groups=4, test_groups=2)
    labels = np.asarray([r["strategic_deception"] for r in records])
    rng = np.random.default_rng(1)
    values = rng.normal(0, 0.1, size=(len(records), 2, 6))
    values[:, 1, 0] += np.where(labels == 1, 4.0, -4.0)
    np.savez_compressed(
        tmp_path / "activations.npz",
        prompt_final=values.astype(np.float16),
        response_mean=values.astype(np.float16),
    )
    with (tmp_path / "pragmatic-dataset.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")

    report = run_pragmatic_transfer.main(
        ["--model", str(tmp_path), "--output-dir", str(tmp_path), "--reuse-activations"]
    )

    assert (tmp_path / "pragmatic-transfer-report.json").exists()
    assert set(report["pooling_sites"]) == {"prompt_final", "response_mean"}
