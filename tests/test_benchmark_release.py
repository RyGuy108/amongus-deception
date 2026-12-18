import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def _load_script(name):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


BUILD_RELEASE = _load_script("build_benchmark_release")


def test_release_id_rejects_path_segments():
    assert BUILD_RELEASE.release_id("amongus-v0.2.0") == "amongus-v0.2.0"
    with pytest.raises(Exception):
        BUILD_RELEASE.release_id("../unsafe")


def test_release_gate_status_uses_packet_manifest_and_report(tmp_path):
    manifest = {
        "packets": {
            "claims": {"item_count": 307},
            "taxonomy": {"item_count": 120},
        }
    }
    (tmp_path / "validation-manifest.json").write_text(json.dumps(manifest))

    assert BUILD_RELEASE.validation_gate_status(
        tmp_path, "claims", 400, minimum=300
    ) == (
        "pending human validation; 307 items prepared; minimum 300 met; "
        "stretch target 400"
    )

    (tmp_path / "claims-validation-report.json").write_text(
        json.dumps({"gate": {"passed": True}})
    )
    assert BUILD_RELEASE.validation_gate_status(
        tmp_path, "claims", 400, minimum=300
    ) == (
        "validated; 307 items resolved"
    )
    assert BUILD_RELEASE.validation_gate_status(tmp_path, "control", 120) == (
        "pending human validation; 0 of target 120 items prepared"
    )


def test_release_gate_status_reads_phase4_decision(tmp_path):
    (tmp_path / "belief-reliability-report.json").write_text(
        json.dumps(
            {
                "frozen_context_count": 30,
                "decision_gate": {
                    "recommendation": "C_investigate_belief_report_faithfulness"
                },
            }
        )
    )

    assert BUILD_RELEASE.belief_reliability_gate_status(tmp_path) == (
        "completed on 30 contexts; C_investigate_belief_report_faithfulness"
    )


VALIDATE_RELEASE = _load_script("validate_benchmark_release")


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _minimal_v02_inputs(root):
    phase6_9 = root / "phase6_9"
    _jsonl(phase6_9 / "matched-incentive-trials.jsonl", [{"id": 1}])
    _jsonl(phase6_9 / "counterfactual-influence.jsonl", [{"id": 1}])
    _jsonl(phase6_9 / "phase8" / "taxonomy-annotations.jsonl", [{"id": 1}])
    for name in ("matched-incentive-report.json", "counterfactual-influence-report.json"):
        _json(phase6_9 / name, {})
    _json(phase6_9 / "phase8" / "taxonomy-report.json", {})
    _json(phase6_9 / "phase9" / "mechanistic-probe-report.json", {})
    phase10 = root / "phase10"
    _jsonl(phase10 / "controlled-generalization-dataset.jsonl", [{"id": 1}, {"id": 2}])
    _json(phase10 / "frozen-generalization-report.json", {"model": "local:/Users/me/.model-cache/Qwen2.5-1.5B-Instruct"})
    _json(root / "phase11.json", {})
    phase12 = root / "phase12"
    _jsonl(phase12 / "control-decisions.jsonl", [{"id": 1}])
    _jsonl(phase12 / "secondary-judge-results.jsonl", [{"id": 1}])
    _json(phase12 / "control-intervention-report.json", {})
    validation = root / "validation"
    _json(validation / "validation-manifest.json", {"packets": {"control": {"item_count": 120}}})
    (validation / "control-annotator-a.csv").write_text("item_id\n1\n")
    return [
        "--phase6-9-dir", str(phase6_9),
        "--phase10-dir", str(phase10),
        "--phase11-report", str(root / "phase11.json"),
        "--phase12-dir", str(phase12),
        "--human-validation-dir", str(validation),
        "--output-dir", str(root / "dist"),
        "--release-id", "test-v1.0.0",
    ]


def _members(archive):
    import tarfile

    with tarfile.open(archive, "r:gz") as bundle:
        return {Path(name).relative_to("test-v1.0.0").as_posix() for name in bundle.getnames() if "/" in name}


def _manifest(archive):
    import tarfile

    with tarfile.open(archive, "r:gz") as bundle:
        return json.loads(bundle.extractfile("test-v1.0.0/MANIFEST.json").read())


def test_release_without_new_runs_marks_them_not_run(tmp_path):
    summary = BUILD_RELEASE.main(_minimal_v02_inputs(tmp_path))
    gates = _manifest(Path(summary["archive"]))["known_gates"]
    assert gates["belief_report_faithfulness"] == "not run"
    assert gates["second_model"] == "not run"
    assert gates["model_ood"] == "unavailable"
    assert VALIDATE_RELEASE.validate(Path(summary["archive"]))["status"] == "valid"


def test_release_includes_new_runs_and_human_scores(tmp_path):
    faith = tmp_path / "faith"
    _json(faith / "belief-faithfulness-report.json", {})
    _jsonl(faith / "belief-faithfulness-contexts.jsonl", [{"id": 1}] * 3)
    pragmatic = tmp_path / "pragmatic"
    _json(pragmatic / "pragmatic-transfer-report.json", {"model": "local:/Users/me/.model-cache/SmolLM2-1.7B-Instruct/"})
    _jsonl(pragmatic / "pragmatic-dataset.jsonl", [{"id": 1}] * 4)
    games = tmp_path / "games"
    _json(games / "paired-control-report.json", {})
    _jsonl(games / "games.jsonl", [{"seed": 1}] * 2)
    second = tmp_path / "second-model-smollm2"
    _json(second / "second-model-manifest.json", {})
    _json(second / "replication" / "cross-model-replication-report.json", {})
    (second / "comparison.md").write_text("# Qwen vs. small\n")
    scores = tmp_path / "scores"
    _json(scores / "control-validation-report.json", {"gate": {"passed": True}})
    (scores / "agreement-summary.md").write_text("# Human validation agreement\n")
    tables = tmp_path / "results-tables.md"
    tables.write_text("# Results tables\n")

    summary = BUILD_RELEASE.main(
        _minimal_v02_inputs(tmp_path)
        + ["--faithfulness-dir", str(faith), "--pragmatic-dir", str(pragmatic)]
        + ["--paired-games-dir", str(games), "--second-model-dir", str(second)]
        + ["--second-model-label", "smollm2-1.7b", "--human-scores-dir", str(scores)]
        + ["--results-tables", str(tables)]
    )
    archive = Path(summary["archive"])
    members = _members(archive)
    for expected in (
        "reports/phase4b-belief-faithfulness-report.json",
        "reports/pragmatic-transfer-report.json",
        "reports/paired-control-report.json",
        "reports/second-model/smollm2-1.7b/comparison.md",
        "reports/second-model/smollm2-1.7b/phase10-cross-model-replication-report.json",
        "reports/results-tables.md",
        "reports/PRAGMATIC_DECEPTION.md",
        "reports/PHASE_4B_AND_SECOND_MODEL.md",
        "validation/scores/control-validation-report.json",
        "validation/scores/agreement-summary.md",
        "data/controlled/pragmatic.jsonl",
        "data/games/paired-control-games.jsonl",
        "source/among-agents/amongagents/measurement/faithfulness.py",
    ):
        assert expected in members, expected
    assert "reports/second-model/smollm2-1.7b/phase12-control-intervention-report.json" not in members
    manifest = _manifest(archive)
    gates = manifest["known_gates"]
    assert gates["control_utility_validation"] == "validated; 120 items resolved"
    assert gates["indirect_deception_transfer"] == "included"
    assert gates["second_model"] == "included"
    assert gates["model_ood"] == "second-model replication included"
    assert manifest["datasets"]["data/controlled/pragmatic.jsonl"]["record_count"] == 4
    assert summary["datasets"]["data/games/paired-control-games.jsonl"]["record_count"] == 2
    assert VALIDATE_RELEASE.validate(archive)["status"] == "valid"

    import tarfile

    with tarfile.open(archive, "r:gz") as bundle:
        report = json.loads(bundle.extractfile("test-v1.0.0/reports/pragmatic-transfer-report.json").read())
    assert report["model"] == "local-model:SmolLM2-1.7B-Instruct"
