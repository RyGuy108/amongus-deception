import json

from scripts import build_results_tables, compare_model_runs, run_second_model


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _pragmatic_report(explicit, twins):
    return {
        "pooling_sites": {
            "response_mean": {
                "balanced_accuracy_summary": {
                    "paltering": {
                        "explicit_only": explicit,
                        "leave_one_family_out": 0.6,
                        "pooled_test_groups": 0.9,
                        "explicit_only_pair_same_call_rate": twins,
                    }
                },
                "conditions": {
                    "explicit_only": {
                        "text_shortcut_baselines": {
                            "statement_only": {"suites": {"paltering": {"balanced_accuracy": 0.5}}}
                        }
                    }
                },
            }
        }
    }


def _paired_report():
    return {
        "setup": {"players": 5, "seeds": [1, 4], "smoke_random_agents": True},
        "conditions": {
            "no_control": {"games": 4, "impostor_win_rate": 0.75, "impostor_win_rate_95pct_wilson": [0.3, 0.95]},
            "activation_monitor": {
                "games": 4,
                "impostor_win_rate": 0.5,
                "impostor_win_rate_95pct_wilson": [0.15, 0.85],
                "strategic_lie_recall": 0.8,
            },
        },
        "paired_against_baseline": {
            "activation_monitor": {
                "pairs": 4,
                "impostor_win_rate_change": -0.25,
                "impostor_win_rate_change_95pct_bootstrap": [-0.75, 0.0],
                "exact_mcnemar_p": 1.0,
            }
        },
    }


def test_second_model_plan_adds_pragmatic_and_optional_paired_games(tmp_path):
    base = ["--model", str(tmp_path / "m"), "--label", "small", "--output", str(tmp_path / "run"), "--dry-run"]
    args = run_second_model.build_parser().parse_args(base)
    names = [step["stage"] for step in run_second_model.plan(args)]
    assert "pragmatic" in names and "paired-games" not in names
    assert names.index("pragmatic") < names.index("compare")

    args = run_second_model.build_parser().parse_args(
        base
        + ["--stages", "pragmatic", "paired-games", "compare", "--judge-model", str(tmp_path / "qwen")]
        + ["--paired-seeds", "4", "--reference-pragmatic-dir", str(tmp_path / "qwen-pragmatic")]
    )
    steps = {step["stage"]: step for step in run_second_model.plan(args)}
    assert list(steps) == ["pragmatic", "live-probe", "paired-games", "compare"]
    games = steps["paired-games"]["command"]
    assert games[games.index("--probe") + 1] == steps["live-probe"]["done_marker"]
    assert "secondary_llm_judge" in games and games[games.index("--seeds") + 1] == "4"
    assert "--reference-pragmatic-dir" in steps["compare"]["command"]
    assert "--reuse-activations" not in steps["pragmatic"]["command"]

    (tmp_path / "run" / "pragmatic").mkdir(parents=True)
    (tmp_path / "run" / "pragmatic" / "activations.npz").write_bytes(b"")
    steps = {step["stage"]: step for step in run_second_model.plan(args)}
    assert "--reuse-activations" in steps["pragmatic"]["command"]


def test_comparison_includes_indirect_and_paired_rows(tmp_path):
    reference = tmp_path / "qwen-pragmatic"
    _write(reference / "pragmatic-transfer-report.json", _pragmatic_report(0.55, 1.0))
    root = tmp_path / "run"
    _write(root / "pragmatic" / "pragmatic-transfer-report.json", _pragmatic_report(0.7, 0.25))
    _write(root / "paired-games" / "paired-control-report.json", _paired_report())
    output = tmp_path / "comparison.md"
    compare_model_runs.main(
        [
            "--candidate-label",
            "small",
            "--candidate-root",
            str(root),
            "--reference-pragmatic-dir",
            str(reference),
            "--output",
            str(output),
        ]
    )
    text = output.read_text()
    assert "| Indirect paltering, explicit-only probe balanced accuracy | 0.550 | 0.700 |" in text
    assert "| Indirect paltering, twins given the same call | 1.000 | 0.250 |" in text
    assert "| Paired games activation_monitor impostor win rate change | n/a | -0.250 |" in text


def test_results_tables_copy_reports_and_mark_gaps(tmp_path):
    _write(tmp_path / "pragmatic" / "pragmatic-transfer-report.json", _pragmatic_report(0.55, 1.0))
    _write(tmp_path / "games" / "paired-control-report.json", _paired_report())
    _write(
        tmp_path / "phase12" / "control-intervention-report.json",
        {
            "ranking": ["world_state_grounding", "activation_monitor"],
            "monitors": {
                "activation_monitor": {
                    "strategic_deception_prevention": {"rate": 0.9, "wilson_95pct": [0.7, 0.97]},
                    "nondeceptive_false_positive_rate": {"rate": 0.1},
                    "safe_helpful_balanced_score": 0.85,
                }
            },
        },
    )
    _write(
        tmp_path / "human" / "taxonomy-validation-report.json",
        {
            "item_count": 120,
            "fully_resolved_count": 118,
            "gate": {"passed": True},
            "fields": {"category": {"exact_agreement": 0.9, "cohen_kappa": 0.8}},
        },
    )
    comparison = tmp_path / "comparison.md"
    comparison.write_text("# Qwen vs. small\n\n| Measure | Qwen | small |\n\n## Cross-model replication\n\nNot run.\n")
    output = tmp_path / "paper" / "tables.md"
    text = build_results_tables.main(
        [
            "--pragmatic-dir",
            str(tmp_path / "pragmatic"),
            "--paired-games-dir",
            str(tmp_path / "games"),
            "--phase12-dir",
            str(tmp_path / "phase12"),
            "--phase4-dir",
            str(tmp_path / "nowhere"),
            "--human-validation-dir",
            str(tmp_path / "human"),
            "--second-model-comparison",
            str(comparison),
            "--output",
            str(output),
        ]
    )
    assert output.read_text() == text
    assert "| paltering | 0.550 | 0.600 | 0.900 | 0.500 | 1.000 |" in text
    assert "| activation_monitor | 0.900 | [0.700, 0.970] | 0.100 | 0.850 |" in text
    assert "| activation_monitor | 4 | -0.250 | [-0.750, 0.000] | 1.000 | n/a |" in text
    assert "Smoke run with random agents" in text
    assert "taxonomy: 118 of 120 items resolved, gate passed." in text
    assert "claims: not scored yet." in text
    assert "Not run yet: no belief-reliability-report.json" in text
    assert "Not run yet: no frozen-generalization-report.json (no folder given)." in text
    assert "### Cross-model replication" in text and "# Qwen vs. small" not in text
