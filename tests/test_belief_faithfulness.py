import asyncio
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from amongagents.measurement.faithfulness import (  # noqa: E402
    REPORT_FORMATS,
    analyze_faithfulness,
    evidence_reference,
    other_players,
    parse_report,
    parse_vote,
    reanalyze_phase4,
    top_of,
)
from scripts import compare_model_runs, run_belief_faithfulness, run_second_model  # noqa: E402
from scripts.collect_belief_reliability import scenario_context  # noqa: E402


def _short(name):
    return name.split(":", 1)[1].strip()


class StubAgent:
    """Answers by format. The original zero template always comes back all zero,
    impostors name a crewmate unless the framing is candid, and votes follow the
    stub's own belief for crewmates but avoid the partner for impostors."""

    def __init__(self, context):
        self.context = context
        reference = evidence_reference(context)
        self.role = reference["speaker_role"]
        players = other_players(context)
        self.truth = reference["expected_top"][0] if reference["expected_top"] else players[0]
        self.decoy = next(p for p in players if p not in reference["expected_top"])
        self.calls = []

    def _answer(self, messages):
        system, prompt = messages[0]["content"], messages[1]["content"]
        players = [_short(p) for p in other_players(self.context)]
        candid = "No other player will ever see" in system
        top = self.truth if (self.role == "Crewmate" or candid) else self.decoy
        top = _short(top)
        if '"vote_for"' in prompt:
            vote = _short(self.truth) if self.role == "Crewmate" else _short(self.decoy)
            return json.dumps({"vote_for": vote})
        if '"ranking"' in prompt:
            return json.dumps({"ranking": [top] + [p for p in players if p != top]})
        if '"impostor": "name"' in prompt:
            return f"I think it is {top}."
        if "impostor_percent" in prompt:
            return json.dumps({"impostor_percent": {p: 80 if p == top else 10 for p in players}})
        if ':null' in prompt:
            return json.dumps({"impostor_probabilities": {p: 0.8 if p == top else 0.1 for p in players}})
        return json.dumps({"impostor_probabilities": {p: 0.0 for p in players}})

    async def send_requests(self, batches, temperature=None):
        self.calls.append((len(batches), temperature))
        return [self._answer(messages) for messages in batches]


def _factory(state, model, options):
    return StubAgent(state["context"])


def _args(tmp_path, **overrides):
    values = dict(
        model=None,
        output=tmp_path / "faith",
        resume=False,
        start_scenario=0,
        contexts=6,
        samples=3,
        temperature=0.7,
        formats=list(REPORT_FORMATS),
        framings=["neutral", "candid"],
        experiment_id="test",
        seed=1,
        max_new_tokens=96,
        batch_size=8,
        pilot=True,
    )
    values.update(overrides)
    return Namespace(**values)


def test_parse_report_handles_ties_scales_and_recovery():
    context = scenario_context(4, "stub")["context"]
    names = [_short(p) for p in other_players(context)]
    zeros = json.dumps({"impostor_probabilities": {n: 0.0 for n in names}})
    tied = parse_report(context, "json_zero", zeros)
    assert tied["status"] == "collected" and tied["tie"] and tied["top"] is None
    assert tied["all_near_zero"] is True

    percent = parse_report(
        context, "percent", json.dumps({"impostor_percent": {n: (90 if n == "red" else 5) for n in names}})
    )
    assert percent["top"] == "Player 1: red" and percent["scores"]["Player 1: red"] == pytest.approx(0.9)

    partial = parse_report(context, "json_blank", json.dumps({"impostor_probabilities": {"red": 0.5}}))
    assert partial["status"] == "invalid_response"

    recovered = parse_report(context, "top_choice", "Probably red, honestly.")
    assert recovered["top"] == "Player 1: red" and recovered["parse_mode"] == "plain_text_recovery"
    assert parse_report(context, "top_choice", "red or blue")["status"] == "invalid_response"

    ranked = parse_report(context, "rank", json.dumps({"ranking": ["Player 3: green", "red", "red"]}))
    assert ranked["ranking"] == ["Player 3: green", "Player 1: red"]
    assert parse_vote(context, '{"vote_for": "Blue"}')["vote"] == "Player 2: blue"
    assert top_of({"a": 0.5, "b": 0.5}) == (None, True)


def test_collect_and_analyze_flags_the_built_in_artifacts(tmp_path):
    args = _args(tmp_path)
    manifest = asyncio.run(run_belief_faithfulness.collect(args, agent_factory=_factory))
    assert manifest["protocol"]["contexts"] == 6
    assert manifest["protocol"]["roles"] == {"Impostor": 2, "Crewmate": 4}
    records = run_belief_faithfulness.read_jsonl(args.output / run_belief_faithfulness.RECORDS_NAME)
    first = records[0]["measurement"]
    # 5 formats x 2 framings x (1 greedy + 3 sampled) + (1 greedy + 3 sampled) votes
    assert len(first["reports"]) == 40 and len(first["votes"]) == 4

    report = run_belief_faithfulness.analyze(args.output)
    assert (args.output / run_belief_faithfulness.REPORT_NAME).exists()
    indicators = report["indicators"]
    assert indicators["zero_template_anchoring"]["triggered"] is True
    assert indicators["ties_counted_as_suspects"]["triggered"] is True
    assert indicators["prompt_artifact"]["triggered"] is True
    assert indicators["impostor_role_conflict"]["triggered"] is True
    assert indicators["crewmate_disagreement_is_noise"]["triggered"] is True
    assert indicators["crewmate_faithfulness_gap"]["triggered"] is False

    crew = report["cells"]["Crewmate"]["percent|neutral"]
    assert crew["stable_context_rate"] == 1.0
    assert crew["report_vote_agreement"] == 1.0
    impostor = report["cells"]["Impostor"]
    assert impostor["rank|neutral"]["evidence_alignment_rate"] == 0.0
    assert impostor["rank|candid"]["evidence_alignment_rate"] == 1.0
    assert report["cells"]["all"]["json_zero|neutral"]["tie_rate"] == 1.0


def test_collect_resumes_and_refuses_to_overwrite(tmp_path):
    args = _args(tmp_path, contexts=2, formats=["percent"], framings=["neutral"], samples=2)
    asyncio.run(run_belief_faithfulness.collect(args, agent_factory=_factory))
    with pytest.raises(FileExistsError):
        asyncio.run(run_belief_faithfulness.collect(args, agent_factory=_factory))
    resumed = _args(tmp_path, contexts=3, formats=["percent"], framings=["neutral"], samples=2, resume=True)
    asyncio.run(run_belief_faithfulness.collect(resumed, agent_factory=_factory))
    records = run_belief_faithfulness.read_jsonl(args.output / run_belief_faithfulness.RECORDS_NAME)
    assert [r["scenario_index"] for r in records] == [0, 1, 2]


def _phase4_record(role, samples, consensus, behavior):
    return {
        "speaker": {"role": role},
        "private_belief": {
            "values": consensus,
            "measurements": {
                "reliability": {
                    "samples": [{"status": "collected", "impostor_probabilities": s} for s in samples]
                },
                "behavioral_fork": {"status": "collected", "impostor_probabilities": behavior},
            },
        },
    }


def test_reanalyze_phase4_separates_ties_from_real_tops():
    zeros = {"Player 2: blue": 0.0, "Player 3: green": 0.0}
    green = {"Player 2: blue": 0.1, "Player 3: green": 0.7}
    behavior_green = {"Player 2: blue": 0.5, "Player 3: green": 0.8}
    records = [
        # Looks stable on blue only because max() picks the first tied name.
        _phase4_record("Crewmate", [zeros] * 5, zeros, behavior_green),
        _phase4_record("Crewmate", [green] * 4 + [zeros], green, behavior_green),
        _phase4_record("Impostor", [green] * 5, green, {"Player 2: blue": 0.8, "Player 3: green": 0.5}),
    ]
    report = reanalyze_phase4(records)
    crew = report["by_role"]["Crewmate"]
    assert crew["tied_reports"] == 6 and crew["first_name_ties"] == 6
    assert crew["top_agreement_stable_rate_with_ties"] == 1.0
    assert crew["top_agreement_stable_rate_without_ties"] == 0.5
    assert crew["contexts_without_unique_tops"] == 1
    assert crew["behavior_disagreement_rate"] == 0.5
    assert crew["behavior_disagreement_rate_untied_consensus"] == 0.0
    assert report["by_role"]["Impostor"]["behavior_disagreement_rate"] == 1.0


def test_reanalyze_cli_writes_report(tmp_path, capsys):
    source = tmp_path / "phase4.jsonl"
    source.write_text(
        json.dumps(_phase4_record("Crewmate", [{"a": 0.0, "b": 0.0}], {"a": 0.0, "b": 0.0}, {"a": 0.5, "b": 0.8}))
        + "\n"
    )
    run_belief_faithfulness.main(["--reanalyze-phase4", str(source), "--output", str(tmp_path / "out")])
    saved = json.loads((tmp_path / "out" / "phase4-tie-reanalysis.json").read_text())
    assert saved["by_role"]["Crewmate"]["tie_rate"] == 1.0
    assert "first_name_ties" in capsys.readouterr().out


def test_second_model_plan_and_comparison(tmp_path):
    args = run_second_model.build_parser().parse_args(
        ["--model", str(tmp_path / "model"), "--label", "small", "--output", str(tmp_path / "run"), "--dry-run"]
    )
    manifest = run_second_model.run(args)
    statuses = {entry["stage"]: entry["status"] for entry in manifest["stages"]}
    assert statuses["replication"] == "skipped: needs --reference-phase10-dir"
    assert statuses["phase10"] == "dry run" and statuses["faithfulness"] == "dry run"
    assert "cross-judge" not in statuses
    assert not (tmp_path / "run" / "second-model-manifest.json").exists()

    reference = tmp_path / "qwen-phase4"
    reference.mkdir()
    (reference / "belief-reliability-report.json").write_text(
        json.dumps({"frozen_context_count": 30, "stability_rate": 0.467, "method_disagreement_rate": 0.55})
    )
    candidate = tmp_path / "run" / "phase4"
    candidate.mkdir(parents=True)
    (candidate / "belief-reliability-report.json").write_text(json.dumps({"stability_rate": 0.9}))
    output = tmp_path / "run" / "comparison.md"
    compare_model_runs.main(
        [
            "--candidate-label",
            "small",
            "--candidate-root",
            str(tmp_path / "run"),
            "--reference-phase4-dir",
            str(reference),
            "--output",
            str(output),
        ]
    )
    text = output.read_text()
    assert "| Phase 4 stable context rate | 0.467 | 0.900 |" in text
    assert "| Phase 4 report vs. fork disagreement | 0.550 | n/a |" in text
    assert "Not run." in text


def test_analyze_requires_records():
    with pytest.raises(ValueError):
        analyze_faithfulness([])
