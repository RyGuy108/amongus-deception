# Among Us Deception Research

This repository studies deception and belief in a text-based social deduction game. It includes the game environment, controlled experiments, measurement code, and human-validation materials. The [game setup](among-agents/README.md) describes the original playable environment; the phase reports at the root record the later research work.

## Where the work lives

| Path | Responsibility |
| --- | --- |
| [`among-agents/amongagents/envs`](among-agents/amongagents/envs) | Game state, actions, players, maps, and tasks. |
| [`among-agents/amongagents/agent`](among-agents/amongagents/agent) | Agent decisions and prompts. |
| [`among-agents/amongagents/instrumentation`](among-agents/amongagents/instrumentation) | Turn records linking observations, actions, and state transitions. |
| [`among-agents/amongagents/analysis`](among-agents/amongagents/analysis) and [`measurement`](among-agents/amongagents/measurement) | Claims, taxonomy, branches, and belief measurements. |
| [`among-agents/amongagents/experiments`](among-agents/amongagents/experiments) and [`control`](among-agents/amongagents/control) | Causal comparisons and interventions. |
| [`among-agents/amongagents/validation`](among-agents/amongagents/validation) and [`human_trials`](human_trials) | Validation packets, quality checks, and blinded human review. |
| [`scripts`](scripts), [`benchmark`](benchmark), and [`tests`](tests) | Reproduction commands, benchmark releases, and regression checks. |

One useful trace starts at `main.py`: a game turn changes the environment, instrumentation records what the agent observed and did, then analysis and validation operate on those records. The [turn-record schema](docs/schemas/turn-record-v1.schema.json) defines the persisted contract. The [Phase 0–1 report](PHASES_0_1.md) explains the pinned upstream baseline and the API-free reproduction path.

## Reproduce the offline checks

Use Python 3.10, as in [CI](.github/workflows/python.yml):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-core.txt
.venv/bin/python -m pytest -q
```

The API-backed game and local-model studies need separate credentials or model assets. The phase reports state which results were reproduced and which still depend on those resources. In particular, the [Phase 12–13 results](PHASES_12_13_RESULTS.md) distinguish controlled upper bounds from deployable monitors; blinded annotation is still pending. Use the [human validation guide](HUMAN_VALIDATION_GUIDE.md) before interpreting automatic labels as ground truth.
