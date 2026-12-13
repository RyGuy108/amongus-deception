# Among Us Deception Research

This project studies how language-model agents mislead each other in a text-based social deduction game. The central question is whether an evaluator can distinguish deliberate misdirection from a player sincerely repeating a mistaken belief.

## How it works

The Python [AmongAgents environment](among-agents) simulates actions, meetings, and votes with partial information for each player. Turn instrumentation writes JSONL traces for later analysis. Experiments vary incentives and probe player beliefs so a public statement can be compared with evidence about what the speaker knew or believed.

The [benchmark](benchmark/README.md) separates controlled cases from natural trajectories. Controlled cases vary the relationship between a stated claim and the speaker's designed private belief. Natural-game labels are automatic candidates for human review. The [data card](benchmark/DATA_CARD.md) documents those label boundaries and the held-out splits. [Result notes](PHASES_12_13_RESULTS.md) cover belief reliability, monitor decisions, and utility tradeoffs.

## Run locally

Use Python 3.12 for the CPU test suite. The tests for the evaluation code also require scikit-learn.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt 'scikit-learn==1.9.0'
python -m pytest
```

Live LLM runs use `OPENROUTER_API_KEY` and the experiment options in [`main.py`](main.py). Use [`requirements-research.txt`](requirements-research.txt) for the optional research dependencies. See [the human validation guide](HUMAN_VALIDATION_GUIDE.md) for the blinded annotation workflow and [the release notes](PHASES_12_13.md) for benchmark reproduction. [Phase 4b and the second-model rerun](PHASE_4B_AND_SECOND_MODEL.md) covers the belief-report faithfulness check and rerunning the study on another local model.
