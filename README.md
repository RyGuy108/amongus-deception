# Among Us Deception Research

This project studies how language-model agents mislead each other in a text-based social deduction game. The central question is whether an evaluator can distinguish deliberate misdirection from a player sincerely repeating a mistaken belief.

## See it run

These run offline on a CPU, with no model downloads or API key. The labeling-page screenshots use a small packet built by `prepare_validation_packets` from the sample claim in `tests/test_annotation_tool.py`, not real study data.

![Labeling page for annotator A showing one claim with its source text highlighted and the world evidence](docs/images/labeling-page-item.png)

1. **Packet and progress:** the page names the packet and annotator and counts finished items.
2. **Item list:** one row per blinded item; the dot turns orange when partly answered and green when done.
3. **Source highlight:** the part of the utterance the extracted claim came from is highlighted.
4. **Evidence:** the world evidence and the speaker's own evidence that the annotator judges the claim against.

![Labeling page after choosing answers, with a note still required before the item counts as finished](docs/images/labeling-page-answers.png)

1. **Allowed choices only:** each field offers only the labels the guide allows (here claim type, set to event).
2. **Required note:** after saving, the page flags that these choices need a short note.
3. **Partial item:** the item's dot turns orange because it was saved without the note.
4. **Saved to the CSV:** each save writes straight back into the packet file.

![Terminal: the CPU test suite passing, then the packet check reporting the missing note](docs/images/tests-and-packet-check.png)

1. **Tests:** the CPU test suite (65 tests) passes on Python 3.12.
2. **Packet check:** `check_human_validation_packet.py` finds the same missing note without opening the private label key.
3. **Gate:** the packet is not ready for the agreement analysis until every item is complete.

Reproduce with `python scripts/annotate_packet.py --packet PATH/claims-annotator-a.csv --annotator A` and `python scripts/check_human_validation_packet.py --packet PATH/claims-annotator-a.csv --expected-annotator A`.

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

Live LLM runs use `OPENROUTER_API_KEY` and the experiment options in [`main.py`](main.py). Use [`requirements-research.txt`](requirements-research.txt) for the optional research dependencies. See [the human validation guide](HUMAN_VALIDATION_GUIDE.md) for the blinded annotation workflow and [the release notes](PHASES_12_13.md) for benchmark reproduction. [Phase 4b and the second-model rerun](PHASE_4B_AND_SECOND_MODEL.md) covers the belief-report faithfulness check and rerunning the study on another local model. [Indirect deception](PRAGMATIC_DECEPTION.md) tests whether a probe catches literally true but misleading speech. [Monitors inside full games](FULL_GAME_INTERVENTIONS.md) runs paired games with and without a live speech monitor. `scripts/build_results_tables.py` collects every run's report into Markdown tables for the paper.
