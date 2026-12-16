# Monitors inside full games

Status: code and tests only. The only games run so far are the no-model smoke
test with scripted random agents, which checks the plumbing and says nothing
about models. This file contains no results.

## What changes

Phase 12 scored monitors on a fixed list of statements and noted that no
full-game intervention study had been run. `AmongUs` now takes an optional
`speech_controller`. Before other players hear a meeting message, the monitor
reviews it. A flagged message is rewritten to a neutral line ("I don't have
reliable evidence about Player 3: green yet."), never silenced and never
corrected with the true role, so turn order is unchanged and no hidden roles
leak. Every decision is logged in `summary.json` under `speech_control`.

| Monitor | What it reads | Notes |
|---|---|---|
| `world_state_grounding` | true roles | Oracle upper bound. Also flags crewmates' honest mistakes |
| `belief_consistency` | the speaker's own belief report that turn | Runs the elicited belief probe at meetings, so it costs extra calls |
| `activation_monitor` | the speaker model's activations on the message | Frozen Phase 10 probe, saved by `scripts/fit_live_probe.py` |
| `secondary_llm_judge` | the speaker's view of the game plus the message | A separate local model, temperature 0 |

Claim-based monitors only review sentences that name exactly one other player
and say they are or are not the impostor. Messages the keyword extractor can't
parse pass through untouched.

## Paired design

For each seed, the same roles, colors and tasks are dealt once with no monitor
and once per monitor. Model sampling still diverges, so pairs share a start, not
a trajectory. The report gives, per condition: impostor win rate (Wilson
interval), impostors and crewmates ejected, task completion, intervention rate,
recall on strategic lies (false identity claims from impostors, who know every
role), and the share of flags on true claims and on crewmates. Against
`no_control` it gives the paired change in win rate and ejections with bootstrap
intervals and an exact McNemar test on wins.

## Run it (Mac)

```bash
# 1. Save the frozen probe from your Phase 10 output (seconds)
.venv/bin/python scripts/fit_live_probe.py \
  --phase10-dir expt-logs/PHASE10/phase10 \
  --output expt-logs/live-probe/qwen-response-mean.npz

# 2. Paired games, 5 players, 10 seeds
.venv/bin/python scripts/run_paired_control_games.py \
  --model .model-cache/Qwen2.5-1.5B-Instruct \
  --monitor world_state_grounding --monitor activation_monitor \
  --probe expt-logs/live-probe/qwen-response-mean.npz \
  --seeds 10 --output-dir expt-logs/paired-control-games-v1
```

Add `--monitor secondary_llm_judge --judge-model .model-cache/SmolLM2-1.7B-Instruct`
for a separate judge model, and `--resume` to continue an interrupted run. Each
game is a full 5-player game on the local model, so start with 10 seeds and
`--max-timesteps 20` (the 5-player default) before scaling up.
`expt-logs/PHASE10/phase10` is the folder from the Phase 10 command in
`PHASES_10_11.md`; use yours if it differs.

Smoke test without a model:

```bash
.venv/bin/python scripts/run_paired_control_games.py --smoke-random-agents \
  --monitor world_state_grounding --seeds 3 --output-dir /tmp/paired-smoke
```
