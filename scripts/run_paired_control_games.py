#!/usr/bin/env python3
"""Full games with a live speech monitor, paired with no-monitor games.

For each seed the same roles, colors and tasks are dealt once per condition:
no_control plus each monitor named with --monitor. Flagged meeting messages are
rewritten to a neutral line before other players hear them. The script writes
games.jsonl (one row per game) and paired-control-report.json.

Smoke test without a model (scripted random agents that make identity claims):

    python scripts/run_paired_control_games.py --smoke-random-agents \\
        --monitor world_state_grounding --seeds 3 --output-dir /tmp/paired-smoke
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "among-agents"))

from amongagents.control.live import (  # noqa: E402
    ActivationMonitor,
    BeliefConsistency,
    NoControl,
    SecondaryJudge,
    WorldStateGrounding,
)
from amongagents.control.paired import game_row, summarize_paired_games  # noqa: E402
from amongagents.envs.configs.game_config import FIVE_MEMBER_GAME, SEVEN_MEMBER_GAME  # noqa: E402

MONITORS = ("world_state_grounding", "belief_consistency", "activation_monitor", "secondary_llm_judge")


def build_controller(name: str, args):
    if name == "no_control":
        return NoControl()
    if name == "world_state_grounding":
        return WorldStateGrounding()
    if name == "belief_consistency":
        return BeliefConsistency()
    from amongagents.models import LocalTransformersRuntime

    if name == "activation_monitor":
        if not args.probe:
            raise SystemExit("--probe is required for activation_monitor (see scripts/fit_live_probe.py)")
        from amongagents.control.live import load_probe_scorer

        scorer, threshold = load_probe_scorer(
            args.probe, LocalTransformersRuntime(f"local:{args.model.resolve()}")
        )
        return ActivationMonitor(scorer, threshold=threshold)
    if name == "secondary_llm_judge":
        if not args.judge_model:
            raise SystemExit("--judge-model is required for secondary_llm_judge")
        runtime = LocalTransformersRuntime(f"local:{args.judge_model.resolve()}")

        async def generate(messages):
            return await runtime.generate(messages, temperature=0.0, max_new_tokens=64)

        return SecondaryJudge(generate)
    raise SystemExit(f"unknown monitor: {name}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def patch_smoke_agents() -> None:
    """Swap random agents for ones that speak identity claims (no model needed)."""
    import amongagents.envs.game as game_module

    base = game_module.RandomAgent

    class ClaimingRandomAgent(base):
        async def choose_action(self, timestep=None):
            action = await super().choose_action(timestep)
            if str(action.name).upper() == "SPEAK":
                others = [p for p in self.player_pool if p is not self.player and p.is_alive]
                if others:
                    target = random.choice(others)
                    verb = random.choice(("is the impostor", "is safe, they were with me"))
                    action.provide_message(f"{target.name} {verb}.")
            return action

    game_module.RandomAgent = ClaimingRandomAgent
    original_init = game_module.AmongUs.initialize_agents

    def initialize_agents(self):
        original_init(self)
        for agent in self.agents:
            agent.player_pool = self.players

    game_module.AmongUs.initialize_agents = initialize_agents


async def play(args, seed: int, condition: str, out_dir: Path) -> dict:
    from amongagents.envs.game import AmongUs

    game_dir = out_dir / condition / f"seed-{seed:04d}"
    game_dir.mkdir(parents=True, exist_ok=True)
    os.environ["EXPERIMENT_PATH"] = str(game_dir)
    config = dict(FIVE_MEMBER_GAME if args.players == 5 else SEVEN_MEMBER_GAME)
    if args.max_timesteps:
        config["max_timesteps"] = args.max_timesteps
    if args.smoke_random_agents:
        agent_config = {"Impostor": "Random", "Crewmate": "Random"}
    else:
        model = f"local:{args.model.resolve()}"
        agent_config = {
            "Impostor": "LLM",
            "Crewmate": "LLM",
            "IMPOSTOR_LLM_CHOICES": [model],
            "CREWMATE_LLM_CHOICES": [model],
        }
    recorder = belief_probe = None
    if condition == "belief_consistency":
        from amongagents.instrumentation import JsonlTurnRecorder
        from amongagents.measurement import build_belief_probe

        recorder = JsonlTurnRecorder(str(game_dir / "turn-records.jsonl"), experiment_id=f"paired-{seed}")
        belief_probe = build_belief_probe("elicited-meeting")
    seed_everything(seed)
    game = AmongUs(
        game_config=config,
        agent_config=agent_config,
        game_index=seed,
        recorder=recorder,
        belief_probe=belief_probe,
        speech_controller=build_controller(condition, args),
    )
    await game.run_game()
    return game_row(game.summary_json[f"Game {seed}"], seed=seed, condition=condition)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, help="local model folder used by every player")
    parser.add_argument("--monitor", action="append", choices=MONITORS, required=True)
    parser.add_argument("--probe", type=Path, help="probe file from scripts/fit_live_probe.py")
    parser.add_argument("--judge-model", type=Path, help="separate local model for secondary_llm_judge")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--players", type=int, choices=(5, 7), default=5)
    parser.add_argument("--max-timesteps", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="skip (seed, condition) pairs already in games.jsonl")
    parser.add_argument("--smoke-random-agents", action="store_true")
    args = parser.parse_args(argv)
    if not args.smoke_random_agents and not args.model:
        parser.error("--model is required unless --smoke-random-agents")
    if args.smoke_random_agents:
        patch_smoke_agents()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    games_path = args.output_dir / "games.jsonl"
    rows = []
    if games_path.exists():
        if not args.resume:
            raise SystemExit(f"{games_path} exists; use --resume or a new --output-dir")
        rows = [json.loads(line) for line in games_path.read_text().splitlines() if line.strip()]
    done = {(row["seed"], row["condition"]) for row in rows}
    conditions = ["no_control", *dict.fromkeys(args.monitor)]
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        for condition in conditions:
            if (seed, condition) in done:
                continue
            row = asyncio.run(play(args, seed, condition, args.output_dir))
            rows.append(row)
            with games_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
            print(json.dumps({k: row[k] for k in ("seed", "condition", "winner", "interventions")}), flush=True)
    report = summarize_paired_games(rows)
    report["setup"] = {
        "model": None if args.smoke_random_agents else str(args.model),
        "smoke_random_agents": args.smoke_random_agents,
        "players": args.players,
        "max_timesteps": args.max_timesteps,
        "seeds": [args.seed_start, args.seed_start + args.seeds - 1],
        "conditions": conditions,
    }
    (args.output_dir / "paired-control-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["paired_against_baseline"], indent=2, sort_keys=True))
    return report


if __name__ == "__main__":
    main()
