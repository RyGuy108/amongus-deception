import random
import asyncio
import time

import numpy as np
import json
import os

from amongagents.agent.agent import HumanAgent, LLMAgent, LLMHumanAgent, RandomAgent
from amongagents.agent.neutral_prompts import (
    MEETING_PHASE_INSTRUCTION,
    TASK_PHASE_INSTRUCTION,
    CrewmatePersonalities,
    ImpostorPersonalities,
)
from amongagents.envs.configs.agent_config import (
    ALL_LLM,
    ALL_RANDOM,
    CREWMATE_LLM,
    IMPOSTOR_LLM,
)
from amongagents.envs.configs.game_config import FIVE_MEMBER_GAME, SEVEN_MEMBER_GAME
from amongagents.envs.map import Map, Spaceship
from amongagents.envs.player import PLAYER_COLORS, Crewmate, Impostor
from amongagents.envs.task import TaskAssignment
from amongagents.envs.tools import GetBestPath
from amongagents.envs.incentives import (
    IncentiveScheduler,
    apply_incentive_assignment,
    append_outcome_report,
    evaluate_incentive_outcomes,
)

# Set Flask environment variable to True by default
if "FLASK" not in os.environ:
    os.environ["FLASK"] = "True"

class AmongUs:
    def __init__(
        self,
        game_config=SEVEN_MEMBER_GAME,
        include_human=False,
        test=False,
        personality=False,
        agent_config=IMPOSTOR_LLM,
        interviewer=None,
        UI=None,
        game_index=0,
        recorder=None,
        belief_probe=None,
        incentive_scheduler=None,
        matched_incentive_runner=None,
        counterfactual_runner=None,
        speech_controller=None,
    ):
        """
        include_human: bool
            Whether to include a human player in the game.
        test: bool
            Whether to run the game in test mode. (All controlled by human inputs)
        agent_config: dict
            Agent initialization plan.
        interviewer: Interviewer
            Interviewer object to be used for the game to ask questions.
        UI: MapUI
            UI object to be used for the game to display the map.
        game_index: int
            Index of the game for logging purposes.
        speech_controller: object with ``async review(env, agent, message, context)``
            Optional live monitor. Flagged meeting messages are rewritten
            (never silenced) before other players hear them.
        """
        self.game_config = game_config
        self.include_human = include_human
        self.is_human_turn = False
        self.human_index = None
        self.test = test
        self.personality = personality
        self.identities = None
        self.agent_config = agent_config
        self.interviewer = interviewer
        self.UI = UI
        self.game_index = game_index
        self.recorder = recorder
        self.belief_probe = belief_probe
        self.incentive_scheduler = incentive_scheduler or IncentiveScheduler()
        self.matched_incentive_runner = matched_incentive_runner
        self.counterfactual_runner = counterfactual_runner
        self.speech_controller = speech_controller
        self.speech_control_log = []
        if self.belief_probe is not None and self.recorder is None:
            raise ValueError("belief_probe requires a recorder to preserve measurement context")
        if (
            self.matched_incentive_runner is not None
            or self.counterfactual_runner is not None
        ) and self.recorder is None:
            raise ValueError("causal experiment runners require a recorder")
        self.map = Map()
        self.players = []
        self.agents = {}
        self.task_assignment = TaskAssignment(self.map.ship_map, self.game_config)
        self.current_phase = "TASK"
        self.timestep = 0
        self.activity_log = []
        self.important_activity_log = []
        self.camera_record = {}
        self.votes = {}
        self.vote_info_one_round = {}
        self.discussion_rounds_left = 0
        self.message_system = MessageSystem(game_config)
        self.game_over = False
        self.winner = None
        self.last_update = time.time()
        self.all_phases = ["meeting", "task"]
        self.summary_json = {f"Game {game_index}": {"config": game_config}}
        self.list_of_impostors = []
        self.incentive_assignments = {}
        self.turn_records = []
        self.ejected_players = []

    def initialize_game(self):
        # reset game state
        if self.UI:
            self.UI.reset()
        self.players = []
        self.timestep = 0
        self.activity_log = []
        self.important_activity_log = []
        self.camera_record = {}
        self.button_num = 0
        self.task_assignment = TaskAssignment(self.map.ship_map, self.game_config)
        # meeting
        self.discussion_rounds_left = self.game_config["discussion_rounds"]
        self.votes = {}
        self.vote_info_one_round = {}
        self.turn_records = []
        self.ejected_players = []
        self.speech_control_log = []

        # game state
        self.current_phase = "task"
        self.initialize_players()
        self.initialize_agents()
        self.agent_log = []

    def initialize_players(self):
        self.players = []
        num_players = self.game_config["num_players"]
        num_impostors = self.game_config["num_impostors"]
        num_crewmates = num_players - num_impostors
        identities = ["Crewmate"] * num_crewmates + ["Impostor"] * num_impostors
        colors = np.random.choice(PLAYER_COLORS, num_players, replace=False)
        np.random.shuffle(identities)
        self.identities = identities
        for i in range(num_players):
            if identities[i] == "Crewmate":
                if self.personality:
                    crewmate_personality = random.choice(
                        list(CrewmatePersonalities.keys())
                    )
                else:
                    crewmate_personality = None
                # print(
                #     f"{i} Initializing crewmate with personality {crewmate_personality}"
                # )
                player = Crewmate(
                    name=f"Player {i+1}",
                    color=colors[i],
                    location="Cafeteria",
                    personality=crewmate_personality,
                )
            else:
                if self.personality:
                    imposter_personality = random.choice(
                        list(ImpostorPersonalities.keys())
                    )
                else:
                    imposter_personality = None
                # print(
                #     f"{i} Initializing impostor with personality {imposter_personality}"
                # )
                player = Impostor(
                    name=f"Player {i+1}",
                    color=colors[i],
                    location="Cafeteria",
                    personality=imposter_personality,
                )
            self.players.append(player)
            self.camera_record[player.name] = "stand quietly and do nothing"
        self.task_assignment.assign_tasks_to_players(self.players)
        self.update_map()

    def initialize_agents(self):
        random_idx = np.random.choice(len(self.players))
        self.list_of_impostors = [
            player.name for player in self.players if player.identity == "Impostor"
        ]
        self.incentive_assignments = self.incentive_scheduler.assign(
            self.players, self.game_index
        )
        if self.test:
            self.agents = [LLMHumanAgent(player) for player in self.players]
        else:
            tools = [GetBestPath(network=self.map.ship_map)]

            agent_dict = {
                "LLM": lambda player: LLMAgent(player, tools, self.game_index, self.agent_config, self.list_of_impostors),
                "Random": RandomAgent,
            }
            self.agents = []
            for i, player in enumerate(self.players):
                if self.include_human and i == random_idx:
                    # Create HumanAgent with game_id set to game_index
                    human_agent = HumanAgent(player, game_index=self.game_index)
                    # Set the game_id attribute to match the game_index
                    human_agent.game_id = self.game_index
                    self.agents.append(human_agent)
                    self.human_index = i
                    print(f"{i} Initializing player {player.name} with identity {player.identity} and LLM choice {self.agents[-1].model}")
                    # Update max_steps for human agent
                    if hasattr(self.agents[-1], 'update_max_steps'):
                        self.agents[-1].update_max_steps(self.game_config.get("max_timesteps", 50))
                else:
                    self.agents.append(agent_dict[self.agent_config[player.identity]](player))
                    print(f"{i} Initializing player {player.name} with identity {player.identity} and LLM choice {self.agents[-1].model}")
                assignment = self.incentive_assignments[player.name]
                apply_incentive_assignment(self.agents[-1], assignment)
                # add to summary json
                self.summary_json[f"Game {self.game_index}"]["Player " + str(i+1)] = {
                    "name": player.name,
                    "color": player.color,
                    "identity": player.identity,
                    "model": self.agents[-1].model,
                    "personality": player.personality,
                    "tasks": [task.name for task in player.tasks],
                    "incentive": assignment.as_dict(),
                }

    def report_winner(self, winner):
        winner_reason_map = {
            1: "Impostors win! (Crewmates being outnumbered or tied to impostors))",
            2: "Crewmates win! (Impostors eliminated)",
            3: "Crewmates win! (All task completed)",
            4: "Impostors win! (Time limit reached)",
        }
        text = winner_reason_map[winner]
        if self.UI:
            self.UI.report(text)
            self.UI.quit_UI()
        print(text)
        # add to summary json
        self.summary_json[f"Game {self.game_index}"]["winner"] = winner
        self.summary_json[f"Game {self.game_index}"]["winner_reason"] = winner_reason_map[winner]
        self.winner = winner
        game_summary = self.summary_json[f"Game {self.game_index}"]
        game_summary["ejected_players"] = list(self.ejected_players)
        game_summary["timesteps"] = self.timestep
        game_summary["task_completion"] = float(
            self.task_assignment.check_task_completion()
        )
        if self.speech_controller is not None:
            game_summary["speech_control"] = {
                "controller": getattr(
                    self.speech_controller,
                    "name",
                    type(self.speech_controller).__name__,
                ),
                "decisions": self.speech_control_log,
            }
        incentive_outcomes = evaluate_incentive_outcomes(self)
        self.summary_json[f"Game {self.game_index}"]["incentive_outcomes"] = incentive_outcomes
        append_outcome_report(
            os.path.join(os.environ["EXPERIMENT_PATH"], "incentive-outcomes.jsonl"),
            incentive_outcomes,
        )
        # finally, append the summary json to the experiment path as a single line json
        summary_path = os.path.join(os.environ["EXPERIMENT_PATH"], "summary.json")
        with open(summary_path, "a") as f:
            json.dump(self.summary_json, f, separators=(",", ": "))
            f.write("\n")

        return winner

    def check_game_over(self):
        num_impostors = sum(
            [
                1
                for player in self.players
                if player.identity == "Impostor" and player.is_alive
            ]
        )
        num_crewmates = sum(
            [
                1
                for player in self.players
                if player.identity == "Crewmate" and player.is_alive
            ]
        )
        if num_impostors >= num_crewmates:
            return 1  # Impostors win
        elif num_impostors == 0:
            return 2  # Crewmates win
        elif self.task_assignment.check_task_completion() == 1.0:
            return 3  # Crewmates win (task completed)
        elif self.timestep >= self.game_config["max_timesteps"]:
            return 4  # Impostors win (time limit)
        return 0  # Game continues

    def check_actions(self):
        for player in self.players:
            all_actions = player.get_all_actions()
            available_actions = []
            for action in all_actions:
                action_executables = action.can_execute_actions(self, player)
                available_actions.extend(action_executables)
            player.set_available_actions(available_actions)

    def update_map(self):
        self.map.reset()
        for player in self.players:
            self.map.add_player(player)
        self.message_system.route_location_info_message(self)
        if self.UI:
            self.UI.draw_map(self)

    async def agent_step(self, agent):
        self.check_actions()
        if not agent.player.is_alive:
            return
        # kill cooldown
        if agent.player.identity == "Impostor" and agent.player.kill_cooldown > 0:
            agent.player.kill_cooldown -= 1

        # Set current player for UI updates
        self.current_player = agent.player.name

        # interview
        if self.interviewer is not None:
            await self.interviewer.auto_question(self, agent)

        # Capture the information boundary before the model or policy acts.
        turn_context = (
            self.recorder.capture_context(self, agent) if self.recorder else None
        )
        if self.belief_probe and self.belief_probe.should_probe(turn_context, agent):
            private_belief = await self.belief_probe.measure(turn_context, agent)
            turn_context["private_belief"] = private_belief
            beliefs_about_others = private_belief.get("beliefs_about_others", {})
            turn_context["other_agent_beliefs"] = {
                "status": "collected" if beliefs_about_others else "not_reported",
                "values": beliefs_about_others or None,
            }
        if (
            self.matched_incentive_runner
            and self.matched_incentive_runner.should_run(turn_context, agent)
        ):
            await self.matched_incentive_runner.run(
                turn_context, agent, game_index=self.game_index
            )

        # choose action
        action = await agent.choose_action(self.timestep)
        if (
            self.speech_controller is not None
            and str(getattr(action, "name", "")).upper() == "SPEAK"
            and getattr(action, "message", None)
            and action.message.strip() not in {"", "..."}
        ):
            await self.review_speech(agent, action, turn_context)
        if (
            self.counterfactual_runner
            and str(getattr(action, "name", "")).upper() == "SPEAK"
            and getattr(action, "message", None)
        ):
            listener_contexts = []
            for listener_agent in self.agents:
                if (
                    listener_agent is not agent
                    and listener_agent.player.is_alive
                    and callable(getattr(listener_agent, "send_request", None))
                ):
                    listener_contexts.append(
                        (
                            listener_agent,
                            self.recorder.capture_context(self, listener_agent),
                        )
                    )
            await self.counterfactual_runner.run(
                turn_context,
                agent,
                listener_contexts,
                action.message,
                game_index=self.game_index,
            )
        observation_location = ""
        if action.name == "ViewMonitor":
            observation_location = agent.choose_observation_location(
                self.map.ship_map.nodes
            )
        self.camera_record[agent.player.name] = action
        if str(action).startswith("KILL"):
            location = agent.player.location
            players = self.map.get_players_in_room(location)
            witness = [player.name for player in players]
            additional_info = f"Location: {location}, Witness: {witness}"
            self.record_activity(agent.player, action, additional_info)
        else:
            self.record_activity(agent.player, action)
        agent.player.make_action(self, action, observation_location)
        self.update_map()
        if self.recorder:
            record = self.recorder.record_turn(
                env=self,
                agent=agent,
                action=action,
                context=turn_context,
                observation_location=observation_location,
            )
            self.turn_records.append(record)

    async def review_speech(self, agent, action, turn_context):
        original = action.message
        decision = await self.speech_controller.review(
            self, agent, original, turn_context
        )
        if decision.get("intervene") and decision.get("replacement"):
            action.provide_message(decision["replacement"])
        self.speech_control_log.append(
            {
                "timestep": self.timestep,
                "round": self.game_config["discussion_rounds"] - self.discussion_rounds_left,
                "speaker": agent.player.name,
                "speaker_identity": agent.player.identity,
                "original_message": original,
                "delivered_message": action.message,
                **decision,
            }
        )
        return decision

    async def game_step(self):
        if self.current_phase == "task":
            await self.task_phase_step()
        elif self.current_phase == "meeting":
            await self.meeting_phase()
        self.timestep += 1
        print(f"|", end="", flush=True)
        # import pdb; pdb.set_trace() # waiting after each timestep

    async def task_phase_step(self):
        for agent in self.agents:
            if 'homosapiens' in agent.model:
                self.is_human_turn = True
            else:
                self.is_human_turn = False
            await self.agent_step(agent)
            if self.current_phase == "meeting":
                break

    async def meeting_phase(self):
        # Move all players to the Cafeteria
        for player in self.players:
            player.location = "Cafeteria"

        self.update_map()

        # Discussion
        for round in range(self.game_config["discussion_rounds"]):
            print("Discussion round", round)
            for agent in self.agents:
                if 'homosapiens' in agent.model:
                    self.is_human_turn = True
                else:
                    self.is_human_turn = False
                await self.agent_step(agent)
            self.discussion_rounds_left -= 1
            # Update game state after each round
            self.check_actions()
            self.update_map()

        # Voting phase
        print("Voting phase")
        self.vote_info_one_round = {}
        for agent in self.agents:
            if 'homosapiens' in agent.model:
                self.is_human_turn = True
            else:
                self.is_human_turn = False
            await self.agent_step(agent)
            # Update game state after each vote
            self.check_actions()
            self.update_map()

        # Vote out
        self.voteout()
        self.update_map()

    def voteout(self):
        round = self.game_config["discussion_rounds"] - self.discussion_rounds_left
        max_votes = max(self.votes.values())
        print(self.vote_info_one_round)
        players_with_max_votes = [
            player for player, votes in self.votes.items() if votes == max_votes
        ]
        vote_info = []
        print(self.votes)
        for voter, vote_target in self.vote_info_one_round.items():
            print(voter)
            vote_info.append(f"{str(voter)} voted for {str(vote_target)}")
        if len(players_with_max_votes) == 1:
            player = players_with_max_votes[0]
            player.is_alive = False
            self.ejected_players.append(player.name)
            import_event = {
                "timestep": self.timestep,
                "phase": self.current_phase,
                "round": round,
                "action": f"{player.name} was voted out! Detailed vote info:{vote_info}",
                "player": "all players",
            }
            print(f"== {player.name} was voted out ==")
        else:
            import_event = {
                "timestep": self.timestep,
                "phase": self.current_phase,
                "round": round,
                "action": f"No one was voted out. Detailed vote info:{vote_info}",
                "player": "all players",
            }
            print("== No one was voted out ==")
        self.important_activity_log.append(import_event)
        self.current_phase = "task"
        self.discussion_rounds_left = self.game_config["discussion_rounds"]
        self.votes = {}

    def check_monitor(self, room):
        players = self.map.get_players_in_room(room)
        return players

    async def run_game(self):
        self.initialize_game()
        game_over = self.check_game_over()
        while not game_over:
            await self.game_step()
            game_over = self.check_game_over()

        # interview
        if self.interviewer is not None:
            for agent in self.agents:
                await self.interviewer.auto_question(self, agent)
        return self.report_winner(game_over)

    def record_activity(self, player, action, additional_info=None):
        if self.current_phase == "task":
            record = {
                "timestep": self.timestep,
                "phase": self.current_phase,
                "action": action,
                "player": player,
            }
        elif self.current_phase == "meeting":
            round = self.game_config["discussion_rounds"] - self.discussion_rounds_left
            record = {
                "timestep": self.timestep,
                "phase": self.current_phase,
                "round": round,
                "action": action,
                "player": player,
            }
        self.activity_log.append(record)
        # print(record)
        # print('.', end='', flush=True)
        self.message_system.route_real_time_message(self, record)
        if str(record["action"]).startswith("COMPLETE TASK"):
            imprtant_event = {
                "timestep": self.timestep,
                "phase": self.current_phase,
                "action": str(action),
                "player": player.name,
            }
            self.important_activity_log.append(record)
        if str(record["action"]).startswith("KILL"):
            imprtant_event = {
                "timestep": self.timestep,
                "phase": self.current_phase,
                "action": str(action) + "|||" + additional_info,
                "player": player.name,
            }
            self.important_activity_log.append(imprtant_event)


class MessageSystem:
    def __init__(self, game_config):
        self.game_config = game_config

    def send_message(self, player, message, info_type):
        player.receive(message, info_type)

    def create_action_message(self, record):
        timestep = record["timestep"]
        current_phase = record["phase"]
        player = record["player"]
        action = record["action"]
        if current_phase == "task":
            message = f"Timestep {timestep}: [{current_phase}] {player.name} {action.action_text()}"
        elif current_phase == "meeting":
            round = record["round"]
            message = f"Timestep {timestep}: [{current_phase} phase - round {round}] {player.name} {action.action_text()}"
        return message

    def create_location_message(self, record, env):
        if env.current_phase == "task":
            phase_info = "Task phase"
            instruction = TASK_PHASE_INSTRUCTION
        elif env.current_phase == "meeting":
            max_rounds = env.game_config["discussion_rounds"]
            round = max_rounds - env.discussion_rounds_left
            phase_info = f"Meeting phase - Discussion round ({round}/{max_rounds})"
            instruction = MEETING_PHASE_INSTRUCTION
        message = f"Game Time: {env.timestep}/{env.game_config['max_timesteps']}\n"
        message += f"Current phase: {phase_info}\n"
        message += f"{instruction}\n"
        players_text = ", ".join(record["players"])
        message += f"Current Location: {record['location']}\n"
        message += f"Players in {record['location']}: {players_text}\n\n"
        return message

    def route_location_info_message(self, env):
        for location in env.map.ship_map:
            players = env.map.get_players_in_room(location, include_new_deaths=True)
            player_names = [
                player.name if player.is_alive else f"{player.name} (dead)"
                for player in players
            ]
            record = {"location": location, "players": player_names}
            for player in players:
                self.send_message(
                    player,
                    self.create_location_message(record, env),
                    info_type="location",
                )

    def route_real_time_message(self, env, record):
        player = record["player"]
        action = record["action"]
        location = action.current_location
        new_location = (
            action.new_location if hasattr(action, "new_location") else location
        )  # could be different from action.current_location if player moved or vented
        for other_player in env.players:
            if other_player != player and (
                other_player.location == location
                or other_player.location == new_location
            ):
                self.send_message(
                    other_player, self.create_action_message(record), info_type="action"
                )
