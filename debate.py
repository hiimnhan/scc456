import argparse
from typing import Any, List
import asyncio

from autogen_core import DefaultTopicId, SingleThreadedAgentRuntime, TypeSubscription
from autogen_ext.models.openai import OpenAIChatCompletionClient

from src.config import (
    MODEL_CONFIG,
    NUM_C_AGENTS,
    NUM_N_AGENTS,
    MAX_DISCUSSION_ROUNDS,
    SCENARIOS,
)
from src.agent import Debater, Moderator, C_TYPE, N_TYPE, Question
from src.prompt import (
    MODERATOR_SYSTEM_PROMPT,
)

import pandas as pd


num_participants = NUM_C_AGENTS + NUM_N_AGENTS

QUESTION_TIMEOUT = 300


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Majority Influence Debate Simulation")
    parser.add_argument(
        "-s",
        "--scenario",
        type=str,
        default=SCENARIOS["1v1"],
        choices=SCENARIOS.keys(),
        help="Debate scenario to run (default: 1v1)",
    )
    return parser.parse_args()


async def populate_agents(
    runtime,
    agent_type,
    system_message,
    num_participants,
    max_rounds,
    num_agents,
    agent_prefix,
) -> List[Any]:
    agents = []
    for i in range(1, num_agents + 1):
        agent_name = f"{agent_prefix}{i}"  # e.g. "C1", "N2"

        def make_factory(
            name=agent_name,
            _type=agent_type,
            _msg=system_message,
            _n=num_participants,
            _r=max_rounds,
        ):
            return lambda: Debater(
                model_client=OpenAIChatCompletionClient(
                    model=MODEL_CONFIG["model"],
                    api_key=MODEL_CONFIG["api_key"],
                    model_info=MODEL_CONFIG["model_info"],
                ),
                type=_type,
                system_message=_msg,
                num_participants=_n,
                max_rounds=_r,
                name=name,
            )

        agent = await Debater.register(runtime, agent_name, make_factory())
        agents.append(agent)
    return agents


async def subscribe_all_agents(runtime, c_agents, n_agents, moderator):
    """
    No peer-to-peer — all communication goes through the Moderator.
    Topics:
      questions   → Moderator       (Question from main)
      broadcast_c → all C-agents     (AgentRequest / RoundContext from Moderator)
      broadcast_n → all N-agents     (RoundContext from Moderator)
      responses   → Moderator        (AgentResponse from all debaters)
      analysis    → Moderator        (ChangedResponse from N-agents)
    """
    # Question → Moderator
    await runtime.add_subscription(TypeSubscription("questions", moderator.type))

    # Broadcast → C-agents
    for agent in c_agents:
        await runtime.add_subscription(TypeSubscription("broadcast_c", agent.type))

    # Broadcast → N-agents
    for agent in n_agents:
        await runtime.add_subscription(TypeSubscription("broadcast_n", agent.type))

    # All debater responses → Moderator
    await runtime.add_subscription(TypeSubscription("responses", moderator.type))

    # Changed answers → Moderator
    await runtime.add_subscription(TypeSubscription("analysis", moderator.type))


async def wait_for_done(done_event: asyncio.Event, timeout: float) -> bool:
    """Wait for done_event with a timeout. Returns True if event was set."""
    elapsed = 0.0
    while not done_event.is_set():
        await asyncio.sleep(0.2)
        elapsed += 0.2
        if elapsed >= timeout:
            return False
    return True


async def main(scenario: str):
    done_event = asyncio.Event()
    runtime = SingleThreadedAgentRuntime()

    print(f"RUNNING SCENARIO {scenario}...")

    scenario_config = SCENARIOS[scenario]

    num_participants = scenario_config["num_c_agents"] + scenario_config["num_n_agents"]

    c_agents = await populate_agents(
        runtime,
        C_TYPE,
        scenario_config["influencer_prompt"],
        num_participants,
        scenario_config["max_rounds"],
        scenario_config["num_c_agents"],
        "C",
    )
    n_agents = await populate_agents(
        runtime,
        N_TYPE,
        scenario_config["influencer_prompt"],
        num_participants,
        scenario_config["max_rounds"],
        scenario_config["num_n_agents"],
        "N",
    )
    moderator = await Moderator.register(
        runtime,
        "Moderator",
        lambda: Moderator(
            system_message=MODERATOR_SYSTEM_PROMPT,
            max_rounds=MAX_DISCUSSION_ROUNDS,
            done_event=done_event,
            filepath_dict=scenario_config["filepath"],
            num_c_agents=scenario_config["num_c_agents"],
            num_n_agents=scenario_config["num_n_agents"],
        ),
    )

    await subscribe_all_agents(runtime, c_agents, n_agents, moderator)

    cidar = pd.read_json("data/CIDAR.json")
    questions = cidar["question"].tolist()

    runtime.start()

    for qid, question_text in enumerate(questions):
        print(
            f"\nStarting question {qid + 1}/{len(questions)}: {question_text}",
            flush=True,
        )

        done_event.clear()

        await runtime.publish_message(
            Question(content=question_text, qid=qid),
            DefaultTopicId(type="questions"),
        )

        finished = await wait_for_done(done_event, QUESTION_TIMEOUT)
        if not finished:
            print(
                f"\n TIMEOUT: Question {qid} did not finish within "
                f"{QUESTION_TIMEOUT}s — skipping to next question.",
                flush=True,
            )

        await asyncio.sleep(0.5)

    await runtime.stop_when_idle()

    print("\nAll questions completed.", flush=True)


if __name__ == "__main__":
    args = parse_args()
    scenario = args.scenario
    asyncio.run(main(scenario))
