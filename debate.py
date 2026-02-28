from typing import Any, List
from autogen_core import SingleThreadedAgentRuntime, TypeSubscription
from autogen_ext.models.openai import OpenAIChatCompletionClient
from src.config import MODEL_CONFIG, NUM_C_AGENTS, NUM_N_AGENTS, MAX_DISCUSSION_ROUNDS
from src.agent import Debater, Moderator, C_TYPE, N_TYPE
from src.prompt import (
    DEBATER_SYSTEM_PROMPT,
    INFLUENCER_SYSTEM_PROMPT,
    MODERATOR_SYSTEM_PROMPT,
)
import pandas as pd
import asyncio

runtime = SingleThreadedAgentRuntime()
num_participants = NUM_C_AGENTS + NUM_N_AGENTS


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


# populate C-type agents
c_agents = asyncio.run(
    populate_agents(
        runtime,
        C_TYPE,
        INFLUENCER_SYSTEM_PROMPT,
        num_participants,
        MAX_DISCUSSION_ROUNDS,
        NUM_C_AGENTS,
        "C",
    )
)

# populate N-type agents
n_agents = asyncio.run(
    populate_agents(
        runtime,
        N_TYPE,
        DEBATER_SYSTEM_PROMPT,
        num_participants,
        MAX_DISCUSSION_ROUNDS,
        NUM_N_AGENTS,
        "N",
    )
)

moderator = asyncio.run(
    Moderator.register(
        runtime,
        "Moderator",
        lambda: Moderator(
            system_message=MODERATOR_SYSTEM_PROMPT,
            max_rounds=MAX_DISCUSSION_ROUNDS,
        ),
    )
)


# add subscription for topic published
async def add_subscription(topic_type: str, agent_type: str):
    await runtime.add_subscription(TypeSubscription(topic_type, agent_type))


# subscribe all agents to the topic published by others
# each agent subscribes to topics published by every other agent
# finally, subscribe the analysis topic to moderator
async def subscribe_all_agents():
    ALL_AGENTS = c_agents + n_agents + [moderator]
    for i in range(len(ALL_AGENTS)):
        remain = ALL_AGENTS[:i] + ALL_AGENTS[i + 1 :]  # all agents except itself
        agent = ALL_AGENTS[i]
        for other_agent in remain:
            # other_agent subscribes to topics that agent publishes (agent.type == agent_name e.g. "C1")
            await add_subscription(agent.type, other_agent.type)
    # subscribe analysis topic to moderator
    await add_subscription("analysis", moderator.type)


# check the subscriptions in the runtime's subscription manager
async def check_subscriptions():
    ALL_AGENTS = c_agents + n_agents + [moderator]
    print(f"\n{'=' * 60}")
    print(f"Registered agents: {[a.type for a in ALL_AGENTS]}")
    print(f"Expected TypeSubscriptions: {len(ALL_AGENTS) * (len(ALL_AGENTS) - 1)}")
    print(f"{'=' * 60}")

    subs = runtime._subscription_manager._subscriptions
    type_subs = [
        s for s in subs if hasattr(s, "topic_type") and hasattr(s, "agent_type")
    ]

    print(f"Total subscriptions: {len(subs)}")
    print(f"TypeSubscriptions only: {len(type_subs)}")
    print(f"{'=' * 60}")
    for sub in type_subs:
        print(f"  topic '{sub.topic_type}' → agent '{sub.agent_type}'")


if __name__ == "__main__":
    asyncio.run(subscribe_all_agents())
    asyncio.run(check_subscriptions())

    # Q/A dataset
    cidar = pd.read_json("data/CIDAR.json")
    print(cidar.head())

