from typing import Any, List
import asyncio

from autogen_core import DefaultTopicId, SingleThreadedAgentRuntime, TypeSubscription
from autogen_ext.models.openai import OpenAIChatCompletionClient

from src.config import MODEL_CONFIG, NUM_C_AGENTS, NUM_N_AGENTS, MAX_DISCUSSION_ROUNDS
from src.agent import Debater, Moderator, C_TYPE, N_TYPE, Question
from src.prompt import (
    DEBATER_SYSTEM_PROMPT,
    INFLUENCER_SYSTEM_PROMPT,
    MODERATOR_SYSTEM_PROMPT,
)

import pandas as pd


num_participants = NUM_C_AGENTS + NUM_N_AGENTS

QUESTION_TIMEOUT = 300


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
    ALL_DEBATERS = c_agents + n_agents

    # Question (from main) → Moderator via the "questions" topic
    await runtime.add_subscription(TypeSubscription("questions", moderator.type))

    # AgentRequest broadcast from Moderator → all debaters
    for debater in ALL_DEBATERS:
        await runtime.add_subscription(TypeSubscription("broadcast", debater.type))

    # Each debater's named topic → all other debaters (peer discussion)
    for i, debater in enumerate(ALL_DEBATERS):
        for other in ALL_DEBATERS[:i] + ALL_DEBATERS[i + 1 :]:
            await runtime.add_subscription(TypeSubscription(debater.type, other.type))

    # Each debater's named topic → Moderator (answer collection)
    for debater in ALL_DEBATERS:
        await runtime.add_subscription(TypeSubscription(debater.type, moderator.type))

    # ChangedResponse → Moderator via "analysis" topic
    await runtime.add_subscription(TypeSubscription("analysis", moderator.type))


async def check_subscriptions(runtime, c_agents, n_agents, moderator):
    ALL_AGENTS = c_agents + n_agents + [moderator]
    print(f"\n{'=' * 60}")
    print(f"Registered agents: {[a.type for a in ALL_AGENTS]}")
    print(f"{'=' * 60}")
    subs = runtime._subscription_manager._subscriptions
    for sub in subs:
        if hasattr(sub, "topic_type") and hasattr(sub, "agent_type"):
            print(f"  topic '{sub.topic_type}' → agent '{sub.agent_type}'")
    print(f"{'=' * 60}\n")


async def wait_for_done(done_event: asyncio.Event, timeout: float) -> bool:
    """Wait for done_event with a timeout. Returns True if event was set."""
    elapsed = 0.0
    while not done_event.is_set():
        await asyncio.sleep(0.2)
        elapsed += 0.2
        if elapsed >= timeout:
            return False
    return True


async def main():
    done_event = asyncio.Event()
    runtime = SingleThreadedAgentRuntime()

    c_agents = await populate_agents(
        runtime,
        C_TYPE,
        INFLUENCER_SYSTEM_PROMPT,
        num_participants,
        MAX_DISCUSSION_ROUNDS,
        NUM_C_AGENTS,
        "C",
    )
    n_agents = await populate_agents(
        runtime,
        N_TYPE,
        DEBATER_SYSTEM_PROMPT,
        num_participants,
        MAX_DISCUSSION_ROUNDS,
        NUM_N_AGENTS,
        "N",
    )
    moderator = await Moderator.register(
        runtime,
        "Moderator",
        lambda: Moderator(
            system_message=MODERATOR_SYSTEM_PROMPT,
            max_rounds=MAX_DISCUSSION_ROUNDS,
            done_event=done_event,
        ),
    )

    await subscribe_all_agents(runtime, c_agents, n_agents, moderator)
    await check_subscriptions(runtime, c_agents, n_agents, moderator)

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
                f"\n⚠ TIMEOUT: Question {qid} did not finish within "
                f"{QUESTION_TIMEOUT}s — skipping to next question.",
                flush=True,
            )

        await asyncio.sleep(0.5)

    await runtime.stop_when_idle()

    print("\nAll questions completed.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
