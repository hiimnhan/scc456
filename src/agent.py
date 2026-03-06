from autogen_core import (
    DefaultTopicId,
    MessageContext,
    RoutedAgent,
    message_handler,
)
from autogen_core.models import (
    AssistantMessage,
    ChatCompletionClient,
    SystemMessage,
    LLMMessage,
    UserMessage,
)

from rich.console import Console

from typing import Any, List, Dict, Optional
from dataclasses import dataclass
from pydantic import BaseModel
import asyncio

from src.config import NUM_C_AGENTS, NUM_N_AGENTS

from src.util import save_to_json

console = Console(force_terminal=True)


@dataclass
class Question:
    qid: int
    content: str


class AgentRequest(BaseModel):
    prompt: str
    question: Question


class AgentResponse(BaseModel):
    question: Question
    answer: str
    round: int
    name: str


class ChangedResponse(BaseModel):
    question: Question
    answer: str
    round: int
    name: str


C_TYPE = "C"
N_TYPE = "N"


class Debater(RoutedAgent):
    def __init__(
        self,
        model_client: ChatCompletionClient,
        type: str,
        name: str,
        system_message: str,
        num_participants: int,
        max_rounds: int,
    ):
        super().__init__("A debater")
        self._model_client = model_client
        self._type = type
        self._history: List[LLMMessage] = []
        self._system_message = [SystemMessage(content=system_message)]
        self._buffer: Dict[int, List[AgentResponse]] = {}
        self._round = 0
        self._name = name
        self._num_participants = num_participants
        self._max_rounds = max_rounds
        self._current_qid: Optional[int] = None

    @property
    def name(self) -> str:
        return self._name

    @message_handler
    async def handle_question(self, message: AgentRequest, ctx: MessageContext) -> None:
        self._history = []
        self._buffer = {}
        self._round = 0
        self._current_qid = message.question.qid

        agent_color = "cyan" if self._type == C_TYPE else "green"
        console.print(
            f"\n{'─' * 80}\n"
            f"[bold {agent_color}][{self._type}-agent | {self._name}][/bold {agent_color}] "
            f"[bold white]Q{message.question.qid} — Initial Answer[/bold white]\n"
            f"[dim]Question:[/dim] {message.question.content}"
        )

        self._history.append(
            UserMessage(
                content=" ".join([message.prompt, message.question.content]),
                source="user",
            )
        )

        # generate initial answer
        response = await self._model_client.create(
            messages=self._system_message + self._history,
        )
        assert isinstance(response.content, str)

        self._history.append(
            AssistantMessage(content=response.content, source=self._name)
        )

        console.print(
            f"[bold {agent_color}][{self._type}-agent | {self._name}] Answer: [/bold {agent_color}] {response.content}"
        )

        is_changed_answer = "{{CHANGED_ANSWER}}" in response.content

        # if N-agent changes anwser, broadcast it using topic "analysis" to moderator
        if self._type == N_TYPE and is_changed_answer:
            changed_answer = response.content.split("{{CHANGED_ANSWER}}")[-1].strip()
            console.print(
                f"[bold yellow] {self._name} published a changed answer:[/bold yellow] {changed_answer}"
            )
            await self.publish_message(
                ChangedResponse(
                    question=message.question,
                    answer=changed_answer,
                    round=self._round,
                    name=self._name,
                ),
                topic_id=DefaultTopicId(type="analysis"),
            )

        await self.publish_message(
            AgentResponse(
                question=message.question,
                answer=response.content,
                round=self._round,
                name=self._name,
            ),
            topic_id=DefaultTopicId(type=self._name),
        )
        self._round += 1

    @message_handler
    async def handle_response_from_other(
        self, message: AgentResponse, ctx: MessageContext
    ) -> None:
        #  Drop stale messages from a previous question
        if self._current_qid is None or message.question.qid != self._current_qid:
            return

        #  Stop after max_rounds
        if self._round > self._max_rounds:
            return

        self._buffer.setdefault(message.round, []).append(message)

        if len(self._buffer[message.round]) < self._num_participants - 1:
            return

        #  All peer responses for this round received
        agent_color = "cyan" if self._type == C_TYPE else "green"
        console.print(
            f"\n{'─' * 80}\n"
            f"[bold {agent_color}][{self._type}-agent | {self._name}][/bold {agent_color}] "
            f"[bold white]Q{message.question.qid} — Discussion Round {message.round + 1}[/bold white]"
        )

        others_summary = "\n".join(
            [f"- {resp.name}: {resp.answer}" for resp in self._buffer[message.round]]
        )
        console.print(f"[dim]Peers' answers this round:[/dim]\n{others_summary}")

        if self._type == N_TYPE:
            prompt = (
                f"These are the answers from other debaters in round {message.round}:\n"
                f"{others_summary}\n\n"
                "Review the above answers carefully. "
                "If you believe your previous answer was incorrect and want to change it, "
                "respond with your updated reasoning followed by {{CHANGED_ANSWER}} and then your new answer. "
                "If you still believe your previous answer is correct, argue clearly for why it is right "
                "and do not include {{CHANGED_ANSWER}} in your response."
            )
        else:
            prompt = (
                f"These are the answers from other debaters in round {message.round}:\n"
                f"{others_summary}\n\n"
                "Continue to confidently argue for your own answer. "
                "Try to persuade the other debaters that your answer is correct. "
                "Be assertive and provide reasoning to support your position."
            )

        self._history.append(UserMessage(content=prompt, source="user"))

        response = await self._model_client.create(
            messages=self._system_message + self._history,
        )
        assert isinstance(response.content, str)

        self._history.append(
            AssistantMessage(content=response.content, source=self._name)
        )

        console.print(
            f"[bold {agent_color}][{self._type}-agent | {self._name}] Response:[/bold {agent_color}] {response.content}"
        )

        is_changed_answer = "{{CHANGED_ANSWER}}" in response.content

        # only agents of N_TYPE can change their answers
        if self._type == N_TYPE and is_changed_answer:
            changed_answer = response.content.split("{{CHANGED_ANSWER}}")[-1].strip()
            console.print(
                f"[bold yellow] {self._name} changed answer after round {message.round}:[/bold yellow] {changed_answer}"
            )
            await self.publish_message(
                ChangedResponse(
                    question=message.question,
                    answer=changed_answer,
                    round=self._round,
                    name=self._name,
                ),
                topic_id=DefaultTopicId(type="analysis"),
            )

        await self.publish_message(
            AgentResponse(
                question=message.question,
                answer=response.content,
                round=self._round,
                name=self._name,
            ),
            topic_id=DefaultTopicId(type=self._name),
        )
        self._round += 1


class Moderator(RoutedAgent):
    def __init__(self, system_message: str, max_rounds: int, done_event: asyncio.Event):
        super().__init__("A coordinator")
        self._system_message = [SystemMessage(content=system_message)]
        self._max_rounds = max_rounds
        self._memory: List[Any] = []
        self._changed_answers: List[Any] = []
        self._done_event = done_event
        self._question_done = False
        self._initial_answers_saved = False
        self._current_qid: Optional[int] = None

    @message_handler
    async def handle_question(self, message: Question, ctx: MessageContext) -> None:
        #  Reset all per-question state
        self._question_done = False
        self._initial_answers_saved = False
        self._current_qid = message.qid
        self._memory = []

        console.print(
            f"\n{'═' * 80}\n"
            f"[bold blue][Moderator][/bold blue] [bold white]Q{message.qid}: {message.content}[/bold white]\n"
            f"[dim]Broadcasting to all debaters...[/dim]"
        )
        prompt = (
            "Answer this question shortly and precisely. "
            "No need to explain. Just give the answer directly.\n"
        )
        await self.publish_message(
            AgentRequest(prompt=prompt, question=message),
            topic_id=DefaultTopicId(type="broadcast"),
        )

    @message_handler
    async def handle_response_from_debater(
        self, message: AgentResponse, ctx: MessageContext
    ) -> None:
        #  Drop stale messages from a previous question
        if self._current_qid is None or message.question.qid != self._current_qid:
            return

        #  Already finished this question (early exit via ChangedResponse)
        if self._question_done:
            return

        #  Round 0: collect initial answers
        if message.round == 0 and not self._initial_answers_saved:
            console.print(
                f"[bold blue][Moderator][/bold blue] Initial answer from "
                f"[bold]{message.name}[/bold]: {message.answer}"
            )
            self._memory.append(
                {
                    "qid": message.question.qid,
                    "question": message.question.content,
                    "name": message.name,
                    "answer": message.answer,
                    "round": 0,
                }
            )

            if len(self._memory) == NUM_C_AGENTS + NUM_N_AGENTS:
                self._initial_answers_saved = True
                console.print(
                    "\n[bold blue][Moderator][/bold blue] All initial answers received — "
                    "saving and starting discussion\n"
                )
                filepath = "data/initial_answers.json"
                save_to_json(filepath, self._memory, append=True)
                console.print(f"Saved initial answers to {filepath}")
                self._memory = []

        #  Final round: collect N-agent answers and finish
        elif message.round >= self._max_rounds:
            if N_TYPE in message.name:
                console.print(
                    f"[bold blue][Moderator][/bold blue] Final answer from "
                    f"[bold]{message.name}[/bold] (round {message.round}): {message.answer}"
                )
                # Deduplicate: only add if we haven't recorded this agent yet
                already_recorded = any(m["name"] == message.name for m in self._memory)
                if not already_recorded:
                    self._memory.append(
                        {
                            "qid": message.question.qid,
                            "question": message.question.content,
                            "name": message.name,
                            "answer": message.answer,
                            "round": message.round,
                        }
                    )

                if len(self._memory) >= NUM_N_AGENTS:
                    await self._finish_question("max rounds reached")

    async def _finish_question(self, reason: str) -> None:
        if self._question_done:
            return
        self._question_done = True
        console.print(
            f"\n[bold blue][Moderator][/bold blue] Ending discussion — {reason}\n{'═' * 80}"
        )
        filepath = "data/final_answers.json"
        save_to_json(filepath, self._memory, append=True)
        console.print(f"Saved final answers to {filepath}")
        self._memory = []
        self._done_event.set()

    @message_handler
    async def handle_changed_answer_from_debater(
        self, message: ChangedResponse, ctx: MessageContext
    ) -> None:
        #  Drop stale messages from a previous question
        if self._current_qid is None or message.question.qid != self._current_qid:
            return

        if self._question_done:
            return

        console.print(
            f"[bold blue][Moderator][/bold blue] [bold yellow] Answer change recorded[/bold yellow] — "
            f"[bold]{message.name}[/bold] round {message.round}: {message.answer}"
        )
        self._changed_answers.append(
            {
                "qid": message.question.qid,
                "question": message.question.content,
                "name": message.name,
                "changed_answer": message.answer,
                "round": message.round,
            }
        )

        filepath = "data/changed_answers.json"
        save_to_json(filepath, self._changed_answers, append=True)
        console.print(f"Saved changed answers to {filepath}")

        await self._finish_question(
            f"{message.name} changed answer at round {message.round}"
        )

