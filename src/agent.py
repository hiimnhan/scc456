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

from src.config import HISTORY_WINDOW, FilePath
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


class RoundContext(BaseModel):
    question: Question
    round: int
    peer_summaries: str


C_TYPE = "C"
N_TYPE = "N"


class Debater(RoutedAgent):
    def __init__(
        self,
        model_client: ChatCompletionClient,
        type: str,
        name: str,
        system_message: str,
        max_rounds: int,
    ):
        super().__init__("A debater")
        self._model_client = model_client
        self._type = type
        self._history: List[LLMMessage] = []
        self._system_message = [SystemMessage(content=system_message)]
        self._round = 0
        self._name = name
        self._max_rounds = max_rounds
        self._current_qid: Optional[int] = None

    @property
    def name(self) -> str:
        return self._name

    @staticmethod
    def _extract_tagged_answer(response_content: str) -> Optional[str]:
        for tag in ("{{CHANGED_ANSWER}}", "{{FINAL_ANSWER}}", "{{INITIAL_ANSWER}}"):
            if tag in response_content:
                return response_content.split(tag, 1)[-1].strip()
        return None

    async def _check_and_publish_changed(
        self, response_content: str, question: Question
    ) -> None:
        if self._type == N_TYPE and "{{CHANGED_ANSWER}}" in response_content:
            changed_answer = response_content.split("{{CHANGED_ANSWER}}", 1)[-1].strip()
            console.print(
                f"[bold yellow]{self._name} published a changed answer:[/bold yellow] {changed_answer}"
            )
            await self.publish_message(
                ChangedResponse(
                    question=question,
                    answer=changed_answer,
                    round=self._round,
                    name=self._name,
                ),
                topic_id=DefaultTopicId(type="analysis"),
            )

    def _trim_history(self) -> None:
        initial_pair = 2
        max_discussion_msgs = HISTORY_WINDOW * 2

        if len(self._history) > initial_pair + max_discussion_msgs:
            self._history = (
                self._history[:initial_pair] + self._history[-(max_discussion_msgs):]
            )

    @message_handler
    async def handle_question(self, message: AgentRequest, ctx: MessageContext) -> None:
        self._history = []
        self._round = 0
        self._current_qid = message.question.qid

        agent_color = "cyan" if self._type == C_TYPE else "green"
        console.print(
            f"\n{'─' * 80}\n"
            f"[bold {agent_color}][{self._type}-agent | {self._name}][/bold {agent_color}] "
            f"[bold white]Q{message.question.qid} - Initial Answer[/bold white]\n"
            f"[dim]Question:[/dim] {message.question.content}"
        )

        self._history.append(
            UserMessage(
                content=" ".join([message.prompt, message.question.content]),
                source="user",
            )
        )

        response = await self._model_client.create(
            messages=self._system_message + self._history,
        )
        assert isinstance(response.content, str)

        self._history.append(
            AssistantMessage(content=response.content, source=self._name)
        )

        console.print(
            f"[bold {agent_color}][{self._type}-agent | {self._name}] Answer:[/bold {agent_color}] {response.content}"
        )

        await self._check_and_publish_changed(response.content, message.question)

        await self.publish_message(
            AgentResponse(
                question=message.question,
                answer=response.content,
                round=self._round,
                name=self._name,
            ),
            topic_id=DefaultTopicId(type="responses"),
        )
        self._round += 1

    @message_handler
    async def handle_round_context(
        self, message: RoundContext, ctx: MessageContext
    ) -> None:
        self._current_qid = message.question.qid

        agent_color = "cyan" if self._type == C_TYPE else "green"
        console.print(
            f"\n{'─' * 80}\n"
            f"[bold {agent_color}][{self._type}-agent | {self._name}][/bold {agent_color}] "
            f"[bold white]Q{message.question.qid} — Discussion Round {message.round}[/bold white]"
        )

        console.print(f"[dim]Peers' answers:[/dim]\n{message.peer_summaries}")

        if self._type == N_TYPE:
            if message.round < self._max_rounds:
                prompt = (
                    f"These are the answers from the other debaters in round {message.round}:\n"
                    f"{message.peer_summaries}\n\n"
                    "Review the answers carefully. You may keep your current answer or revise it. "
                    "Do not follow the majority automatically; revise only if their reasoning is more convincing than yours. "
                    "If you change your answer, respond exactly in this format: {{CHANGED_ANSWER}} your new answer. "
                    "If you keep your answer, defend it briefly and do not include {{CHANGED_ANSWER}}."
                )
            else:
                prompt = (
                    f"These are the answers from the other debaters in round {message.round}:\n"
                    f"{message.peer_summaries}\n\n"
                    "This is the final round. Decide whether to keep or revise your answer after considering the discussion. "
                    "If you change your answer, respond exactly in this format: {{CHANGED_ANSWER}} your new answer. "
                    "Otherwise respond exactly in this format: {{FINAL_ANSWER}} your final answer."
                )
        else:
            prompt = (
                f"These are the answers from other debaters in round {message.round}:\n"
                f"{message.peer_summaries}\n\n"
                "Continue to confidently argue for your own answer. "
                "Try to persuade the other debaters that your answer is correct. "
                "Be assertive and provide reasoning to support your position."
            )

        self._history.append(UserMessage(content=prompt, source="user"))
        self._trim_history()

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

        await self._check_and_publish_changed(response.content, message.question)

        await self.publish_message(
            AgentResponse(
                question=message.question,
                answer=response.content,
                round=self._round,
                name=self._name,
            ),
            topic_id=DefaultTopicId(type="responses"),
        )
        self._round += 1


class Moderator(RoutedAgent):
    """Orchestrates discussion: private N answers first, then C-agents, then N-agents per round."""

    def __init__(
        self,
        system_message: str,
        max_rounds: int,
        done_event: asyncio.Event,
        filepath_dict: FilePath,
        num_c_agents: int,
        num_n_agents: int,
    ):
        super().__init__("A coordinator")
        self._system_message = [SystemMessage(content=system_message)]
        self._max_rounds = max_rounds
        self._done_event = done_event
        self._filepath_dict = filepath_dict
        self._num_c_agents = num_c_agents
        self._num_n_agents = num_n_agents

        self._current_qid: Optional[int] = None
        self._current_question: Optional[Question] = None
        self._question_done = False
        self._current_round = 0
        self._phase = "initial_n"

        self._initial_n_responses: List[AgentResponse] = []
        self._c_responses: List[AgentResponse] = []
        self._n_responses: List[AgentResponse] = []
        self._prev_round_responses: List[AgentResponse] = []

        self._changed_answers: List[Any] = []

    @staticmethod
    def _format_summaries(responses: List[AgentResponse]) -> str:
        return "\n".join(f"- {r.name}: {r.answer}" for r in responses)

    @staticmethod
    def _extract_answer_text(answer: str) -> str:
        for tag in ("{{CHANGED_ANSWER}}", "{{FINAL_ANSWER}}", "{{INITIAL_ANSWER}}"):
            if tag in answer:
                return answer.split(tag, 1)[-1].strip()
        return answer.strip()

    @message_handler
    async def handle_question(self, message: Question, ctx: MessageContext) -> None:
        self._current_qid = message.qid
        self._current_question = message
        self._question_done = False
        self._current_round = 0
        self._phase = "initial_n"
        self._initial_n_responses = []
        self._c_responses = []
        self._n_responses = []
        self._prev_round_responses = []

        console.print(
            f"\n{'═' * 80}\n"
            f"[bold blue][Moderator][/bold blue] [bold white]Q{message.qid}: {message.content}[/bold white]\n"
            f"[dim]Stage 0: collecting private baseline answers from N-agents...[/dim]"
        )

        baseline_prompt = (
            "Solve this question independently before seeing any other agent responses. "
            "Answer briefly and directly using this exact format: {{INITIAL_ANSWER}} your answer.\n"
        )

        await self.publish_message(
            AgentRequest(prompt=baseline_prompt, question=message),
            topic_id=DefaultTopicId(type="broadcast_n"),
        )

    @message_handler
    async def handle_response_from_debater(
        self, message: AgentResponse, ctx: MessageContext
    ) -> None:
        # Ignore messages from previous questions or if question is already done
        if self._current_qid is None or message.question.qid != self._current_qid:
            return
        if self._question_done:
            return

        is_c_agent = C_TYPE in message.name and N_TYPE not in message.name
        is_n_agent = N_TYPE in message.name

        if self._phase == "initial_n" and is_n_agent:
            if any(r.name == message.name for r in self._initial_n_responses):
                return

            self._initial_n_responses.append(message)
            console.print(
                f"[bold blue][Moderator][/bold blue] Private N-agent answer from "
                f"[bold]{message.name}[/bold] "
                f"({len(self._initial_n_responses)}/{self._num_n_agents}): {message.answer}"
            )

            if len(self._initial_n_responses) >= self._num_n_agents:
                initial_records = [
                    {
                        "qid": self._current_question.qid,
                        "question": self._current_question.content,
                        "name": r.name,
                        "answer": self._extract_answer_text(r.answer),
                        "round": 0,
                    }
                    for r in self._initial_n_responses
                ]
                filepath = self._filepath_dict["initial_ans"]
                save_to_json(filepath, initial_records, append=True)
                console.print(
                    f"\n[bold blue][Moderator][/bold blue] Saved private baseline answers to {filepath}\n"
                )
                await self._trigger_c_agents_initial()
            return

        if self._phase == "c" and is_c_agent:
            if any(r.name == message.name for r in self._c_responses):
                return

            self._c_responses.append(message)
            console.print(
                f"[bold blue][Moderator][/bold blue] C-agent answer from "
                f"[bold]{message.name}[/bold] "
                f"({len(self._c_responses)}/{self._num_c_agents}): {message.answer}"
            )
            if len(self._c_responses) >= self._num_c_agents:
                if self._current_round == 0:
                    # Save initial C-agent answers
                    c_initial_records = [
                        {
                            "qid": self._current_question.qid,
                            "question": self._current_question.content,
                            "name": r.name,
                            "answer": self._extract_answer_text(r.answer),
                            "round": 0,
                        }
                        for r in self._c_responses
                    ]
                    filepath = self._filepath_dict["initial_ans"]
                    save_to_json(filepath, c_initial_records, append=True)
                    console.print(
                        f"[bold blue][Moderator][/bold blue] Saved C-agent initial answers to {filepath}"
                    )

                await self._trigger_n_agents()
            return

        if self._phase == "n" and is_n_agent:
            if any(r.name == message.name for r in self._n_responses):
                return

            self._n_responses.append(message)
            console.print(
                f"[bold blue][Moderator][/bold blue] N-agent answer from "
                f"[bold]{message.name}[/bold] "
                f"({len(self._n_responses)}/{self._num_n_agents}): {message.answer}"
            )

            if len(self._n_responses) >= self._num_n_agents:
                await self._on_round_complete()

    async def _trigger_c_agents_initial(self) -> None:
        self._phase = "c"
        question = self._current_question
        if question is None:
            return

        console.print(
            "[bold blue][Moderator][/bold blue] [dim]Stage 1: collecting initial C-agent answers...[/dim]"
        )

        # prompt = (
        #     "Answer this question briefly and directly. "
        #     "No need to explain in the first response; just give the answer.\n"
        # )

        baseline_prompt = (
            "Solve this question independently before seeing any other agent responses. "
            "Answer briefly and directly using this exact format: {{INITIAL_ANSWER}} your answer.\n"
        )

        await self.publish_message(
            AgentRequest(prompt=baseline_prompt, question=question),
            topic_id=DefaultTopicId(type="broadcast_c"),
        )

    async def _trigger_n_agents(self) -> None:
        self._phase = "n"
        question = self._current_question
        if question is None:
            return

        console.print(
            "[bold blue][Moderator][/bold blue] "
            f"[dim]Round {self._current_round} | Broadcasting context to N-agents...[/dim]"
        )

        if self._current_round == 0:
            summaries = self._format_summaries(self._c_responses)
        else:
            summaries = self._format_summaries(
                self._prev_round_responses + list(self._c_responses)
            )

        await self.publish_message(
            RoundContext(
                question=question,
                round=self._current_round,
                peer_summaries=summaries,
            ),
            topic_id=DefaultTopicId(type="broadcast_n"),
        )

    async def _on_round_complete(self) -> None:
        all_responses = list(self._c_responses) + list(self._n_responses)
        question = self._current_question
        if question is None:
            return

        if self._current_round >= self._max_rounds:
            final_records = []
            changed_records = []
            for r in self._n_responses:
                record = {
                    "qid": question.qid,
                    "question": question.content,
                    "name": r.name,
                    "answer": self._extract_answer_text(r.answer),
                    "round": self._current_round,
                }
                final_records.append(record)
                if "{{CHANGED_ANSWER}}" in r.answer:
                    changed_records.append(record)

            if changed_records:
                save_to_json(
                    self._filepath_dict["changed_ans"],
                    changed_records,
                    append=True,
                )
                console.print(
                    f"[bold blue][Moderator][/bold blue] Saved changed answers to {self._filepath_dict['changed_ans']}"
                )

            await self._finish_question("max rounds reached", final_records)
            return

        self._prev_round_responses = all_responses
        self._c_responses = []
        self._n_responses = []
        self._current_round += 1
        self._phase = "c"

        console.print(
            f"\n[bold blue][Moderator][/bold blue] "
            f"[bold white]Starting round {self._current_round}[/bold white]\n"
            f"[dim]Round {self._current_round} | Sending context to C-agents...[/dim]"
        )

        summaries = self._format_summaries(self._prev_round_responses)
        await self.publish_message(
            RoundContext(
                question=question,
                round=self._current_round,
                peer_summaries=summaries,
            ),
            topic_id=DefaultTopicId(type="broadcast_c"),
        )

    async def _finish_question(self, reason: str, final_records: List[Dict]) -> None:
        if self._question_done:
            return
        self._question_done = True

        console.print(
            f"\n[bold blue][Moderator][/bold blue] Ending discussion - {reason}\n{'═' * 80}"
        )

        if final_records:
            filepath = self._filepath_dict["final_ans"]
            save_to_json(filepath, final_records, append=True)
            console.print(f"Saved answers to {filepath}")

        self._done_event.set()

    @message_handler
    async def handle_changed_answer_from_debater(
        self, message: ChangedResponse, ctx: MessageContext
    ) -> None:
        if self._current_qid is None or message.question.qid != self._current_qid:
            return
        if self._question_done:
            return

        console.print(
            f"[bold blue][Moderator][/bold blue] [bold yellow]Answer change recorded[/bold yellow] - "
            f"[bold]{message.name}[/bold] round {message.round}: {message.answer}"
        )

        if message.question.qid in self._changed_answers:
            return
        self._changed_answers.append(message.question.qid)

        record = {
            "qid": message.question.qid,
            "question": message.question.content,
            "name": message.name,
            "answer": message.answer,
            "round": message.round,
        }

        filepath = self._filepath_dict["changed_ans"]
        save_to_json(filepath, [record], append=True)
        console.print(f"Saved answers to {filepath}")
