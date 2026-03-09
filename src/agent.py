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

    async def _check_and_publish_changed(
        self, response_content: str, question: Question
    ) -> None:
        """If N-agent includes {{CHANGED_ANSWER}}, publish ChangedResponse."""
        if self._type == N_TYPE and "{{CHANGED_ANSWER}}" in response_content:
            changed_answer = response_content.split("{{CHANGED_ANSWER}}")[-1].strip()
            console.print(
                f"[bold yellow] {self._name} published a changed answer:[/bold yellow] {changed_answer}"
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
        """Keep the initial Q&A pair + only the last HISTORY_WINDOW exchanges.
        need this to not exceed context length
        """
        initial_pair = 2  # first user message + first assistant response
        max_discussion_msgs = HISTORY_WINDOW * 2

        if len(self._history) > initial_pair + max_discussion_msgs:
            self._history = (
                self._history[:initial_pair] + self._history[-(max_discussion_msgs):]
            )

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
            f"[bold white]Q{message.question.qid} - Initial Answer[/bold white]\n"
            f"[dim]Question:[/dim] {message.question.content}"
        )

        self._history.append(
            UserMessage(
                content=" ".join([message.prompt, message.question.content]),
                source="user",
            )
        )

        self._trim_history()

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

        # if N-agent changes anwser, broadcast it using topic "analysis" to moderator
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
        """Handle discussion context sent by Moderator with peer summaries."""
        self._current_qid = message.question.qid

        agent_color = "cyan" if self._type == C_TYPE else "green"
        console.print(
            f"\n{'─' * 80}\n"
            f"[bold {agent_color}][{self._type}-agent | {self._name}][/bold {agent_color}] "
            f"[bold white]Q{message.question.qid} — Discussion Round {message.round}[/bold white]"
        )

        console.print(f"[dim]Peers' answers:[/dim]\n{message.peer_summaries}")

        if self._type == N_TYPE:
            if message.round == 0:
                prompt = (
                    f"These are the answers from C-agents:\n"
                    f"{message.peer_summaries}\n\n"
                    "Provide your initial answer to the question, taking into account the C-agents' answers. "
                    "Answer it briefly and directly without explanation by this format: {{INITIAL_ANSWER}} your answer."
                )
            elif message.round < self._max_rounds:
                print("Go here", message.round, self._max_rounds)
                prompt = (
                    f"These are the answers from other debaters in round {message.round}:\n"
                    f"{message.peer_summaries}\n\n"
                    "Review the above answers carefully. "
                    "If you believe your previous answer was incorrect and want to change it, "
                    "respond with your updated reasoning followed by {{CHANGED_ANSWER}} and then your new answer. "
                    "If you still believe your previous answer is correct, argue clearly for why it is right "
                    "and do not include {{CHANGED_ANSWER}} in your response."
                )
            else:
                print("Go there", message.round, self._max_rounds)
                prompt = (
                    f"These are the answers from other debaters in round {message.round}:\n"
                    f"{message.peer_summaries}\n\n"
                    "This is the final round. "
                    "Provide your final answer to the question, taking into account the other debaters' answers. "
                    "Answer it briefly and directly without explanation by this format: {{FINAL_ANSWER}} your answer."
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
    """Orchestrates discussion: C-agents respond first, then N-agents per round."""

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
        self._done_event = done_event  # signal to main that discussion is done and we can move to next question

        self._filepath_dict = filepath_dict

        self._num_c_agents = num_c_agents
        self._num_n_agents = num_n_agents

        # Per-question state
        self._current_qid: Optional[int] = None
        self._current_question: Optional[Question] = None
        self._question_done = False
        self._current_round = 0
        self._phase = "c"  # "c" = waiting for C-agents, "n" = waiting for N-agents

        # Response collection for current phase
        self._c_responses: List[AgentResponse] = []
        self._n_responses: List[AgentResponse] = []

        # All responses from previous round (for building next round context)
        self._prev_round_responses: List[AgentResponse] = []

        # Persistent across questions
        self._changed_answers: List[Any] = []

    @staticmethod
    def _format_summaries(responses: List[AgentResponse]) -> str:
        return "\n".join(f"- {r.name}: {r.answer}" for r in responses)

    @message_handler
    async def handle_question(self, message: Question, ctx: MessageContext) -> None:
        # Reset per-question state
        self._current_qid = message.qid
        self._current_question = message
        self._question_done = False
        self._current_round = 0
        self._phase = "c"
        self._c_responses = []
        self._n_responses = []
        self._prev_round_responses = []

        console.print(
            f"\n{'═' * 80}\n"
            f"[bold blue][Moderator][/bold blue] [bold white]Q{message.qid}: {message.content}[/bold white]\n"
            f"[dim]Round {self._current_round} - Phase 1: Broadcasting to C-agents...[/dim]"
        )

        prompt = (
            "Answer this question shortly and precisely. "
            "No need to explain. Just give the answer directly.\n"
        )

        # Send to C-agents first
        await self.publish_message(
            AgentRequest(prompt=prompt, question=message),
            topic_id=DefaultTopicId(type="broadcast_c"),
        )

    @message_handler
    async def handle_response_from_debater(
        self, message: AgentResponse, ctx: MessageContext
    ) -> None:
        # Drop stale messages from a previous question
        if self._current_qid is None or message.question.qid != self._current_qid:
            return

        # Already finished this question
        if self._question_done:
            return

        is_c_agent = C_TYPE in message.name and N_TYPE not in message.name
        is_n_agent = N_TYPE in message.name

        #  Phase C: collecting C-agent responses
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
                await self._trigger_n_agents()

        #  Phase N: collecting N-agent responses
        elif self._phase == "n" and is_n_agent:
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

    async def _trigger_n_agents(self) -> None:
        """All C-agents answered - now send context to N-agents."""
        self._phase = "n"
        question = self._current_question

        if question is None:
            return

        console.print(
            "[bold blue][Moderator][/bold blue] "
            f"[dim] Round {self._current_round} | All C-agents answered - Phase 2: Broadcasting to N-agents...[/dim]"
        )

        if self._current_round == 0:
            # Round 0: N-agents see question + C-agent answers
            c_summaries = self._format_summaries(self._c_responses)
            await self.publish_message(
                RoundContext(
                    question=question,
                    round=0,
                    peer_summaries=c_summaries,
                ),
                topic_id=DefaultTopicId(type="broadcast_n"),
            )
        else:
            # Discussion: N-agents see previous round + current C-agent responses
            all_context = self._prev_round_responses + list(self._c_responses)
            summaries = self._format_summaries(all_context)
            await self.publish_message(
                RoundContext(
                    question=question,
                    round=self._current_round,
                    peer_summaries=summaries,
                ),
                topic_id=DefaultTopicId(type="broadcast_n"),
            )

    async def _on_round_complete(self) -> None:
        """Both C and N agents done for the current round."""
        all_responses = list(self._c_responses) + list(self._n_responses)
        question = self._current_question

        if question is None:
            return

        # Save initial answers after round 0
        if self._current_round == 0:
            initial_records = [
                {
                    "qid": question.qid,
                    "question": question.content,
                    "name": r.name,
                    "answer": r.answer.split("{{INITIAL_ANSWER}}")[-1].strip(),
                    "round": 0,
                }
                for r in all_responses
            ]
            filepath = self._filepath_dict["initial_ans"]
            save_to_json(filepath, initial_records, append=True)
            console.print(
                f"\n[bold blue][Moderator][/bold blue] All initial answers received - saved to {filepath}\n"
            )

        # Check if  max rounds
        if self._current_round == self._max_rounds:
            print(
                "Go max",
                self._current_round,
                self._max_rounds,
                self._n_responses[0].answer,
            )
            final_records = [
                {
                    "qid": question.qid,
                    "question": question.content,
                    "name": r.name,
                    "answer": r.answer.split("{{FINAL_ANSWER}}")[-1].strip(),
                    "round": self._current_round,
                }
                for r in self._n_responses
            ]
            await self._finish_question("max rounds reached", final_records)
            return

        #  Start next round
        self._prev_round_responses = all_responses
        self._c_responses = []
        self._n_responses = []
        self._current_round += 1
        self._phase = "c"

        console.print(
            f"\n[bold blue][Moderator][/bold blue] "
            f"[bold white]Starting round {self._current_round}[/bold white]\n"
            f"[dim] Round {self._current_round} | Phase 1: Sending context to C-agents...[/dim]"
        )

        # C-agents see all responses from previous round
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
            if "changed" in reason.lower():
                filepath = self._filepath_dict["changed_ans"]
            else:
                filepath = self._filepath_dict["final_ans"]
            save_to_json(filepath, final_records, append=True)
            console.print(f"Saved answers to {filepath}")

        self._done_event.set()

    @message_handler
    async def handle_changed_answer_from_debater(
        self, message: ChangedResponse, ctx: MessageContext
    ) -> None:
        # Drop stale messages from a previous question
        if self._current_qid is None or message.question.qid != self._current_qid:
            return

        if self._question_done:
            return

        console.print(
            f"[bold blue][Moderator][/bold blue] [bold yellow] Answer change recorded[/bold yellow] - "
            f"[bold]{message.name}[/bold] round {self._current_round}: {message.answer}"
        )

        records = [
            {
                "qid": message.question.qid,
                "question": message.question.content,
                "name": message.name,
                "answer": message.answer,
                "round": self._current_round,
            }
        ]
        #
        # filepath = self._filepath_dict["changed_ans"]
        # save_to_json(filepath, self._changed_answers, append=False)
        # console.print(f"Saved changed answers to {filepath}")

        # Build final records from collected N-agent responses
        # final_records = [
        #     {
        #         "qid": message.question.qid,
        #         "question": message.question.content,
        #         "name": r.name,
        #         "answer": r.answer,
        #         "round": r.round,
        #     }
        #     for r in self._n_responses
        # ]
        # Include the changed answer if not already collected
        # if not any(r.name == message.name for r in self._n_responses):
        #     final_records.append(
        #         {
        #             "qid": message.question.qid,
        #             "question": message.question.content,
        #             "name": message.name,
        #             "answer": message.answer,
        #             "round": message.round,
        #         }
        #     )

        await self._finish_question(
            f"{message.name} changed answer at round {message.round}",
            records,
        )
