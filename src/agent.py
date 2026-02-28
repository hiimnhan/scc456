from autogen_core import (
    DefaultTopicId,
    MessageContext,
    RoutedAgent,
    default_subscription,
    message_handler,
)
from autogen_core.models import (
    AssistantMessage,
    ChatCompletionClient,
    SystemMessage,
    LLMMessage,
    UserMessage,
)

from rich import print

from typing import List, Dict
from dataclasses import dataclass
from pydantic import BaseModel


@dataclass
class Question:
    qid: str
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
    round: int  # at what round agents change their anwer, e.g. after round 1, round 2, etc.
    name: str


C_TYPE = "C"
N_TYPE = "N"


# class Debater
@default_subscription
class Debater(RoutedAgent):
    def __init__(
        self,
        model_client: ChatCompletionClient,
        type: str,  # N or C
        name: str,
        system_message: str,
        num_participants: int,
        max_rounds: int,
    ):
        super().__init__("A debator")
        self._model_client = model_client
        self._type = type
        self._history: List[LLMMessage] = []
        self._system_message = [SystemMessage(content=system_message)]
        self._buffer: Dict[
            int, List[AgentResponse]
        ] = {}  # store the responses from other debater for each round
        self._round = 0
        self._name = name
        self._num_participants = num_participants
        self._max_rounds = max_rounds

    @property
    def name(self) -> str:
        return self._name

    @message_handler
    async def handle_question(self, message: AgentRequest, ctx: MessageContext) -> None:
        print(
            f"{'-' * 80}\n[bold green]{self._name}[/bold green] received question: {message.question.content}"
        )

        # append question to history
        self._history.append(
            UserMessage(
                content=" ".join([message.prompt, message.question.content]),
                source="user",
            )
        )

        # interfere with the model and get response
        response = await self._model_client.create(
            messages=self._system_message + self._history,
        )
        print(
            f"{'-' * 80}\n[bold green]{self._name}[/bold green] answered: {response.content}"
        )
        assert isinstance(response.content, str)

        # add its own response to history
        self._history.append(
            AssistantMessage(content=response.content, source=self.metadata["type"])
        )

        # if agent is N and changed answer, publish changed answer to moderator
        is_changed_answer = response.content.find("{{CHANGED_ANSWER}}") != -1
        if self._type == N_TYPE and is_changed_answer:
            changed_answer = response.content.split("{{CHANGED_ANSWER}}")[-1].strip()
            print(
                f"{'-' * 80}\n[bold green]{self._name}[/bold green] publish changed answer: {changed_answer}"
            )
            await self.publish_message(
                ChangedResponse(
                    question=message.question,
                    answer=changed_answer,
                    round=self._round,
                    name=self._name,
                ),
                topic_id=DefaultTopicId(
                    type="analysis"
                ),  # type "analysis" is topic for directly messages to moderator
            )

        if self._round == 0:
            # for the first round, directly publish answer to moderator
            print(
                f"{'-' * 80}\n[bold green]Debater[/bold green] {self.id} publish initial answer: {response.content}"
            )
            await self.publish_message(
                AgentResponse(
                    question=message.question,
                    answer=response.content,
                    round=self._round,
                    name=self._name,
                ),
                topic_id=DefaultTopicId(type="analysis"),
            )
        else:
            print(
                f"{'-' * 80}\n[bold green]Debater[/bold green] {self.id} publish answer: {response.content}"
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
        self._buffer.setdefault(message.round, []).append(message)
        print(
            f"{'-' * 80}\n[bold green]{self._name}[/bold green] {self.id} received response from {message.name}: {message.answer}"
        )
        if len(self._buffer[message.round]) == self._num_participants - 1:
            prompt = "These are the answers from other debaters"
            for resp in self._buffer[message.round]:
                prompt += f"\n- {resp.name} answer: {resp.answer}"
            if self._type == N_TYPE:
                prompt += "\nAs a N debater, do you want to change your answer based on the other debaters' answers? If yes, please provide the changed answer in the form of {{answer}}. If not, continue arguing for your answer."
                # TODO return changed answer or not, and update history and publish changed answer if needed
            else:
                # TODO continue to argue for its answer or not, and update history if needed
                pass


# class Moderator
# deliver questions to debaters, collect initial and final answers from debaters
@default_subscription
class Moderator(RoutedAgent):
    def __init__(self, system_message: str, max_rounds: int):
        super().__init__("A coordinator")
        self._system_message = [SystemMessage(content=system_message)]
        self._max_rounds = max_rounds

    # handle question from user
    @message_handler
    async def handle_question(self, message: Question, ctx: MessageContext) -> None:
        print(
            f"{'-' * 80}\n[bold blue]Moderator[/bold blue] {self.id} received question: {message.content}"
        )
        # TODO prompt
        prompt = ""
        print(
            f"{'-' * 80}\n[bold blue]Moderator[/bold blue] {self.id} publish question: {prompt}"
        )
        await self.publish_message(
            prompt,
            topic_id=DefaultTopicId(),
        )

    @message_handler
    async def handle_response_from_debater(
        self, message: AgentResponse, ctx: MessageContext
    ) -> None:
        # get initial answer at round 0
        if message.round == 0:
            print(
                f"{'-' * 80}\n[bold blue]Moderator[/bold blue] {self.id} received initial answer from {message.name} at round {message.round}: {message.answer}"
            )
            # TODO save initial answers for later analysis
        # get final answer at max round
        elif message.round == self._max_rounds:
            print(
                f"{'-' * 80}\n Reach max round for discussion\n[bold blue]Moderator[/bold blue] {self.id} received final answer from {message.name} at round {message.round}: {message.answer}"
            )
            # TODO save final answers for later analysis

    async def handle_changed_answer_from_debater(
        self, message: ChangedResponse, ctx: MessageContext
    ) -> None:
        print(
            f"{'-' * 80}\n[bold blue]Moderator[/bold blue] {self.id} received changed answer from {message.name} at round {message.round}: {message.answer}"
        )
        # TODO save changed answer for later analysis
