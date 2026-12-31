"""The check step: a separate model call that judges the agent's answer before the user sees it."""

from typing import cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

CHECK_PROMPT = SystemMessage(content=(
    "You check the answers of a shop assistant. You get the user's question, "
    "the documents the assistant found, and its answer. Judge only by those documents, not by what you know yourself."
))


class Verdict(BaseModel):
    """What the check has to fill in. Ollama forces the reply into this form: these fields, in this order.

    The model does not see the descriptions, they only explain the fields to whoever reads this code.
    It works from the field names, so those have to be clear. Whether the answer is good enough is decided in agent.py.
    """
    says_unknown: bool = Field(description=(
        "Does the answer say that it does not know, that it has no information, "
        "or that something is not in the documents?"
    ))
    # reason comes before supported, the hardest one, so the model compares before it decides
    reason: str = Field(description=(
        "At most 20 words: the claim in the answer that no document states, or 'every claim is in the documents'"
    ))
    supported: bool = Field(description=(
        "Is every claim in the answer stated in the documents? "
        "Saying no ('we do not sell that', 'that is not possible') is also a claim, and needs a document that says so"
    ))


def check_answer(llm: ChatOllama, messages: list[AnyMessage]) -> tuple[Verdict, AIMessage]:
    """Judge the last message, using the documents found so far. Returns the verdict, and the model's reply it was read from."""
    documents = [message.text for message in messages if isinstance(message, ToolMessage)]
    request = HumanMessage(content=(
        f"Question: {messages[0].text}\n\n"  # every question is a new conversation, so it is the first message
        f"Documents:\n{'\n'.join(documents)}\n\n"
        f"Answer: {messages[-1].text}"
    ))
    # include_raw also returns the reply itself, for the token counts
    result = cast(dict[str, object], llm.with_structured_output(Verdict, include_raw=True).invoke([CHECK_PROMPT, request]))
    verdict = result["parsed"]
    if not isinstance(verdict, Verdict):  # an unreadable verdict must not let an answer through
        verdict = Verdict(says_unknown=False, reason="The check gave no readable verdict.", supported=False)
    return verdict, cast(AIMessage, result["raw"])
