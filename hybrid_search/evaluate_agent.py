"""Score the agent's answers: does each one contain the facts it should?"""

import time
from typing import NamedTuple

import psycopg
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import MessagesState
from langgraph.graph.state import CompiledStateGraph
from ollama import ResponseError

from agent import build_agent, make_search_tool
from database import DB_URI, create_table, sync_documents
from documents import DOCUMENTS
from questions import AGENT_QUESTIONS, QUESTIONS, AnswerTest

# The 36 search questions, plus the ones that are only for the agent
TESTS: list[AnswerTest] = [AnswerTest(test.question, test.facts, test.kind) for test in QUESTIONS] + AGENT_QUESTIONS


class Outcome(NamedTuple):
    """What happened when the agent got one test question."""
    test: AnswerTest
    answer: str
    tool_calls: int
    tokens: int  # input and output together
    correct: bool


def simplify(text: str) -> str:
    """Remove differences that do not matter, so "Two-year" matches "two year"."""
    return text.lower().replace("-", " ").replace("’", "'").replace("*", "")


def has_facts(answer: str, facts: list[str]) -> bool:
    """Check that every fact is in the answer. A fact can have several spellings, separated by |."""
    simple_answer = simplify(answer)
    return all(
        any(simplify(spelling) in simple_answer for spelling in fact.split("|"))
        for fact in facts
    )


def run_test(agent: CompiledStateGraph[MessagesState], test: AnswerTest) -> Outcome:
    """Ask the agent one question, in a new conversation, and score the answer."""
    try:
        result = agent.invoke({"messages": [HumanMessage(content=test.question)]}, {"recursion_limit": 12})
    except GraphRecursionError:  # counts as a wrong answer, the other questions still run
        return Outcome(test, "(stopped: kept calling tools)", 0, 0, False)

    replies = [message for message in result["messages"] if isinstance(message, AIMessage)]
    answer = replies[-1].text
    return Outcome(
        test=test,
        answer=answer,
        tool_calls=sum(len(reply.tool_calls) for reply in replies),
        tokens=sum(reply.usage_metadata["total_tokens"] for reply in replies if reply.usage_metadata),
        correct=has_facts(answer, test.facts),
    )


def print_outcome(outcome: Outcome) -> None:
    print(f"\n{'ok   ' if outcome.correct else 'WRONG'} [{outcome.test.kind}] {outcome.test.question}")
    print(f"      {' '.join(outcome.answer.split())}")  # on one line
    if not outcome.correct:
        print(f"      Expected: {' and '.join(outcome.test.facts)}. Tool calls: {outcome.tool_calls}")


def print_totals(outcomes: list[Outcome], seconds: float) -> None:
    total = len(outcomes)
    correct = sum(outcome.correct for outcome in outcomes)
    print(f"\nCORRECT ANSWERS: {correct} of {total} ({correct / total:.0%})")
    for kind in dict.fromkeys(outcome.test.kind for outcome in outcomes):  # each kind once, in order
        of_this_kind = [outcome.correct for outcome in outcomes if outcome.test.kind == kind]
        print(f"  {kind:<12}{sum(of_this_kind)} of {len(of_this_kind)}")
    print(
        f"Per question: {seconds / total:.1f} seconds, "
        f"{sum(outcome.tool_calls for outcome in outcomes) / total:.1f} tool calls, "
        f"{sum(outcome.tokens for outcome in outcomes) / total:.0f} tokens"
    )


def main() -> None:
    outcomes: list[Outcome] = []
    try:
        with psycopg.connect(DB_URI) as conn:
            create_table(conn)
            sync_documents(conn, DOCUMENTS)
            agent = build_agent([make_search_tool(conn)])
            start = time.perf_counter()
            for test in TESTS:
                outcomes.append(run_test(agent, test))
                print_outcome(outcomes[-1])
            seconds = time.perf_counter() - start
    except psycopg.OperationalError as error:
        print(f"Could not reach Postgres. Is the container running? See the README.\n{error}")
    except ConnectionError:
        print("Ollama is not running. Double-click start-ollama and try again.")
    except ResponseError as error:
        print(f"Ollama returned an error: {error}")
    else:
        print_totals(outcomes, seconds)


if __name__ == "__main__":
    main()
