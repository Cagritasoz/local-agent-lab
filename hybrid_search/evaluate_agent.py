"""Score the agent's answers, before and after the check step: does each one contain the facts it should?"""

import time
from typing import NamedTuple

import psycopg
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from ollama import ResponseError

from agent import ShopAgent, build_agent, make_search_tool
from database import DB_URI, create_table, sync_documents
from documents import DOCUMENTS
from questions import AGENT_QUESTIONS, QUESTIONS, AnswerTest

# The 36 search questions, plus the ones that are only for the agent
TESTS: list[AnswerTest] = [AnswerTest(test.question, test.facts, test.kind) for test in QUESTIONS] + AGENT_QUESTIONS


class Outcome(NamedTuple):
    """What happened when the agent got one test question."""
    test: AnswerTest
    first_answer: str  # before the check
    answer: str        # what the user sees
    retries: int       # how often the check sent the answer back
    tokens: int        # input and output together, including the check
    first_correct: bool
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


def run_test(agent: ShopAgent, test: AnswerTest) -> Outcome:
    """Ask the agent one question, in a new conversation, and score its first and its final answer."""
    try:
        result = agent.invoke({"messages": [HumanMessage(content=test.question)]}, {"recursion_limit": 25})
    except GraphRecursionError:  # counts as a wrong answer, the other questions still run
        stopped = "(stopped: kept calling tools)"
        return Outcome(test, stopped, stopped, 0, 0, False, False)

    replies = [message for message in result["messages"] if isinstance(message, AIMessage)]
    answers = [reply.text for reply in replies if not reply.tool_calls]
    return Outcome(
        test=test,
        first_answer=answers[0],
        answer=answers[-1],
        retries=sum(isinstance(message, HumanMessage) for message in result["messages"]) - 1,  # the first is the question
        tokens=sum(reply.usage_metadata["total_tokens"] for reply in replies + result["check_replies"] if reply.usage_metadata),
        first_correct=has_facts(answers[0], test.facts),
        correct=has_facts(answers[-1], test.facts),
    )


def print_outcome(outcome: Outcome) -> None:
    print(f"\n{'ok   ' if outcome.correct else 'WRONG'} [{outcome.test.kind}] {outcome.test.question}")
    if outcome.answer != outcome.first_answer:
        print(f"      First: {' '.join(outcome.first_answer.split())}")  # on one line
    print(f"      {' '.join(outcome.answer.split())}")
    if outcome.retries:
        print(f"      Sent back {outcome.retries} times")
    if not outcome.correct:
        print(f"      Expected: {' and '.join(outcome.test.facts)}")


def print_totals(outcomes: list[Outcome], seconds: float) -> None:
    total = len(outcomes)
    print(f"\n{'CORRECT ANSWERS':<20}{'before check':<16}after check")
    for kind in dict.fromkeys(outcome.test.kind for outcome in outcomes):  # each kind once, in order
        of_this_kind = [outcome for outcome in outcomes if outcome.test.kind == kind]
        before = sum(outcome.first_correct for outcome in of_this_kind)
        print(f"{f'{kind} ({len(of_this_kind)})':<20}{before:<16}{sum(outcome.correct for outcome in of_this_kind)}")
    before = sum(outcome.first_correct for outcome in outcomes)
    after = sum(outcome.correct for outcome in outcomes)
    print(f"{f'total ({total})':<20}{f'{before} ({before / total:.0%})':<16}{after} ({after / total:.0%})")

    print(f"\nFixed by the check: {[o.test.question for o in outcomes if o.correct and not o.first_correct]}")
    print(f"Broken by the check: {[o.test.question for o in outcomes if o.first_correct and not o.correct]}")
    print(f"Answers sent back that were already right: {sum(o.first_correct and o.retries > 0 for o in outcomes)}")
    print(f"Per question: {seconds / total:.1f} seconds, {sum(outcome.tokens for outcome in outcomes) / total:.0f} tokens")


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
