"""An agent that answers questions about the shop with hybrid search, and checks its answer before giving it."""

import operator
import os
import sys
from typing import Annotated, Literal

import psycopg
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_ollama import ChatOllama
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command
from ollama import ResponseError

from check import Verdict, check_answer
from database import DB_URI, OLLAMA_URL, create_table, sync_documents
from documents import DOCUMENTS
from search import hybrid_search

CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3.5:4b")  # set the variable to use another model
MAX_RETRIES = 2  # how often a rejected answer is sent back
NOT_FOUND = "I couldn't find that in the shop's documents."  # replaces an answer that is still unsupported after that

SYSTEM = SystemMessage(content=(
    "You are a helpful assistant for a laptop shop. "
    "For any question about the shop, call search_docs first and answer only from what it returns. "
    "It always returns the closest documents, even if none of them answers the question. "
    "If the answer is not in them, say that you don't know. "
    "If the question has several parts, search for each part separately. "
    "Keep your answers short."
))

EXAMPLES: list[str] = [
    "Can I get my money back?",                # should pass the check at once
    "4013",                                    # the agent tends to answer this without searching
    "I got ERR-5030 when my card was charged",  # the first search misses the right document
    "Do your laptops come with Linux?",        # no document answers this, so it should not guess
]


# What the agent is told when its answer is sent back
NOT_SEARCHED = (
    "You answered without searching. If my message asks about anything, even if it is only a code or a single word, "
    "call search_docs with it. If it was only a greeting or thanks, reply to it as before."
)
SEARCH_AGAIN = (
    "Call search_docs again with fewer or different words, for example only the code or only the main word. "
    "Then answer my first question again. If the documents still do not say it, say that you don't know."
)


class AgentState(MessagesState):
    """The messages, plus what the check step adds."""
    verdicts: Annotated[list[Verdict], operator.add]         # operator.add: new ones are added to the list, not replaced
    check_replies: Annotated[list[AIMessage], operator.add]  # the check's raw replies, for the token counts


# The graph keeps an AgentState, but only needs messages to start
ShopAgent = CompiledStateGraph[AgentState, None, MessagesState, AgentState]


def make_search_tool(conn: psycopg.Connection) -> BaseTool:
    """Create the tool inside a function, so it can use the connection without the model seeing it."""

    # The model only sees the name, the docstring and the arguments. That is all it has to decide when to call it.
    @tool
    def search_docs(query: str) -> str:
        """Search the shop's documents: laptops, payment errors, refunds, exchanges, warranty, gift cards,
        discounts, delivery, cancelling an order, support hours, and help with power or password problems."""
        results = hybrid_search(conn, query)
        # No scores: an RRF score only says how high a document ranked, not how well it fits
        return "\n".join(f"[{result.source}] {result.content}" for result in results)

    return search_docs


def build_agent(tools: list[BaseTool]) -> ShopAgent:
    """Build the graph: model -> tools -> model until it answers, then check -> end, or back to the model."""
    llm = ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_URL,
        num_ctx=8192,       # context size in tokens
        reasoning=False,    # no "thinking" text
        temperature=0,      # more consistent answers
    )
    llm_with_tools = llm.bind_tools(tools)

    def call_model(state: AgentState) -> dict[str, list[AIMessage]]:
        return {"messages": [llm_with_tools.invoke([SYSTEM] + state["messages"])]}

    def check(state: AgentState) -> Command[Literal["model", "__end__"]]:
        """Send the answer to the user, or back to the model with the reason.

        A Command updates the state and picks the next node in one step, so check needs no conditional edge.
        """
        messages = state["messages"]
        # The first HumanMessage is the question, every later one is an answer that was sent back
        retries = sum(isinstance(message, HumanMessage) for message in messages) - 1

        # Whether it searched is something the code can see, so no model is needed for that
        if not any(isinstance(message, ToolMessage) for message in messages):
            if retries == 0:
                return Command(goto="model", update={"messages": [HumanMessage(content=NOT_SEARCHED)]})
            return Command(goto="__end__")  # "__end__" is the value of END. Still no search: probably a greeting

        verdict, reply = check_answer(llm, messages)
        update: dict[str, object] = {"verdicts": [verdict], "check_replies": [reply]}
        if verdict.supported and not verdict.says_unknown:
            return Command(goto="__end__", update=update)
        if retries < MAX_RETRIES:
            problem = "You said that you don't know." if verdict.says_unknown else f"The documents do not support your answer: {verdict.reason}"
            return Command(goto="model", update={**update, "messages": [HumanMessage(content=f"{problem} {SEARCH_AGAIN}")]})
        if verdict.says_unknown:
            return Command(goto="__end__", update=update)  # an honest "I don't know" can go to the user
        return Command(goto="__end__", update={**update, "messages": [AIMessage(content=NOT_FOUND)]})

    graph = StateGraph(AgentState, input_schema=MessagesState)
    graph.add_node("model", call_model)
    # If the model sends wrong arguments, ToolNode tells it, so it can try again.
    # Other errors, such as Postgres being down, are not something the model can fix: they stop the program.
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("check", check)
    graph.add_edge(START, "model")
    # A tool was requested -> tools. Otherwise the model has an answer, which now goes to check instead of the end
    graph.add_conditional_edges("model", tools_condition, {"tools": "tools", END: "check"})
    graph.add_edge("tools", "model")
    return graph.compile()


def print_message(message: AnyMessage) -> None:
    """Print one step of the agent."""
    if isinstance(message, AIMessage):
        for call in message.tool_calls:
            print(f"  AI calls {call['name']}: {call['args']}")
        if message.text:
            print(f"  AI: {message.text}")
    elif isinstance(message, ToolMessage):
        for line in message.text.splitlines():
            print(f"    {line}")
    else:
        print(f"  Sent back to the AI: {message.text}")


def ask(agent: ShopAgent, question: str) -> None:
    """Ask one question and print every step as it happens. Each question is a new conversation."""
    print(f"\nQuestion: {question}")
    answer = ""
    input_tokens = output_tokens = 0
    # stream returns what each node added to the state, right after that node has run
    for step in agent.stream(
        {"messages": [HumanMessage(content=question)]},
        {"recursion_limit": 25},  # stop if it keeps calling tools
        stream_mode="updates",
    ):
        for update in step.values():
            if update is None:  # the check let the answer through without adding anything
                continue
            for verdict in update.get("verdicts", []):
                print(f"  Check: supported={verdict.supported}, says_unknown={verdict.says_unknown}. {verdict.reason}")
            for message in update.get("messages", []):
                print_message(message)
                if isinstance(message, AIMessage):
                    answer = message.text  # the last one is the final answer
            for reply in update.get("messages", []) + update.get("check_replies", []):
                if isinstance(reply, AIMessage) and reply.usage_metadata:
                    input_tokens += reply.usage_metadata["input_tokens"]
                    output_tokens += reply.usage_metadata["output_tokens"]
    print(f"Answer: {answer}")
    print(f"Input Tokens: {input_tokens} Output Tokens: {output_tokens}")


def main() -> None:
    # Use the question from the command line if there is one, otherwise the examples
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else EXAMPLES
    try:
        with psycopg.connect(DB_URI) as conn:
            create_table(conn)
            sync_documents(conn, DOCUMENTS)
            agent = build_agent([make_search_tool(conn)])
            for question in questions:
                ask(agent, question)
    except psycopg.OperationalError as error:
        print(f"Could not reach Postgres. Is the container running? See the README.\n{error}")
    except ConnectionError:
        print("Ollama is not running. Double-click start-ollama and try again.")
    except ResponseError as error:
        print(f"Ollama returned an error: {error}")
    except GraphRecursionError:
        print("The agent kept calling tools without answering, so it was stopped.")


if __name__ == "__main__":
    main()
