"""An agent that answers questions about the shop, with hybrid search as its tool."""

import sys

import psycopg
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_ollama import ChatOllama
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from ollama import ResponseError

from database import DB_URI, OLLAMA_URL, create_table, sync_documents
from documents import DOCUMENTS
from search import hybrid_search

CHAT_MODEL = "qwen3.5:4b"

SYSTEM = SystemMessage(content=(
    "You are a helpful assistant for a laptop shop. "
    "For any question about the shop, call search_docs first and answer only from what it returns. "
    "It always returns the closest documents, even if none of them answers the question. "
    "If the answer is not in them, say that you don't know and do not tell about the documents returned. "
    "If the question has several parts, search for each part separately. "
    "Keep your answers short."
))

EXAMPLES: list[str] = [
    "What does error 4013 mean?",                                    # an exact code
    "Can I get my money back?",                                      # asked in other words than the text
    "How long is the warranty, and what does next day delivery cost?",  # needs two documents
    "Which one has the best ram?",                                   # needs a comparison, see the README
    "Do you sell phones?",                                           # no document answers this
]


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


def build_agent(tools: list[BaseTool]) -> CompiledStateGraph[MessagesState]:
    """Build the graph: model -> tools -> model, until the model answers without calling a tool."""
    llm = ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_URL,
        num_ctx=8192,       # context size in tokens
        reasoning=False,    # no "thinking" text
        temperature=0,      # more consistent answers
    ).bind_tools(tools)

    def call_model(state: MessagesState) -> dict[str, list[AIMessage]]:
        return {"messages": [llm.invoke([SYSTEM] + state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    # If the model sends wrong arguments, ToolNode tells it, so it can try again.
    # Other errors, such as Postgres being down, are not something the model can fix: they stop the program.
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)  # a tool was requested -> tools, otherwise -> end
    graph.add_edge("tools", "model")
    return graph.compile()


def ask(agent: CompiledStateGraph[MessagesState], question: str) -> None:
    """Ask one question and print every step. Each question is a new conversation."""
    print(f"\nQuestion: {question}")
    result = agent.invoke(
        {"messages": [HumanMessage(content=question)]},
        {"recursion_limit": 12},  # stop if it keeps calling tools
    )
    input_tokens = output_tokens = 0
    for message in result["messages"]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                print(f"  Calls {call['name']}: {call['args']}")
            if message.usage_metadata:
                input_tokens += message.usage_metadata["input_tokens"]
                output_tokens += message.usage_metadata["output_tokens"]
        elif isinstance(message, ToolMessage):
            for line in message.text.splitlines():
                print(f"    {line}")
    print(f"Answer: {result['messages'][-1].text}")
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
