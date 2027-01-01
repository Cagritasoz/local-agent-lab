import os

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from ollama import ResponseError

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3.5:4b")  # set the variable to use another model
EMBEDDING_MODEL = "qwen3-embedding:0.6b"

SYSTEM = SystemMessage(content=(
    "You are a helpful assistant for a shop. "
    "For any question about the shop, call search_docs and answer only from what it returns. "
    "For multiplication, call multiply. "
    "If the tools do not give you the answer, say that you don't know."
))

DOCUMENTS = [
    Document(page_content="Refunds are allowed within 14 days of purchase.", metadata={"source": "refunds"}),
    Document(page_content="Support is open on weekdays from 09:00 to 18:00.", metadata={"source": "support"}),
    Document(page_content="Standard delivery takes 3 to 5 working days.", metadata={"source": "delivery"}),
    Document(page_content="Every laptop has a two-year warranty.", metadata={"source": "warranty"}),
    Document(page_content="Gift cards cannot be exchanged for cash.", metadata={"source": "gift cards"}),
]

# The embedding model turns texts into numbers; the store saves and searches them
store = InMemoryVectorStore(
    OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_URL, num_gpu=0)  # 0 = run on the CPU
)


@tool
def search_docs(query: str) -> str:
    """Search the shop's documents: refunds, support hours, delivery, warranty and gift cards."""
    results = store.similarity_search(query, k=2)
    return "\n".join(f"[{doc.metadata['source']}] {doc.page_content}" for doc in results)


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


def build_agent():
    """Build the graph: model -> tools -> model, until no tool is needed."""
    tools = [search_docs, multiply]
    llm = ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_URL,
        num_ctx=8192,       # context size in tokens
        reasoning=False,    # no "thinking" text
        temperature=0,      # more consistent answers
    ).bind_tools(tools)

    def call_model(state: MessagesState):
        return {"messages": [llm.invoke([SYSTEM] + state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))  # tell the model if a tool fails
    graph.add_edge(START, "model")

    # After executing the model node, execute the routing function tools_condition to determine the next node.
    # No need to explicitly write an edge from "model" to "tools" because tools_condition
    # determines which node the graph should visit next based on the latest AIMessage in messages.
    # If no tool is requested graph execution ends, if a tool is requested tool node is executed with whatever tool was requested.
    graph.add_conditional_edges("model", tools_condition)

    graph.add_edge("tools", "model")
    return graph.compile()


def main():
    question = "What kind of laptops do you have?"
    try:
        store.add_documents(DOCUMENTS)
        agent = build_agent()
        result = agent.invoke(
            {"messages": [HumanMessage(content=question)]},
            {"recursion_limit": 12},  # stop if it keeps calling tools
        )
    except ConnectionError:
        print("Ollama is not running. Double-click start-ollama and try again.")
    except ResponseError as error:
        print(f"Ollama returned an error: {error}")
    except GraphRecursionError:
        print("The agent kept calling tools without answering, so it was stopped.")
    else:
        input_tokens = output_tokens = 0
        for message in result["messages"]:
            message.pretty_print()
            # Only the model's messages carry token counts; each one is a separate request to the model
            if isinstance(message, AIMessage) and message.usage_metadata:
                usage = message.usage_metadata
                print(f"\nInput Tokens: {usage['input_tokens']} Output Tokens: {usage['output_tokens']}")
                input_tokens += usage["input_tokens"]
                output_tokens += usage["output_tokens"]
        print(f"\nTotal Input Tokens: {input_tokens} Total Output Tokens: {output_tokens}")


if __name__ == "__main__":
    main()
