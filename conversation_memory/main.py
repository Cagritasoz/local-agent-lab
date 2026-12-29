from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from ollama import ResponseError

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen3.5:4b"

SYSTEM = SystemMessage(content="You are a friendly assistant. Keep your answers short.")


def build_chatbot():
    """Build the graph: a single model node, with a checkpointer that remembers the conversation."""
    llm = ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_URL,
        num_ctx=32768,      # context size in tokens; the whole conversation has to fit in it
        reasoning=False,    # no "thinking" text
        temperature=0,      # more consistent answers
    )

    def call_model(state: MessagesState):
        # state["messages"] holds the whole conversation so far, not just the newest message
        return {"messages": [llm.invoke([SYSTEM] + state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_edge(START, "model")
    graph.add_edge("model", END)

    # The checkpointer saves the state as the graph runs, and loads it again on the next invoke.
    # InMemorySaver keeps it in RAM, so everything is forgotten when the program exits.
    return graph.compile(checkpointer=InMemorySaver())


def main():
    chatbot = build_chatbot()
    conversation = 1
    print("Type 'new' to start a new conversation, or 'exit' to quit.")

    while True:
        text = input("\nYou: ").strip()
        if not text:
            continue
        if text == "exit":
            break
        if text == "new":
            conversation += 1
            print(f"Started conversation {conversation}.")
            continue

        # The thread_id tells the checkpointer which saved conversation to load and continue
        config = {"configurable": {"thread_id": f"chat-{conversation}"}}
        try:
            # Only the new message is sent here; the checkpointer adds the earlier ones
            result = chatbot.invoke({"messages": [HumanMessage(content=text)]}, config)
        except ConnectionError:
            print("Ollama is not running. Double-click start-ollama and try again.")
            break
        except ResponseError as error:
            print(f"Ollama returned an error: {error}")
            break

        reply = result["messages"][-1]
        print(f"\nAI: {reply.content}")
        if reply.usage_metadata:
            usage = reply.usage_metadata
            print(f"\nInput Tokens: {usage['input_tokens']} Output Tokens: {usage['output_tokens']}")


if __name__ == "__main__":
    main()
