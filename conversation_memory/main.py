import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from ollama import ResponseError

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3.5:4b")  # set the variable to use another model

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
    conversations = [1]
    print("Commands: 'new' starts a conversation, 'switch 1' goes to conversation 1, 'show' lists them, 'exit' quits.")

    while True:
        text = input("\nYou: ").strip()
        if not text:
            continue
        words = text.split()
        if words[0] == "switch" and len(words) <= 2:  # longer sentences are normal messages
            number = words[1] if len(words) == 2 else ""
            # Convert to int before comparing: the user types "1", but the list holds 1
            if number.isdecimal() and int(number) in conversations:
                conversation = int(number)
                print(f"Switched to conversation {conversation}.")
            else:
                print(f"Type 'switch' and one of these numbers: {conversations}")
            continue
        if text == "show":
            print(f"Conversations: {conversations} (you are in {conversation})")
            continue
        if text == "exit":
            break
        if text == "new":
            conversation = len(conversations) + 1  # the next unused number, wherever we are now
            conversations.append(conversation)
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
