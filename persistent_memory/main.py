import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from ollama import ResponseError
from psycopg import OperationalError

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3.5:4b")  # set the variable to use another model

# Matches compose.yaml
DB_URI = "postgresql://lab:lab@127.0.0.1:5432/chat_memory?connect_timeout=5"

SYSTEM = SystemMessage(content="You are a friendly assistant. Keep your answers short.")


def build_chatbot(checkpointer):
    """Build the graph: a single model node, with the given checkpointer to remember the conversation."""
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
    # PostgresSaver keeps it in the database, so it is still there the next time the program runs.
    return graph.compile(checkpointer=checkpointer)


def load_conversations(checkpointer):
    """Return the numbers of the saved conversations, or [1] if there are none yet."""
    rows = checkpointer.conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
    return sorted(int(row["thread_id"].removeprefix("chat-")) for row in rows) or [1]


def chat(checkpointer):
    chatbot = build_chatbot(checkpointer)
    conversations = load_conversations(checkpointer)
    conversation = conversations[-1]
    print(f"You are in conversation {conversation}. Saved conversations are kept between runs.")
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
            conversation = conversations[-1] + 1  # not len() + 1: empty conversations are not saved, which leaves gaps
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


def main():
    try:
        with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
            checkpointer.setup()  # creates the tables the first time; safe to run again
            chat(checkpointer)
    except OperationalError as error:
        print(f"Could not reach Postgres. Is the container running? See the README.\n{error}")


if __name__ == "__main__":
    main()
