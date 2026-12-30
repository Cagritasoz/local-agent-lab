import sys
from itertools import zip_longest

import psycopg
from ollama import ResponseError

from database import DB_URI, create_table, sync_documents
from documents import DOCUMENTS
from search import keyword_search, vector_search

EXAMPLES = [
    "How long does the battery of the X210 last?",  # both find it
    "240 Hz",                                       # vector search ranks the right laptop only third
    "Can I get my money back?",                     # keyword search finds the wrong document
    "When can I call you?",                         # keyword search finds nothing
    "Do you sell phones?",                          # no document answers this, but both return something
]


def compare(conn: psycopg.Connection, question: str):
    """Print the results of both searches next to each other."""
    print(f"\n{question}")
    print(f"     {'VECTOR':<30}KEYWORD")
    results = zip_longest(vector_search(conn, question), keyword_search(conn, question))
    for rank, pair in enumerate(results, start=1):
        # A search that found fewer documents leaves its side empty
        vector, keyword = (f"{row[0]:<20} {row[1]:.3f}" if row else "-" for row in pair)
        print(f"  {rank}. {vector:<30}{keyword}")


def main():
    # Use the question from the command line if there is one, otherwise the examples
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else EXAMPLES
    try:
        # Everything in this block is one transaction: it is saved at the end, or not at all if something fails
        with psycopg.connect(DB_URI) as conn:
            create_table(conn)
            saved, removed = sync_documents(conn, DOCUMENTS)
            print(f"Saved {saved} new or changed documents, removed {removed}.")
            for question in questions:
                compare(conn, question)
    except psycopg.OperationalError as error:
        print(f"Could not reach Postgres. Is the container running? See the README.\n{error}")
    except ConnectionError:
        print("Ollama is not running. Double-click start-ollama and try again.")
    except ResponseError as error:
        print(f"Ollama returned an error: {error}")


if __name__ == "__main__":
    main()
