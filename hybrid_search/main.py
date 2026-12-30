import psycopg
from ollama import ResponseError

from database import DB_URI, create_table, sync_documents
from documents import DOCUMENTS


def main():
    try:
        # Everything in this block is one transaction: it is saved at the end, or not at all if something fails
        with psycopg.connect(DB_URI) as conn:
            create_table(conn)
            saved, removed = sync_documents(conn, DOCUMENTS)
            print(f"Saved {saved} new or changed documents, removed {removed}.\n")

            rows = conn.execute("SELECT id, source, content FROM documents ORDER BY id").fetchall()
            for number, source, content in rows:
                print(f"{number:>3}  {source:<20} {content}")
    except psycopg.OperationalError as error:
        print(f"Could not reach Postgres. Is the container running? See the README.\n{error}")
    except ConnectionError:
        print("Ollama is not running. Double-click start-ollama and try again.")
    except ResponseError as error:
        print(f"Ollama returned an error: {error}")


if __name__ == "__main__":
    main()
