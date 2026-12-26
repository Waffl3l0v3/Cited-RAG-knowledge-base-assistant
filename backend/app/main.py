from ingestion import ingest_doc
from query_processor import query_rag


def main():
    query_text = input("You: ").strip()
    query_rag(query_text)
    # result = query_rag(query_text)
    # print(*result, sep="\n\n")

if __name__ == "__main__":
    main()