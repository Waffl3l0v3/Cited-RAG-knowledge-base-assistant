from query_processor import query_rag

def main():
    # Create CLI.
    query_text = input("You: ").strip()
    result = query_rag(query_text)
    print(result)

if __name__ == "__main__":
    main()