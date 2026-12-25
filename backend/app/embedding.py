from langchain_ollama import OllamaEmbeddings

# EMBED_MODEL_NAME="all-minilm:l6-v2"
EMBED_MODEL_NAME="nomic-embed-text:latest"

def get_embedding():
    embeddings  = OllamaEmbeddings(
        model=EMBED_MODEL_NAME
    )
    return embeddings