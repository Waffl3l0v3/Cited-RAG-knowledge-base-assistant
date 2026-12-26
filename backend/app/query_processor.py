from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM

from embedding import get_embedding
from citations import get_citations

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = str(BASE_DIR / "vector_db")
LLM_MODEL_NAME = "qwen2.5:0.5b"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def query_rag(query_text):
    # Prepare DB
    embedding_fn = get_embedding()
    db = Chroma(
        persist_directory = CHROMA_PATH,
        embedding_function = embedding_fn
    )

    # Search the DB.
    ## use hybrid search here
    results = db.similarity_search_with_score(query_text, k=5)

    #apply reranker here
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    
    model = OllamaLLM(model=LLM_MODEL_NAME)
    response_text = model.invoke(prompt)

    sources = get_citations(results)
    # [doc.metadata.get("id", None) for doc, _score in results]
    formatted_response = f"Response: {response_text}\nSources: {sources}"

    print(formatted_response)

    return response_text, sources