from pathlib import Path
import json

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from embedding import get_embedding

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = BASE_DIR / "vector_db"
DATA_PATH_UPLOAD = BASE_DIR / "data" / "uploads"
DATA_PATH_PROCESSED = BASE_DIR / "data" / "processed"

def ingest_doc():
    documents = load_documents()
    process_pdfs(documents)
    chunks = split_docs(documents)
    add_to_chroma(chunks)

def load_documents():
    document_loader  = PyPDFDirectoryLoader(str(DATA_PATH_UPLOAD))
    return document_loader.load()

def split_docs(documents : list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 800,
        chunk_overlap = 100,
        length_function = len,
        is_separator_regex = False
    )
    return text_splitter.split_documents(documents)

def add_to_chroma(chunks):
    CHROMA_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Load the existing database.
    db = Chroma(
        persist_directory = str(CHROMA_PATH),
        embedding_function = get_embedding()
    )

    # Calculate Page IDs.
    chunks_with_ids = calculate_chunk_ids(chunks)

    # Add or Update the documents.
    existing_items = db.get(include=[])  # IDs are always included by default
    existing_ids = set(existing_items["ids"])
    print(f"Number of existing documents in DB: {len(existing_ids)}")

    # Only add documents that don't exist in the DB.
    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)
    
    if len(new_chunks):
        print(f"New docs found: {len(new_chunks)}")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks, ids=new_chunk_ids)
    else:
        print("No new documents to add")


def calculate_chunk_ids(chunks):
    """
    This will create IDs like "data/monopoly.pdf:6:2"
    Page Source : Page Number : Chunk Index
    """
    last_page_id = None
    current_chunk_idx = 0

    for chunk in chunks:
        src = chunk.metadata.get("source")
        pg = chunk.metadata.get("page")
        current_pg_id = f"{src}:{pg}"

        if current_pg_id == last_page_id:
            current_chunk_idx += 1
        else:
            current_chunk_idx = 0

        chunk_id = f"{current_pg_id}:{current_chunk_idx}"
        last_page_id = current_pg_id

        chunk.metadata["id"] = chunk_id
        # print(chunks)

    return chunks

def process_pdfs(documents:list[Document]):
    DATA_PATH_PROCESSED.mkdir(parents=True, exist_ok=True)

    i=0
    while i!=len(documents):
        current_source=documents[i].metadata['source'].split("\\")[-1].split(".")[0]
        total_pages=documents[i].metadata['total_pages']
        filename= f"{DATA_PATH_PROCESSED / current_source}.json"
        content=[]

        for j in range(i,total_pages+i):
            content.append(
                {
                    "page_index": documents[j].metadata['page'],
                    "page_number":documents[j].metadata['page_label'],
                    "extracted_text":documents[j].page_content,
                }
            )

        i+=total_pages

        data = {
            "metadata" : {
                "producer": documents[j].metadata['producer'] ,
                "creator": documents[j].metadata['creator'] ,
                "creationdate": documents[j].metadata['creationdate'] ,
                "moddate": documents[j].metadata['moddate'] ,
                "source": documents[j].metadata['source'] 
            },
            "content" : content
        }

        with open(file=filename,mode="w",encoding="utf_8") as f:
            json.dump(data, f, indent=4)


if __name__ == "__main__":
    ingest_doc()