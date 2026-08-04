"""
discharge_ai/agents/rag_qa/vector_store.py
==========================================

The FAISS vector store behind the Agentic RAG agent (spec 2.6).

Documents come from Data/incoming through the MCP Clinical Data Harvester Tool,
are split with RecursiveCharacterTextSplitter and embedded with AWS Bedrock
Titan embeddings. The index is saved in data/vector_db/ so it only has to be
built once.
"""

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rich import print as cprint

from discharge_ai.common.config import VECTOR_DB_DIR
from discharge_ai.common.documents import list_patient_ids, read_patient_file_texts
from discharge_ai.common.llm import embedding_model

INDEX_NAME = "discharge_docs"


def build_documents() -> list[Document]:
    """One LangChain Document per file, with the patient id in the metadata."""
    documents = []
    for patient_id in list_patient_ids():
        for entry in read_patient_file_texts(patient_id):
            if not entry["text"].strip():
                continue
            documents.append(
                Document(
                    page_content=entry["text"],
                    metadata={
                        "patient_id": patient_id,
                        "doc_type": entry["doc_type"],
                        "file_name": entry["file_name"],
                        "format": entry["format"],
                        "source": entry["file_path"],
                    },
                )
            )
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Chunks of 1000 characters with 200 characters overlap."""
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " ", ""],
        chunk_size=1000,
        chunk_overlap=200,
    )
    return splitter.split_documents(documents)


def build_index(force: bool = False) -> FAISS:
    """Builds the FAISS index (or loads it when it is already on disk)."""
    index_path = VECTOR_DB_DIR / INDEX_NAME
    embeddings = embedding_model()

    if index_path.exists() and not force:
        cprint(f"[cyan1]RAG:[/cyan1] loading FAISS index from {index_path}")
        return FAISS.load_local(str(index_path), embeddings,
                                allow_dangerous_deserialization=True)

    documents = split_documents(build_documents())
    cprint(f"[cyan1]RAG:[/cyan1] indexing {len(documents)} chunks with Bedrock embeddings")
    store = FAISS.from_documents(documents, embeddings)
    store.save_local(str(index_path))
    cprint(f"[green_yellow]RAG: index saved to {index_path}[/green_yellow]")
    return store


_store: FAISS | None = None


def get_store() -> FAISS:
    """The FAISS store, built on first use and then kept in memory."""
    global _store
    if _store is None:
        _store = build_index()
    return _store


if __name__ == "__main__":
    store = build_index(force=True)
    hits = store.similarity_search("Which patient has a penicillin allergy?", k=3)
    for hit in hits:
        cprint(f"[green_yellow]{hit.metadata['patient_id']} / "
               f"{hit.metadata['file_name']}[/green_yellow]: "
               f"{hit.page_content[:120]}...")
