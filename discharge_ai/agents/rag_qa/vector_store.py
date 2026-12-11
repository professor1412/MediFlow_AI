"""
discharge_ai/agents/rag_qa/vector_store.py
==========================================

The FAISS vector store behind the Agentic RAG agent (spec 2.6).

Documents come from Data/incoming, are split with RecursiveCharacterTextSplitter,
and are embedded with the configured model. Each model uses its own index in
data/vector_db/.
"""

from hashlib import sha256

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rich import print as cprint

from discharge_ai.common.config import VECTOR_DB_DIR
from discharge_ai.common.documents import list_patient_ids, read_patient_file_texts
from discharge_ai.common.hitl import read_feedback
from discharge_ai.common.llm import EMBEDDING_MODEL_ID, MODEL_PROVIDER, embedding_model
from discharge_ai.common.mcp_client import ELICITATION_INBOX, read_elicitation_answer

INDEX_NAME = "discharge_docs"
if MODEL_PROVIDER == "gemini":
    model_hash = sha256(EMBEDDING_MODEL_ID.encode()).hexdigest()[:12]
    INDEX_NAME = f"{INDEX_NAME}_gemini_{model_hash}"


def corrections_text(patient_id: str) -> str:
    """
    What the human reviewer added on the HITL dashboard, as one readable block.

    A field the reviewer typed into the elicitation form only lives in the
    feedback files - the discharge letter still says `"address": null`. Without
    this the Q&A would keep answering "not in the records" for a value a human
    has already supplied, which reads as a bug to everyone using it.
    """
    answers = read_elicitation_answer(patient_id)
    feedback = read_feedback(patient_id)
    if not answers and not feedback:
        return ""

    lines = [f"REVIEWER CORRECTIONS - {patient_id}",
             "Values supplied by the human reviewer on the HITL dashboard. They "
             "override what the discharge documents say.", ""]

    for field, value in answers.items():
        lines.append(f"{field.replace('_', ' ')}: {value}")

    medications = [med for med in (feedback.get("medications") or [])
                   if isinstance(med, dict) and med.get("medicine_name")]
    if medications:
        lines += ["", "Corrected discharge prescription:"]
        lines += [
            "  " + " | ".join(
                f"{key}: {value}" for key, value in med.items()
                if value not in (None, "")
            )
            for med in medications
        ]

    if feedback.get("decision"):
        lines += ["", f"Reviewer decision: {feedback['decision']} "
                      f"(risk set to {feedback.get('risk_override', '-')}) "
                      f"on {feedback.get('saved_at', 'an earlier review')}"]
    if feedback.get("comment"):
        lines.append(f"Reviewer note: {feedback['comment']}")

    return "\n".join(lines)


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

        corrections = corrections_text(patient_id)
        if corrections:
            documents.append(
                Document(
                    page_content=corrections,
                    metadata={
                        "patient_id": patient_id,
                        "doc_type": "reviewer_correction",
                        "file_name": f"{patient_id}_reviewer_corrections",
                        "format": "hitl",
                        "source": str(ELICITATION_INBOX),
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
    cprint(f"[cyan1]RAG:[/cyan1] indexing {len(documents)} chunks with {EMBEDDING_MODEL_ID}")
    store = FAISS.from_documents(documents, embeddings)
    store.save_local(str(index_path))
    cprint(f"[green_yellow]RAG: index saved to {index_path}[/green_yellow]")
    return store


_store: FAISS | None = None
_store_stamp: float = 0.0


def index_stamp() -> float:
    """When the index on disk was last written (0.0 when there is none)."""
    index_file = VECTOR_DB_DIR / INDEX_NAME / "index.faiss"
    return index_file.stat().st_mtime if index_file.exists() else 0.0


def get_store() -> FAISS:
    """
    The FAISS store, built on first use and then kept in memory.

    It is reloaded whenever the index on disk is newer than the one in memory:
    the dashboard re-indexes in its own process after a document upload, and
    this agent has to answer from the new documents without a restart.
    """
    global _store, _store_stamp
    stamp = index_stamp()
    if _store is None or stamp > _store_stamp:
        _store = build_index()
        _store_stamp = index_stamp()
    return _store


if __name__ == "__main__":
    store = build_index(force=True)
    hits = store.similarity_search("Which patient has a penicillin allergy?", k=3)
    for hit in hits:
        cprint(f"[green_yellow]{hit.metadata['patient_id']} / "
               f"{hit.metadata['file_name']}[/green_yellow]: "
               f"{hit.page_content[:120]}...")
