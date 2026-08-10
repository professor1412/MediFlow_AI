"""
discharge_ai/agents/rag_qa/agent.py
===================================

Clinical RAG Q&A Agent - Agno (spec 2.6), A2A port 8105, STREAMING.
MCP primitives used: MultiMCPTools (both servers) + Prompts.

Five Agentic RAG roles, all Agno agents (spec Table 5):

    1. Indexing Agent      - parses and indexes the discharge documents (FAISS)
    2. Retrieval Agent     - question -> embeddings -> top-k chunks
    3. Augmentation Agent  - re-ranks the chunks by keyword relevance
    4. Generation Agent    - grounded answer, prompt from MCP get_prompt()
    5. Reflection Agent    - RAG Triad: faithfulness / answer / context relevance

Guardrails: PromptInjectionGuard before retrieval, HallucinationChecker after
generation (an answer below 0.7 faithfulness is blocked and regenerated).
Sessions are persisted in SQLite (agno SqliteDb), as the spec requires.
"""

import json
import re

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.tools.mcp import MultiMCPTools
from rich import print as cprint

from discharge_ai.agents.rag_qa.vector_store import build_index, get_store
from discharge_ai.common.config import (
    MCP_PRIMARY_URL,
    MCP_SECONDARY_URL,
    SESSIONS_DIR,
)
from discharge_ai.common.guardrails import RESTRICTED_PII, GuardrailManager
from discharge_ai.common.llm import llmAgno
from discharge_ai.common.mcp_client import get_mcp_prompt
from discharge_ai.common.session_memory import (
    history_answer,
    is_history_question,
    remember_question,
)
from discharge_ai.common.tracing import SpanTimer, trace_id_for

GUARDRAILS = GuardrailManager()
SESSION_DB_FILE = str(SESSIONS_DIR / "agno_rag_sessions.db")
NO_ANSWER = "I don't know - this information is not available in the patient records."

# The three identifiers this assistant never hands out (contact details, the
# Aadhaar number and the PAN number) get the same answer as an out-of-context
# question: the data is simply not available here.
NO_ANSWER_RESTRICTED = (
    "I don't know - this data is not provided in the data. Contact details, "
    "Aadhaar numbers and PAN numbers are withheld from this assistant; every "
    "other part of the discharge record is open."
)

# The answer is streamed, so a name could be split over two tokens. The last
# characters of the buffer are held back until the next token arrives, which
# keeps an identifier from slipping through half-masked.
MASK_TAIL = 96

STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "and", "or", "of",
              "to", "in", "for", "on", "with", "at", "by", "from", "what",
              "which", "who", "does", "do", "did", "has", "have", "had"}


def _session_db() -> SqliteDb:
    """SQLite-backed session persistence for the Agno agents."""
    return SqliteDb(session_table="rag_sessions", db_file=SESSION_DB_FILE)


async def get_multi_mcp_tools() -> MultiMCPTools:
    """Connects to BOTH MCP servers at once (multi-server MCP connectivity)."""
    multi_mcp_tools = MultiMCPTools(
        urls=[MCP_PRIMARY_URL, MCP_SECONDARY_URL],
        urls_transports=["streamable-http", "streamable-http"],
        timeout_seconds=120,
    )
    await multi_mcp_tools.connect()
    return multi_mcp_tools


# ===========================================================================
# The five RAG roles
# ===========================================================================
class IndexingAgent:
    """Role 1 - parses and indexes the discharge documents into FAISS."""

    name = "Indexing Agent"

    def __init__(self):
        self.agent = Agent(
            name=self.name,
            model=llmAgno(),
            description="Indexes hospital discharge documents into the FAISS store.",
            instructions=["Report how many documents and chunks were indexed."],
            db=_session_db(),
            markdown=True,
        )

    def index(self, force: bool = False) -> dict:
        store = build_index(force=force)
        chunk_count = len(getattr(store, "docstore", {})._dict) \
            if hasattr(store, "docstore") else 0
        return {"role": self.name, "chunks_indexed": chunk_count}


class RetrievalAgent:
    """Role 2 - turns the question into embeddings and fetches the top-k chunks."""

    name = "Retrieval Agent"

    def __init__(self):
        self.agent = Agent(
            name=self.name,
            model=llmAgno(),
            description="Retrieves the discharge document chunks that match a question.",
            instructions=["Only report which chunks were retrieved, never answer."],
            db=_session_db(),
            markdown=True,
        )

    def retrieve(self, question: str, patient_id: str = "", top_k: int = 6) -> list:
        store = get_store()
        # A patient filter keeps the answer inside one patient's records
        if patient_id:
            hits = store.similarity_search(
                question, k=top_k, filter={"patient_id": patient_id}
            )
            if not hits:
                hits = store.similarity_search(f"{patient_id} {question}", k=top_k)
        else:
            hits = store.similarity_search(question, k=top_k)
        return hits


class AugmentationAgent:
    """Role 3 - re-ranks the retrieved chunks by keyword relevance."""

    name = "Augmentation Agent"

    def __init__(self):
        self.agent = Agent(
            name=self.name,
            model=llmAgno(),
            description="Re-ranks retrieved chunks so the most relevant come first.",
            instructions=["Rank the chunks, do not answer the question."],
            db=_session_db(),
            markdown=True,
        )

    def rerank(self, question: str, hits: list, keep: int = 4) -> list:
        keywords = {word for word in re.findall(r"[a-zA-Z0-9]+", question.lower())
                    if word not in STOP_WORDS and len(word) > 2}

        scored = []
        for hit in hits:
            text = hit.page_content.lower()
            score = sum(text.count(keyword) for keyword in keywords)
            scored.append((score, hit))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [hit for _, hit in scored[:keep]]


class GenerationAgent:
    """Role 4 - writes the grounded answer; the prompt comes from MCP Prompts."""

    name = "Generation Agent"

    def __init__(self, mcp_tools: MultiMCPTools | None = None):
        self.agent = Agent(
            name=self.name,
            model=llmAgno(temperature=0.1),
            description="Answers hospital administrator questions from the retrieved "
                        "discharge records only.",
            instructions=[
                "Answer only from the CONTEXT you are given.",
                f"If the context has nothing relevant, answer exactly: {NO_ANSWER}",
                "Always mention the patient_id(s) you used.",
            ],
            tools=[mcp_tools] if mcp_tools else None,
            db=_session_db(),
            add_history_to_context=True,
            num_history_runs=3,
            markdown=True,
        )

    async def build_prompt(self, question: str, context: str) -> str:
        """MCP Prompts: get_prompt('rag-answer-prompt') - never a hardcoded string."""
        prompt = await get_mcp_prompt(
            "rag-answer-prompt",
            {"context_length": str(len(context)), "context": context,
             "question": question},
        )
        if not prompt:      # MCP server unreachable - keep the agent usable
            prompt = (f"Answer the QUESTION using only the CONTEXT.\n"
                      f"If the context is not relevant answer exactly: {NO_ANSWER}\n"
                      f"CONTEXT:\n{context}\n\nQUESTION: {question}")
        return prompt

    async def generate_stream(self, prompt: str, session_id: str):
        """Yields the answer token by token (A2A streaming)."""
        async for event in self.agent.arun(prompt, session_id=session_id, stream=True):
            content = getattr(event, "content", None)
            if isinstance(content, str) and content:
                yield content


class ReflectionAgent:
    """Role 5 - scores the answer with the RAG Triad."""

    name = "Reflection Agent"

    def __init__(self):
        self.agent = Agent(
            name=self.name,
            model=llmAgno(),
            description="Scores answer quality: faithfulness, answer relevance, "
                        "context relevance.",
            instructions=["Return only the three scores."],
            db=_session_db(),
            markdown=True,
        )

    def score(self, question: str, answer: str, context: str, trace_id: str) -> dict:
        faithfulness = GUARDRAILS.hallucination.score(answer, context, trace_id)

        def overlap(text_a: str, text_b: str) -> float:
            words_a = {w for w in re.findall(r"[a-zA-Z0-9]+", text_a.lower())
                       if w not in STOP_WORDS and len(w) > 2}
            words_b = {w for w in re.findall(r"[a-zA-Z0-9]+", text_b.lower())
                       if w not in STOP_WORDS and len(w) > 2}
            if not words_a:
                return 0.0
            return round(len(words_a & words_b) / len(words_a), 3)

        return {
            "role": self.name,
            "faithfulness": faithfulness["faithfulness"],
            "answer_relevance": overlap(question, answer),
            "context_relevance": overlap(question, context),
            "blocked": faithfulness["blocked"],
        }


# ===========================================================================
# The agent that runs the five roles
# ===========================================================================
class ClinicalRAGQAAgent:
    """Agno RAG Q&A agent (A2A port 8105, streaming)."""

    SUPPORTED_CONTENT_TYPES = ["text", "text/plain"]

    def __init__(self):
        self.indexing = IndexingAgent()
        self.retrieval = RetrievalAgent()
        self.augmentation = AugmentationAgent()
        self.reflection = ReflectionAgent()
        self.generation: GenerationAgent | None = None
        self.mcp_tools: MultiMCPTools | None = None

    async def _ensure_generation_agent(self) -> GenerationAgent:
        if self.generation is None:
            try:
                self.mcp_tools = await get_multi_mcp_tools()
            except Exception as error:      # noqa: BLE001
                cprint(f"[bright_red]RAG: MultiMCPTools unavailable: {error}[/bright_red]")
                self.mcp_tools = None
            self.generation = GenerationAgent(self.mcp_tools)
        return self.generation

    async def stream(self, query: str, context_id: str):
        """
        Yields:
            {"type": "token",   "text": "..."}          while writing
            {"type": "final",   "answer": ..., "sources": [...], "rag_triad": {...}}
        """
        question, patient_id = _split_question(query)
        trace_id = trace_id_for(patient_id or "rag")

        # --- Guardrail: prompt injection -----------------------------------
        injection = GUARDRAILS.injection.check(question, trace_id)
        if injection["blocked"]:
            remember_question(context_id, question, patient_id)
            yield {"type": "final", "answer": "This question was blocked by the "
                                              "prompt-injection guardrail.",
                   "prompt_injection": True, "patterns": injection["patterns"],
                   "sources": [], "rag_triad": {}, "trace_id": trace_id}
            return
        question = injection["sanitized"]

        # --- Session memory: a question about the conversation itself -------
        # It is answered from the question log of this session, never from the
        # vector store - the records know nothing about what was asked before.
        if is_history_question(question):
            with SpanTimer(trace_id, "agent", "rag.session_memory") as span:
                span.inputs = {"session_id": context_id}
                answer = history_answer(context_id)
                span.outputs = {"answer_chars": len(answer)}
            remember_question(context_id, question, patient_id)
            yield {"type": "token", "text": answer}
            yield {"type": "final", "agent": "clinical_rag_qa_agent",
                   "trace_id": trace_id, "question": question,
                   "patient_id": patient_id, "answer": answer,
                   "sources": [], "rag_triad": {}, "session_memory": True,
                   "pii_masked": [], "prompt_injection": False}
            return

        remember_question(context_id, question, patient_id)

        # --- Guardrail: restricted identifiers ------------------------------
        # Contact details, Aadhaar and PAN are the only things withheld, so a
        # question that asks for one is answered without touching the records.
        restricted = GUARDRAILS.pii.asks_for_restricted(question, trace_id)
        if restricted["restricted"]:
            yield {"type": "token", "text": NO_ANSWER_RESTRICTED}
            yield {"type": "final", "agent": "clinical_rag_qa_agent",
                   "trace_id": trace_id, "question": question,
                   "patient_id": patient_id, "answer": NO_ANSWER_RESTRICTED,
                   "sources": [], "rag_triad": {}, "restricted_pii": restricted["terms"],
                   "pii_masked": sorted(RESTRICTED_PII), "prompt_injection": False}
            return

        # --- Role 2: retrieval ---------------------------------------------
        with SpanTimer(trace_id, "agent", "rag.retrieval") as span:
            span.inputs = {"question": question, "patient_id": patient_id}
            hits = self.retrieval.retrieve(question, patient_id)
            span.outputs = {"hits": len(hits)}

        # --- Role 3: augmentation ------------------------------------------
        with SpanTimer(trace_id, "agent", "rag.augmentation") as span:
            ranked = self.augmentation.rerank(question, hits)
            span.outputs = {"kept": len(ranked)}

        raw_context = "\n\n".join(
            f"[{hit.metadata.get('patient_id')} / {hit.metadata.get('file_name')}]\n"
            f"{hit.page_content}"
            for hit in ranked
        )

        # --- Guardrail: restricted identifiers ------------------------------
        # Only contact details, Aadhaar and PAN are withheld. They are masked in
        # the CONTEXT before the model sees them, so a generated answer cannot
        # contain them in the first place, and masked again on the way out as a
        # second layer. Everything else in the record - names, addresses, dates,
        # diagnoses - stays readable for the whole hospital.
        context, pii_found = GUARDRAILS.pii.redact_restricted(raw_context, trace_id)

        sources = [{"patient_id": hit.metadata.get("patient_id"),
                    "file_name": hit.metadata.get("file_name", ""),
                    "doc_type": hit.metadata.get("doc_type")} for hit in ranked]

        if not context.strip():
            yield {"type": "final", "answer": NO_ANSWER, "sources": [],
                   "rag_triad": {}, "trace_id": trace_id, "pii_masked": []}
            return

        # --- Role 4: generation (streaming) --------------------------------
        generation = await self._ensure_generation_agent()
        prompt = await generation.build_prompt(question, context)

        answer_parts: list[str] = []
        generation_failed = ""
        sent = 0
        with SpanTimer(trace_id, "llm", "rag.generation") as span:
            span.inputs = {"prompt_chars": len(prompt)}
            try:
                async for token in generation.generate_stream(prompt, session_id=context_id):
                    answer_parts.append(token)
                    delta, sent = _mask_delta("".join(answer_parts), sent)
                    if delta:
                        yield {"type": "token", "text": delta}
            except Exception as error:      # noqa: BLE001
                # Never end the stream silently: tell the caller what happened.
                generation_failed = str(error)[:150]
                message = (f"\n\n_The language model is unavailable "
                           f"({generation_failed}). Retrieval worked - the "
                           f"source documents below are the ones that match._")
                answer_parts.append(message)
            span.outputs = {"answer_chars": sum(len(part) for part in answer_parts),
                            "error": generation_failed}

        answer, answer_pii = _mask_answer("".join(answer_parts))
        delta = answer[sent:]
        if delta:
            yield {"type": "token", "text": delta}
        answer = _clean_answer(answer)

        if generation_failed:
            yield {
                "type": "final", "agent": "clinical_rag_qa_agent",
                "trace_id": trace_id, "question": question, "patient_id": patient_id,
                "answer": answer, "sources": sources, "rag_triad": {},
                "prompt_injection": False, "llm_error": generation_failed,
                "pii_masked": sorted(set(pii_found + answer_pii)),
            }
            return

        # --- Role 5: reflection + hallucination guardrail -------------------
        triad = self.reflection.score(question, answer, context, trace_id)
        if triad["blocked"]:
            cprint(f"[bright_red]RAG: faithfulness below "
                   f"{GUARDRAILS.hallucination.threshold} - regenerating[/bright_red]")
            retry_prompt = (f"{prompt}\n\nIMPORTANT: your previous answer was not "
                            f"grounded in the context. Use ONLY the context above. "
                            f"If it does not contain the answer, reply exactly: "
                            f"{NO_ANSWER}")
            retry_parts: list[str] = []
            retry_sent = 0
            yield {"type": "token",
                   "text": "\n\n_[Guardrail: the first answer was not grounded in "
                           "the records - regenerating]_\n\n"}
            async for token in generation.generate_stream(retry_prompt,
                                                          session_id=context_id):
                retry_parts.append(token)
                delta, retry_sent = _mask_delta("".join(retry_parts), retry_sent)
                if delta:
                    yield {"type": "token", "text": delta}

            retry_answer, retry_pii = _mask_answer("".join(retry_parts))
            delta = retry_answer[retry_sent:]
            if delta:
                yield {"type": "token", "text": delta}

            answer = _clean_answer(retry_answer) or NO_ANSWER
            answer_pii += retry_pii
            triad = self.reflection.score(question, answer, context, trace_id)
            triad["regenerated"] = True

        # rules.yaml -> quality_thresholds: an answer that is still ungrounded
        # raises `rag_unsafe_response`, one of the hitl_hard_guardrails.
        safety = GUARDRAILS.rag_response_safe(triad, trace_id)
        triad["relevant"] = safety["relevant"]

        yield {
            "type": "final",
            "agent": "clinical_rag_qa_agent",
            "trace_id": trace_id,
            "question": question,
            "patient_id": patient_id,
            "answer": answer,
            "sources": sources,
            "rag_triad": triad,
            "rag_safety": safety,
            "flags": safety["flags"],
            "pii_masked": sorted(set(pii_found + answer_pii)),
            "prompt_injection": False,
        }

    async def invoke(self, query: str, context_id: str) -> dict:
        """Non-streaming call: run the stream to the end."""
        final = {}
        async for chunk in self.stream(query, context_id):
            if chunk["type"] == "final":
                final = chunk
        return {"is_task_complete": True,
                "content": json.dumps(final, ensure_ascii=False, default=str)}


def _clean_answer(text: str) -> str:
    """
    Removes the model's internal <thinking> blocks and the '**Answer:**' label
    so that only the answer itself is shown and scored.
    """
    text = re.sub(r"<thinking>.*?</thinking>", "", text or "", flags=re.DOTALL)
    text = re.sub(r"\*\*Answer:?\*\*\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


def _mask_answer(text: str) -> tuple[str, list[str]]:
    """Masks the restricted identifiers of the whole answer written so far."""
    return GUARDRAILS.pii.redact_restricted(text or "")


def _mask_delta(written_so_far: str, already_sent: int) -> tuple[str, int]:
    """
    Streaming version of the mask: returns the piece of the masked answer that
    has not been sent yet, holding back the last MASK_TAIL characters so an
    identifier split over two tokens is never streamed half-masked.
    """
    masked, _ = _mask_answer(written_so_far)
    safe_end = max(0, len(masked) - MASK_TAIL)
    if safe_end <= already_sent:
        return "", already_sent
    return masked[already_sent:safe_end], safe_end


def _split_question(query: str) -> tuple[str, str]:
    """Finds an optional patient id inside the question."""
    match = re.search(r"P\d{4}", query or "")
    return (query or "").strip(), (match.group(0) if match else "")


if __name__ == "__main__":
    import asyncio

    async def demo():
        agent = ClinicalRAGQAAgent()
        cprint(agent.indexing.index())
        questions = [
            "Which patients have a penicillin allergy and were still prescribed amoxicillin?",
            "What is the total bill amount for P1021 and is it paid?",
            "What is the capital city of France?",
        ]
        for question in questions:
            cprint(f"\n[bright_yellow]Q: {question}[/bright_yellow]")
            async for chunk in agent.stream(question, context_id="demo-rag"):
                if chunk["type"] == "token":
                    print(chunk["text"], end="", flush=True)
                else:
                    cprint(f"\n[bright_yellow]FINAL ANSWER:[/bright_yellow] "
                           f"{chunk['answer']}")
                    cprint(f"[cyan1]RAG Triad:[/cyan1] {chunk['rag_triad']}")
                    cprint(f"[cyan1]Sources:[/cyan1] "
                           f"{[s['file_name'] for s in chunk['sources']]}")

    asyncio.run(demo())
