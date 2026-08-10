# Agentic AI System for Automated Discharge Summaries

Capstone implementation for **St. Marian Regional Medical Center**.

Six AI agents built on **three frameworks** (LangGraph, Google ADK, Agno) talk to each
other over the **A2A protocol** and to **two MCP servers** that expose all **six MCP
primitives**, with **Responsible-AI guardrails**, **LangFuse tracing**, a **Gradio**
orchestrator UI and a six-page **Streamlit HITL dashboard**.

---

## 1. Quick start

```bash
cd ~/Desktop/Capstone_project

python3 -m venv venv
./venv/bin/pip install -r requirements.txt

./run_all.sh              # starts all 11 services
./run_all.sh status       # shows which ports are up
./run_all.sh stop         # stops everything
```

Then open:

| UI | URL |
|---|---|
| Host Orchestrator (Gradio) | http://127.0.0.1:8083 |
| HITL Dashboard (Streamlit) | http://127.0.0.1:8501 |

Check the whole system against the requirements:

```bash
./venv/bin/python -m discharge_ai.verify_system
```

Demo scripts you can run one by one:

```bash
./venv/bin/python -m discharge_ai.mcp_servers.mcp_demo_client   # all 6 MCP primitives
./venv/bin/python -m discharge_ai.agents.extractor.agent        # LangGraph extraction
./venv/bin/python -m discharge_ai.agents.normalizer.agent       # MCP Sampling
./venv/bin/python -m discharge_ai.agents.validator.agent        # MCP Elicitation
./venv/bin/python -m discharge_ai.agents.monitor.agent          # MCP Roots (ADK)
./venv/bin/python -m discharge_ai.agents.summary.agent          # streaming summary
./venv/bin/python -m discharge_ai.agents.rag_qa.agent           # 5-role Agno RAG
./venv/bin/python -m discharge_ai.host.host_agent               # full A2A pipeline
```

---

## 2. Architecture

```
USER LAYER          Streamlit HITL Dashboard :8501
                                |
ORCHESTRATOR        Host Orchestrator (Google ADK) - Gradio UI :8083
                                |  A2A protocol (X-Agent-Auth-Token)
        +-----------------------+-----------------------+
        |                       |                       |
A2A AGENTS                                                     
  LangGraph                   Google ADK                Agno
  Extractor  :8100            Monitor  :8103            RAG Q&A :8105 [STREAM]
  Validator  :8101            Summary  :8104 [STREAM]
  Normalizer :8102
        |                       |                       |
        +-----------------------+-----------------------+
                                |  MCP streamable-HTTP
        +-----------------------+-----------------------+
        |                       |                       |
MCP SERVERS + EHR
  Primary Clinical Tools :8200/clinicaltools     Mock EHR (FastAPI) :8050
  Secondary Analytics    :8201/analyticstools

DATA / STORAGE
  Data/incoming (MCP Roots)   data/vector_db (FAISS)   data/reports (LangFuse spans)
```

---

## 3. Folder structure

```
discharge_ai/
├── common/                    shared building blocks
│   ├── config.py              paths, ports, YAML/JSON config loaders
│   ├── documents.py           reads .txt / .json / .pdf+OCR / .png+OCR
│   ├── llm.py                 LiteLLM + LangChain + Agno + ADK model gateway
│   ├── mcp_client.py          MCP client + sampling / roots / elicitation callbacks
│   ├── guardrails.py          PII, injection, hallucination, toxicity, HITL
│   └── tracing.py             LangFuse spans + local JSONL audit trail
├── ehr_server/server.py       Mock EHR REST API                       :8050
├── mcp_servers/
│   ├── primary_server.py      6 tools + resources + prompts + sampling
│   │                          + elicitation + roots                   :8200
│   ├── secondary_server.py    risk score, benchmarks, heatmap         :8201
│   ├── clinical_logic.py      parsing, completeness, cross-validation, risk
│   └── mcp_demo_client.py     proves all six primitives
├── agents/
│   ├── a2a_common.py          AgentCard, auth middleware, A2A client helpers
│   ├── adk_common.py          ADK Runner helpers
│   ├── extractor/             LangGraph                               :8100
│   ├── validator/             LangGraph                               :8101
│   ├── normalizer/            LangGraph                               :8102
│   ├── monitor/               Google ADK                              :8103
│   ├── summary/               Google ADK, streaming                   :8104
│   └── rag_qa/                Agno, streaming, FAISS + SQLite         :8105
├── host/                      ADK host agent + Gradio UI              :8083
├── dashboard/streamlit_app.py HITL dashboard, 6 pages                 :8501
├── templates/                 HTML audit report template
└── verify_system.py           35 automated requirement checks
```

Each agent folder holds the same three files:
`agent.py` (the framework agent), `agent_executor.py` (the A2A executor) and
`__main__.py` (the A2A server with its AgentCard).

---

## 4. MCP primitives - where each one lives

| Primitive | Implemented in | Key API |
|---|---|---|
| Tools | `mcp_servers/primary_server.py` (6 tools) + `secondary_server.py` (3 tools) | `@mcp.tool()` |
| Resources | `primary_server.py` - 4 static + 2 templates | `@mcp.resource()`, `TextResource`, `FileResource` |
| Prompts | `primary_server.py` - the 5 templates of `configs/prompts.yaml` | `@mcp.prompt()` |
| Sampling | `medical_lang_bridge_tool` -> `common/mcp_client.sampling_callback` | `ctx.session.create_message()`, `ModelPreferences` |
| Elicitation | `clinical_rules_engine_tool` -> `common/mcp_client.elicitation_callback` + dashboard page 3 | `ctx.elicit()`, `ElicitResult` (accept / decline / cancel) |
| Roots | `clinical_watcher_tool` -> `common/mcp_client.list_roots_callback` | `ctx.session.list_roots()`, `Path.relative_to()` |

The server never owns an LLM: for Sampling it asks the calling agent, which routes the
request to Nova Lite or Command R+ through LiteLLM based on the server's model hints.

---

## 5. Agents

| Agent | Framework | Port | MCP primitives | A2A mode |
|---|---|---|---|---|
| Discharge Monitor | Google ADK | 8103 | Tools + Roots | non-streaming |
| Clinical Extractor | LangGraph | 8100 | Tools + Resources + Prompts | non-streaming |
| Clinical Normalizer | LangGraph | 8102 | Tools + Sampling + Prompts | non-streaming |
| Clinical Validation | LangGraph | 8101 | Tools + Elicitation + Resources | non-streaming |
| Discharge Summary Generator | Google ADK | 8104 | Tools + Prompts | **STREAMING** |
| Clinical RAG Q&A | Agno | 8105 | MultiMCPTools + Prompts | **STREAMING** |
| Host Orchestrator | Google ADK | 8083 | A2A client | client |

Every agent publishes its AgentCard at `GET /.well-known/agent.json` and requires the
shared secret header `X-Agent-Auth-Token` on all other routes (discovery stays open).

The five Agentic RAG roles (all Agno) live in `agents/rag_qa/agent.py`:
Indexing, Retrieval, Augmentation, Generation (prompt fetched with
`get_prompt("rag-answer-prompt")`) and Reflection (RAG Triad).

---

## 6. Validation rules

Completeness (`configs/rules.yaml`): the discharge letter is checked against
`mandatory_clinical_fields`, the prescription table against
`mandatory_prescription_fields`, and the lab report and bill against
`mandatory_lab_report_fields` / `mandatory_bill_fields` — the last two only for a patient
who actually has that document.

`blocking_fields` (spec Table 3) says which gaps stop a discharge outright: the summary
is never generated and HITL must intervene. Everything else that is empty is scored with
`missing_mandatory_field` (the soft demographic gaps `missing_address` and
`missing_gender` carry their own smaller weight) and triggers an **MCP elicitation** to
the reviewer. A prescription row missing one of its four blocking columns
(`medicine_name`, `strength`, `frequency`, `route`) raises
`incomplete_prescription_fields`, one of the `hitl_hard_guardrails`; a missing remark or
quantity is a scored gap, not a stop.

Cross-validation against the Mock EHR:

| Rule | Severity | Action |
|---|---|---|
| `med_omission_check` | Warning | flag for review |
| `allergy_contradiction_check` | Critical | block discharge |
| `diagnosis_mismatch_check` | Warning | flag for review |
| `follow_up_missing_check` | Critical | block discharge |
| `lab_follow_up_mismatch_check` | Warning | flag for review |
| `discharge_approval_check` | Critical | block discharge |
| `bill_settlement_check` | Critical | block discharge |
| `prescription_completeness_check` | Critical | block discharge |
| `high_risk_med_counseling_check` | Warning | flag for review |
| `service_line_check` | Critical | block discharge |

The risk score adds the per-flag weights of `rules.yaml -> risk_scoring_matrix.weights`;
any flag in `hitl_hard_guardrails` (or any "Block discharge" rule) forces human review
whatever the score is. The tiers come from `risk_scoring_matrix.thresholds`
(`low_max: 2`, `medium_max: 8`) and the wording of the recommendation from
`reporting.recommendations`.

Only a case in the `auto_approve` tier (score <= `low_max`, no blocking rule) is released
automatically. Medium cases carry the recommendation "Edit" and always go to the HITL
dashboard, so the decision and the recommendation can never contradict each other.

Every audit report stamps `rules_version`, the SHA-256 of `configs/rules.yaml`, so a
decision can be reproduced against the exact rule set that produced it.

**Summary release gate** (`common/hitl.py`): a blocked or High-risk case only gets a
discharge summary after the reviewer records **Approve** on the HITL Corrections page.
A **Reject** withdraws the summary permanently — both the dashboard and the Summary
Generator Agent refuse the request.

**Restricted identifiers in the Q&A**: the assistant is open to the whole hospital, so
the clinical record can be read in full — names, addresses, diagnoses, medicines, bills.
Three identifiers are the exception: **contact details, the Aadhaar number and the PAN
number**. They are replaced with `[REDACTED_*]` in the retrieved context *before* the
model sees it and again on the answer, and a question that asks for one is answered with
*"I don't know — this data is not provided in the data"* without touching the records.

**Session memory**: the Q&A keeps the questions of one conversation in SQLite
(`data/sessions/rag_question_log.db`), so "what was my previous question?" is answered
from that log rather than from the vector store.

---

## 7. Test patients

| Patient | Language / format | What it exercises | Expected outcome |
|---|---|---|---|
| P1019 | English `.txt` / `.json` | the clean happy path | **AUTO_APPROVED**, risk Low |
| P1020 | Spanish `.pdf` + OCR | Spanish labels, OCR sidecar, elicitation for the missing address | **HITL**, risk Medium |
| P1021 | Hindi `.json` | MCP Sampling translation, missing follow-up, unpaid bill | **HITL**, risk High |
| P1022 | Dutch `.png` + OCR | allergy contradiction (Penicillin vs Amoxicilline) | **HITL**, blocked |
| P1023 | English `.png` + OCR | clean OCR case | **AUTO_APPROVED** |
| P1024 | Dutch `.txt` | allergy contradiction + missing demographics | **HITL**, blocked |

---

## 8. Responsible AI and observability

| Guardrail | Trigger | Action |
|---|---|---|
| `PIIRedactor` | contact details, Aadhaar, PAN in the Q&A; the full set (name, address, date of birth, MRN) for logs and exports | masked in the RAG context and answer; a question asking for one is refused |
| `HallucinationChecker` | RAG answer below `quality_thresholds.rag_groundedness_min` (LLM-as-judge) | blocked, regenerated once |
| `RAGSafetyGate` | still ungrounded after the retry | `rag_unsafe_response` (hard guardrail) |
| `PromptInjectionGuard` | injection patterns in a user question | rejected and logged |
| `ToxicityFilter` | unsafe wording in clinical instructions | filtered out |
| `GuardrailManager` | `risk_level=High` or `discharge_blocked=True` | mandatory HITL review |
| Summary release gate | reviewer rejected, or blocked case without an approval | no discharge summary is generated |

Every agent step, MCP tool call, LLM generation, sampling event, elicitation event and
guardrail check is written as a span to `data/reports/langfuse_traces.jsonl` and, when
the LangFuse keys in `.env` are valid, to the LangFuse cloud project. One end-to-end
`trace_id` per discharge case is passed between all agents.

---

## 9. Configuration

| File | Purpose |
|---|---|
| `.env` | AWS Bedrock credentials, model ids, A2A shared secret, LangFuse keys |
| `configs/rules.yaml` | mandatory fields, normalization standards, clinical policies, risk matrix, quality thresholds, reporting and business rules (read through `common/rules.py`) |
| `configs/prompts.yaml` | the 5 MCP prompt templates |
| `configs/agent_config.yaml` | agent / framework / port wiring |
| `configs/mcpservers.json` | MCP server URLs for the multi-server client |
| `configs/a2a_servers.json` | remote A2A agent addresses for the host |

Models: **AWS Bedrock Nova Lite** (primary) with **Cohere Command R+** as fallback,
both through **LiteLLM**; **Titan** embeddings for the FAISS index.

---

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `address already in use` | `./run_all.sh stop`, or `ss -ltnp \| grep 81` to find the process |
| `[LLM unavailable: ...]` in an answer | the lab Bedrock credentials in `.env` expired |
| Elicitation always answers `decline` | that is correct for an unattended run; answer it on dashboard page 3 |
| FAISS index is stale after adding documents | `./venv/bin/python -m discharge_ai.agents.rag_qa.vector_store` rebuilds it |
| A2A call returns 401 | the caller did not send `X-Agent-Auth-Token` (see `.env`) |
