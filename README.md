# MediFlow AI

MediFlow AI is a hospital discharge review app. It brings a patient's discharge letter, lab results, and bill into one case, checks them against a mock electronic health record (EHR), and shows a reviewer what needs attention before a patient summary is released. I built it as a capstone for the fictional St. Marian Regional Medical Center. All demo records are synthetic.

**See it in action** · [Demo](#demo) · [System architecture](#system-architecture) · [Run locally](#run-locally)

## Problem statement

When a patient is ready to go home, the discharge team still has to piece together what happened during the stay. The doctor’s letter may be in one file, the prescription inside a scan, and the allergy history in another system. A discharge letter can have every required field filled in and still contain a medication that conflicts with the patient’s record.

The team needs to know which details agree, which ones need a second look, and what the patient should actually take home. That is the workflow I set out to build.

## What I built

I built a six-agent Python application with a Streamlit workspace for the reviewer and a Gradio interface for running a complete case. A reviewer can open the original paperwork, inspect extracted fields, see the rule behind a finding, edit the record, and rerun validation. The app can stream a plain-English discharge summary, export it as a PDF, and answer questions with references to the files it retrieved.

The six Streamlit pages follow the work a reviewer does. **Documents** shows what arrived. **Safety check** shows completeness, conflicts, and risk. **Review** records corrections and decisions. **Summary** generates the patient handout. **Ask** searches the records. **Heat map** shows risk across the synthetic cases.

## How it works

1. **Collect the paperwork.** Files share a patient ID such as `P1019`. The reviewer selects a bundled case or uploads a letter, lab report, and bill. In the full Gradio workflow, the Monitor first asks the clinical tools server to scan the configured input folder.
2. **Build a structured record.** The Extractor combines model output with parsed document fields, including medication names, strengths, and frequencies. The Normalizer separately translates the discharge note and expands abbreviations. The validator receives the extracted record.
3. **Check the record.** The Validator checks required fields and compares the case with the mock EHR. Checks include prescription–allergy conflicts, medication omissions, missing follow-up, and billing status. The analytics service scores the findings using weights and blocking rules from YAML.
4. **Review the decision.** The dashboard shows the risk level and the rule that fired. A reviewer can correct a value or medication row, rerun the check, and record an approval, edit request, or rejection. The release gate holds High-risk or blocked cases pending approval.
5. **Produce the handout or inspect the evidence.** The Summary agent streams five sections covering the stay, medicines, labs, bill, and next steps. The reviewer can download the summary PDF and the HTML or JSON audit report. For a specific question, the separate Q&A workflow retrieves passages and displays the source files alongside its answer.

## Demo

The Streamlit walkthrough follows two synthetic patients. P1019 clears validation and gets a discharge summary. P1016 has a medication–allergy conflict, so the dashboard puts the summary on hold.

![Looping walkthrough of summary generation, an allergy conflict, and document Q&A in MediFlow AI](docs/demo/mediflow-ai-preview.gif)

### 1. Validate a case and generate the summary

The EHR comparison returns zero findings for **P1019**. The reviewer generates the discharge summary and can download a patient-facing PDF or an audit report in HTML or JSON.

![P1019 summary showing medicines, follow-up instructions, and PDF, HTML, and JSON downloads](docs/demo/05-summary-and-exports.png)

<details>
<summary>See the input documents, validation result, and generated summary</summary>

![Patient document viewer with the available discharge paperwork](docs/demo/01-document-viewer.png)

![Original synthetic paperwork opened for inspection](docs/demo/02-original-paperwork.png)

![P1019 safety check showing Low risk and zero EHR findings](docs/demo/03-clean-validation.png)

![Generated patient discharge summary for P1019](docs/demo/04-discharge-summary.png)

</details>

### 2. Flag an allergy conflict and hold the summary

The prescription for **P1016** lists amoxicillin. The mock EHR lists a penicillin allergy. The validator names the rule, raises a critical finding, and marks the case High risk. The reviewer starts a note, and the summary stays on hold.

![P1016 safety check highlighting the prescription and allergy conflict](docs/demo/06-allergy-conflict.png)

<details>
<summary>See the review form and the summary on hold</summary>

![Human review form for the flagged discharge](docs/demo/07-human-review.png)

![Summary generation on hold for P1016](docs/demo/08-summary-on-hold.png)

</details>

### 3. Ask a question and check the sources

The reviewer asks, “What allergy is documented for this patient?” The assistant answers **penicillin** and lists the lab report and discharge letter it retrieved.

![Penicillin allergy answer for P1016 with source labels for the lab report and discharge letter](docs/demo/09-records-qa.png)

The full recording includes the review note and the Q&A prompt being typed. [Open the 50-second walkthrough (MP4)](docs/demo/mediflow-ai-demo.mp4)

## System architecture

There are **six independently addressable agent services** and a separate ADK host. The host coordinates the full Gradio pipeline. Streamlit calls the relevant agents directly over the Agent2Agent protocol (A2A), which is why the dashboard can run without the host or Monitor. The agents access shared tools and prompts over the Model Context Protocol (MCP).

```mermaid
flowchart TD
    UI["Streamlit reviewer dashboard"]
    Host["Gradio and Google ADK host"]
    Monitor["Monitor · Google ADK"]
    Graphs["Extractor, Normalizer, Validator · LangGraph"]
    Summary["Summary generator · Google ADK"]
    QA["Records Q&A · Agno"]
    Clinical["Clinical MCP server"]
    Analytics["Analytics MCP server"]
    Docs[("Discharge letters, labs, bills")]
    EHR["Mock EHR · FastAPI"]
    Index[("FAISS vector index")]
    Sessions[("SQLite sessions")]

    Host -->|A2A file inventory| Monitor
    Host -->|A2A case processing| Graphs
    UI -->|A2A safety check| Graphs
    Host -->|A2A| Summary
    UI -->|A2A| Summary
    Host -->|A2A| QA
    UI -->|A2A| QA
    Monitor -->|MCP Roots and Tools| Clinical
    Graphs --> Clinical
    Graphs -->|Validator risk scoring| Analytics
    UI -->|Heat map tool| Analytics
    Summary --> Clinical
    QA -->|Answer prompt| Clinical
    Clinical --> Docs
    Clinical --> EHR
    Analytics --> EHR
    Docs -->|Chunk and embed| Index
    QA -->|Similarity search| Index
    QA --> Sessions
```

### Agent services

| Service | Framework | Port | Responsibility |
|---|---|---:|---|
| [Discharge Monitor](discharge_ai/agents/monitor/agent.py) | Google ADK | 8103 | Calls the watcher on request and returns a file inventory. MCP Roots supplies the input directory. |
| [Clinical Extractor](discharge_ai/agents/extractor/agent.py) | LangGraph | 8100 | Harvests documents, loads the extraction prompt, and merges model output with parsed fields. |
| [Clinical Normalizer](discharge_ai/agents/normalizer/agent.py) | LangGraph | 8102 | Translates the discharge note, expands abbreviations, and estimates translation confidence. |
| [Clinical Validator](discharge_ai/agents/validator/agent.py) | LangGraph | 8101 | Checks completeness, calls both MCP servers, routes the case, and requests an audit report. |
| [Summary Generator](discharge_ai/agents/summary/agent.py) | Google ADK | 8104 | Checks release eligibility and streams the patient handout one section at a time. |
| [Records Q&A](discharge_ai/agents/rag_qa/agent.py) | Agno | 8105 | Coordinates indexing, retrieval, reranking, generation, and reflection for document questions. |

The [ADK host](discharge_ai/host/host_agent.py) discovers these services through their Agent Cards at `/.well-known/agent.json`. Agent requests carry the shared `X-Agent-Auth-Token` header. The [Streamlit entry point](discharge_ai/dashboard/streamlit_app.py) runs on port `8501` and the [Gradio entry point](discharge_ai/host/app.py) runs on `8083`.

### Tech stack

The local demo uses two models for different jobs. The embedding model converts text into vectors so FAISS can find passages related to a question. The generation model uses the selected passages to draft the answer.

```mermaid
flowchart LR
    Documents["Document passages"] --> Embed["Gemini Embedding"]
    Embed -->|Index passage vectors| Store[("FAISS")]
    Question["Reviewer question"] --> Query["Gemini Embedding"]
    Query -->|Search by question vector| Store
    Store -->|Candidate passages| Rank["Keyword reranking"]
    Rank -->|Selected text| Generate["Gemini Flash-Lite via Agno"]
    Generate --> Answer["Streamed answer with source files"]
```

| Component | Technology | How it is used |
|---|---|---|
| Agent execution | Python, LangGraph, Google ADK, Agno | LangGraph defines the extraction, normalization, and validation steps. ADK handles monitoring, orchestration, and summary generation. Agno powers the Q&A workflow. |
| Service communication | A2A SDK, FastMCP, MCP Python SDK | A2A handles discovery, task calls, and streaming. Two MCP endpoints expose clinical tools and analytics over Streamable HTTP. |
| Generation and embeddings | Gemini, LiteLLM, LangChain | The Windows setup uses `gemini-3.1-flash-lite` for generation and `gemini-embedding-001` for search vectors with one API key. The provider adapter also supports Amazon Bedrock with Nova Lite and Titan Text Embeddings. |
| Retrieval and persistence | FAISS (CPU), SQLite, local files | FAISS stores document vectors. SQLite stores Q&A session data and question history. Documents, reviewer decisions, audit reports, and traces are stored on disk. |
| Clinical data and policy | FastAPI, Uvicorn, YAML | The mock EHR serves synthetic records on port `8050`. YAML defines required fields, risk weights, blocking flags, and prompt templates. |
| UI and reporting | Streamlit, Gradio, fpdf2 | The reviewer dashboard and orchestrator expose the workflows. HTML and JSON capture audit details. PDF is the patient-facing export. |
| Observability | JSONL, optional Langfuse | Instrumented operations write local spans. Langfuse export can be configured with project credentials. |

### How MCP is used

The [clinical server](discharge_ai/mcp_servers/primary_server.py) exposes `/clinicaltools` on port `8200`. The [analytics server](discharge_ai/mcp_servers/secondary_server.py) exposes `/analyticstools` on `8201` for risk scoring, population benchmarks, and the heat map.

| MCP primitive | Example in this project |
|---|---|
| Tools | The Validator calls the clinical rules engine, EHR validation tool, and analytics risk scorer. |
| Resources | The clinical server exposes validation rules, report templates, and patient document resources. |
| Prompts | The Extractor, Summary, and Q&A workflows fetch named prompt templates. |
| Roots | The watcher asks the client for its declared roots and checks file paths against the allowed directory. It falls back to the configured input root when the client supplies none. |
| Sampling | The language bridge asks the client to run a model request when translating a note. |
| Elicitation | The rules engine requests missing fields. The client can return a correction, decline the request, or cancel it. |

### Engineering decisions

- **Make findings explainable.** The model extracts information and writes prose. Explicit rules compare the structured fields and determine which discrepancies to flag. An audit report includes the SHA-256 fingerprint of the rules file, so a reviewer can identify the policy version behind a result. [Clinical logic](discharge_ai/mcp_servers/clinical_logic.py) · [Rules](configs/rules.yaml)
- **Keep source documents available during Q&A.** The retrieval-augmented generation (RAG) pipeline splits records into 1,000-character passages with 200-character overlap. It retrieves up to six candidates from FAISS, reranks them by keyword relevance, and keeps up to four for the answer. Each passage carries its patient ID and filename. [Indexing](discharge_ai/agents/rag_qa/vector_store.py) · [Retrieval and generation](discharge_ai/agents/rag_qa/agent.py)
- **Keep the review decision separate from the generated text.** Reviewer decisions persist on disk. The dashboard and Summary agent consult a shared release function, so the recorded decision can affect a later request. [Release logic](discharge_ai/common/hitl.py)

## Run locally

### Windows with Gemini

The recorded setup uses **Python 3.13**, native PowerShell, and one Gemini API key for both generation and embeddings. Run these commands from the repository root. The sample records and mock EHR ship with the project.

1. Create the environment and open the local configuration file.

   ```powershell
   python -m venv venv
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   notepad .env
   ```

2. Set `MODEL_PROVIDER=gemini` and enter your own `GEMINI_API_KEY` in `.env`. Keep the key local. The model names can be overridden with `GEMINI_CHAT_MODEL` and `GEMINI_EMBEDDING_MODEL`. [Get a Gemini API key](https://aistudio.google.com/apikey) · [Model adapter](discharge_ai/common/llm.py)

3. Check both model calls, then start the dashboard.

   ```powershell
   .\venv\Scripts\python.exe -m discharge_ai.common.llm
   powershell -NoProfile -ExecutionPolicy Bypass -File .\run_windows.ps1 -DashboardOnly
   ```

4. Open [Streamlit](http://127.0.0.1:8501), select **P1019**, and run the safety check. Open **Summary** to generate the handout. Repeat with **P1016** to reproduce the allergy finding. Keep the launcher terminal open. Press **Ctrl+C** to stop its services.

To run all 11 services, stop the dashboard-only launcher first, then run the following command and open [Gradio](http://127.0.0.1:8083). Dashboard-only mode starts nine services and skips Gradio and the Monitor.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_windows.ps1
```

<details>
<summary>Linux setup and verification commands</summary>

The Bash launcher uses the Linux `ss` command for port checks. From the repository root, create the environment and set the same Gemini settings in `.env`.

```bash
python3 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
# Edit .env and enter your Gemini API key before continuing.
./venv/bin/python -m discharge_ai.common.llm
bash run_all.sh
bash run_all.sh status
```

With the full stack running, the integration script exercises service ports, MCP primitives, Agent Cards, sample cases, streaming, and guardrails. The model-backed checks make API calls. Read the per-check results in the terminal.

```bash
./venv/bin/python -m discharge_ai.verify_system
bash run_all.sh stop
```

On Windows, run the same integration checks in a second PowerShell terminal with `.\venv\Scripts\python.exe -m discharge_ai.verify_system`.

</details>

## Data and repository guide

Each case uses the same ID in the filenames and mock EHR. For example, `P1019_thomas_wright.txt`, `P1019_labs.txt`, and `P1019_bill.json` belong to one case. The bundled examples include English, Spanish, Hindi, German, French, and Dutch records.

| Location | Contents |
|---|---|
| [Data/incoming](Data/incoming) | Synthetic source documents grouped into `doctor_reports`, `lab_reports`, and `bills`. |
| [mock_ehr/data.py](mock_ehr/data.py) and [EHR API](discharge_ai/ehr_server/server.py) | Reference demographics, allergies, medications, labs, care plans, and guidelines for cross-checking. |
| [configs](configs) | Clinical rules, prompt templates, MCP endpoints, and A2A service addresses. |
| [discharge_ai](discharge_ai) | Agent implementations, UI entry points, MCP servers, shared model adapter, release gate, and integration checks. |
| [docs/demo](docs/demo) | Screenshots and video captured from the dashboard. |

**Adding a case.** Start filenames with a patient ID in the form `P1234`. TXT and JSON are read directly. PDF, PNG, JPG, and JPEG use a matching text sidecar such as `P1234_labs.pdf.ocr.txt`. On upload, the app can run Poppler’s `pdftotext` for text PDFs or Tesseract for images when those tools are installed. Supply a sidecar for scanned PDFs. DOCX ingestion is currently unsupported. Add a matching synthetic EHR entry to exercise cross-validation. [Document reader and uploader](discharge_ai/common/documents.py)

**Runtime files.** The application writes audit reports to `data/output/`, traces to `data/reports/langfuse_traces.jsonl`, vector indexes to `data/vector_db/`, and SQLite databases to `data/sessions/`. The input directory is spelled `Data/incoming/`, which matters on case-sensitive filesystems.

## Project status and limitations

The recording demonstrates local review, generation, export controls, and document Q&A on synthetic cases. The project is a portfolio prototype for exploring discharge workflows. Several implementation details matter when interpreting a result.

- **Release policy.** The Validator routes Medium-risk cases to review, but the shared release function can still allow an unblocked Medium-risk case without a recorded approval. An EHR outage can also leave the risk scorer with an empty findings list. A clinical deployment would need consistent review enforcement and an explicit hold when verification fails.
- **Answer verification.** Q&A streams text before its groundedness check finishes. It can retry a weak answer, and text can still be returned after a failed retry. Patient-filtered search also falls back to a broader search if it finds no matches. Source labels help the reviewer check both the evidence and the patient ID.
- **Privacy and tracing.** Q&A masks selected identifiers. The local files, exports, and shared service token are designed for a synthetic demo. Trace IDs are generated at several stages, so a single ID does not reliably reconstruct an entire case across services.
