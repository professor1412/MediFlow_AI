"""
discharge_ai/common/tracing.py
==============================

LangFuse observability (spec section 7.2).

Every agent, MCP tool call, LLM generation, sampling / elicitation event and
guardrail check is written as one span. Spans are always appended to the local
file data/reports/langfuse_traces.jsonl, and - when LangFuse keys are present
in .env - they are also sent to the LangFuse cloud project.

Usage:
    from discharge_ai.common.tracing import trace_id_for, log_span

    trace_id = trace_id_for("P1019")
    log_span(trace_id, "agent", "clinical_extractor_agent",
             inputs={"patient_id": "P1019"}, outputs={"fields": 17})
"""

import json
import os
import time
import uuid
from datetime import datetime

from discharge_ai.common.config import REPORTS_DIR

TRACE_LOG_FILE = REPORTS_DIR / "langfuse_traces.jsonl"

LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip('"')
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "").strip('"')
LANGFUSE_BASE_URL = os.getenv("LANGFUSE_BASE_URL", "https://us.cloud.langfuse.com").strip('"')

_langfuse_client = None


def get_langfuse():
    """Returns a LangFuse client, or None when keys / package are missing."""
    global _langfuse_client
    if _langfuse_client is not None:
        return _langfuse_client
    if not (LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY):
        return None
    try:
        from langfuse import Langfuse

        _langfuse_client = Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_BASE_URL,
        )
        return _langfuse_client
    except Exception as error:      # noqa: BLE001
        print(f"[tracing] LangFuse disabled: {error}")
        return None


def trace_id_for(patient_id: str) -> str:
    """One end-to-end trace id per discharge case (passed between all agents)."""
    return f"{patient_id}-{uuid.uuid4().hex[:8]}"


def log_span(
    trace_id: str,
    span_type: str,
    name: str,
    inputs: dict | None = None,
    outputs: dict | None = None,
    duration_ms: float | None = None,
    error: str | None = None,
) -> dict:
    """
    Writes one span. span_type is one of:
    agent | tool | llm | sampling | elicitation | guardrail | error
    """
    span = {
        "trace_id": trace_id,
        "span_type": span_type,
        "name": name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
        "inputs": inputs or {},
        "outputs": outputs or {},
        "error": error,
    }

    # 1. always keep a local copy so the audit trail works without the cloud
    with open(TRACE_LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(span, ensure_ascii=False, default=str) + "\n")

    # 2. send to LangFuse when it is configured
    client = get_langfuse()
    if client is not None:
        try:
            from langfuse.types import TraceContext

            # Every span of one discharge case joins the same LangFuse trace
            client.create_event(
                trace_context=TraceContext(trace_id=langfuse_trace_id(trace_id)),
                name=f"{span_type}:{name}",
                input=span["inputs"],
                output=span["outputs"],
                metadata={"case_trace_id": trace_id, "span_type": span_type,
                          "duration_ms": span["duration_ms"]},
                level="ERROR" if error else "DEFAULT",
                status_message=error,
            )
        except Exception as lf_error:      # noqa: BLE001
            print(f"[tracing] could not send span to LangFuse: {lf_error}")

    return span


def langfuse_trace_id(trace_id: str) -> str:
    """
    LangFuse needs a 32 character hex id. We derive one from our readable
    case trace id ('P1019-4f2a1c3d') so both always point at the same trace.
    """
    from hashlib import md5

    return md5(trace_id.encode("utf-8")).hexdigest()


class SpanTimer:
    """
    Small helper so any block of code can be timed and traced:

        with SpanTimer(trace_id, "tool", "clinical_watcher_tool") as span:
            span.inputs = {"patient_id": patient_id}
            ...
            span.outputs = {"files": 3}
    """

    def __init__(self, trace_id: str, span_type: str, name: str):
        self.trace_id = trace_id
        self.span_type = span_type
        self.name = name
        self.inputs: dict = {}
        self.outputs: dict = {}
        self._start = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        duration_ms = (time.perf_counter() - self._start) * 1000
        log_span(
            self.trace_id,
            self.span_type,
            self.name,
            inputs=self.inputs,
            outputs=self.outputs,
            duration_ms=duration_ms,
            error=str(exc_value) if exc_value else None,
        )
        return False        # never swallow the exception


def read_trace(trace_id: str) -> list[dict]:
    """All spans of one trace, used by the HITL dashboard audit trail."""
    if not TRACE_LOG_FILE.exists():
        return []
    spans = []
    with open(TRACE_LOG_FILE, "r", encoding="utf-8") as file:
        for line in file:
            try:
                span = json.loads(line)
            except json.JSONDecodeError:
                continue
            if span.get("trace_id") == trace_id:
                spans.append(span)
    return spans


def langfuse_trace_url(trace_id: str) -> str:
    """Clickable LangFuse link shown on the dashboard pages."""
    client = get_langfuse()
    if client is not None:
        try:
            return client.get_trace_url(trace_id=langfuse_trace_id(trace_id))
        except Exception:      # noqa: BLE001
            pass
    return f"{LANGFUSE_BASE_URL}/traces?search={trace_id}"


if __name__ == "__main__":
    from rich import print as cprint

    test_trace = trace_id_for("P1019")
    with SpanTimer(test_trace, "tool", "demo_tool") as span:
        span.inputs = {"patient_id": "P1019"}
        span.outputs = {"ok": True}
    cprint("[cyan1]Spans written:[/cyan1]", read_trace(test_trace))
    cprint("[cyan1]LangFuse link:[/cyan1]", langfuse_trace_url(test_trace))
