"""
discharge_ai/mcp_servers/secondary_server.py
============================================

SECONDARY MCP SERVER - "Analytics Server"
    http://127.0.0.1:8201/analyticstools   (streamable-http)

Only the Tools primitive (spec Table 8). It exists so that the agents connect
to TWO MCP servers at the same time (multi-server MCP connectivity).

    calculate_risk_score      - composite discharge risk score
    get_population_benchmarks - readmission rates / benchmarks
    generate_risk_heatmap     - risk heat map over all patients

Run:
    python -m discharge_ai.mcp_servers.secondary_server
"""

import json
from typing import Annotated

import httpx
from mcp.server.fastmcp import FastMCP
from rich import print as cprint

from discharge_ai.common.config import HOST_IP, MOCK_EHR_URL, PORT_MCP_SECONDARY
from discharge_ai.common.documents import list_patient_ids, read_patient_file_texts
from discharge_ai.common.rules import weight_for
from discharge_ai.common.tracing import SpanTimer
from discharge_ai.mcp_servers.clinical_logic import (
    completeness_flags,
    cross_validate,
    merge_records,
    parse_document,
    score_risk,
)

mcp = FastMCP(
    name="Analytics Server",
    instructions="Secondary MCP server with the discharge analytics tools: "
                 "risk score, population benchmarks and risk heatmap.",
    port=PORT_MCP_SECONDARY,
    host=HOST_IP,
    stateless_http=False,
    streamable_http_path="/analyticstools",
    warn_on_duplicate_tools=True,
)

# Readmission benchmarks of the hospital network (simulated analytics data)
POPULATION_BENCHMARKS = {
    "E11.9": {"diagnosis": "Type 2 Diabetes Mellitus", "readmission_rate_30d": 0.14,
              "average_length_of_stay_days": 3.6, "national_benchmark": 0.16},
    "I10": {"diagnosis": "Essential Hypertension", "readmission_rate_30d": 0.09,
            "average_length_of_stay_days": 2.8, "national_benchmark": 0.11},
    "I50.9": {"diagnosis": "Congestive Heart Failure", "readmission_rate_30d": 0.22,
              "average_length_of_stay_days": 5.4, "national_benchmark": 0.23},
    "I21.9": {"diagnosis": "Acute Myocardial Infarction", "readmission_rate_30d": 0.18,
              "average_length_of_stay_days": 4.9, "national_benchmark": 0.19},
    "J18.9": {"diagnosis": "Pneumonia", "readmission_rate_30d": 0.16,
              "average_length_of_stay_days": 4.2, "national_benchmark": 0.17},
    "J45.909": {"diagnosis": "Asthma exacerbation", "readmission_rate_30d": 0.08,
                "average_length_of_stay_days": 2.4, "national_benchmark": 0.10},
    "J44.9": {"diagnosis": "COPD exacerbation", "readmission_rate_30d": 0.20,
              "average_length_of_stay_days": 4.6, "national_benchmark": 0.21},
    "N39.0": {"diagnosis": "Urinary tract infection", "readmission_rate_30d": 0.07,
              "average_length_of_stay_days": 2.2, "national_benchmark": 0.09},
}

DEFAULT_BENCHMARK = {"diagnosis": "Not benchmarked", "readmission_rate_30d": 0.12,
                     "average_length_of_stay_days": 3.5, "national_benchmark": 0.13}


async def _validate_patient(patient_id: str, record: dict | None = None) -> dict:
    """
    Small helper: parse the documents and cross-check them with the EHR.

    A caller that already holds a record passes it in - after a human reviewer
    corrects a prescription on the HITL dashboard, the documents on disk are no
    longer what the case should be scored on.
    """
    if not record:
        records = [parse_document(entry["text"], entry["doc_type"])
                   for entry in read_patient_file_texts(patient_id)]
        record = merge_records(records)

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(f"{MOCK_EHR_URL}/ehr/{patient_id}")
            response.raise_for_status()
            ehr = response.json()
    except Exception as error:      # noqa: BLE001
        return {"record": record, "ehr": {}, "issues": [], "error": str(error),
                "completeness_flags": completeness_flags(record)}

    issues = cross_validate(record, ehr)
    return {"record": record, "ehr": ehr, "issues": issues,
            "completeness_flags": completeness_flags(record)}


@mcp.tool(
    name="calculate_risk_score",
    title="Calculate Risk Score",
    description="Computes the composite discharge risk score of one patient.",
    annotations={"readOnlyHint": True, "destructiveHint": False,
                 "idempotentHint": True, "openWorldHint": True},
)
async def calculate_risk_score(
    patient_id: Annotated[str, "patient id, e.g. P1019"],
    extra_flags: Annotated[str, "comma separated extra risk flags"] = "",
    record_json: Annotated[
        str, "the record to score as JSON; empty = read the documents from disk"
    ] = "",
) -> dict:
    """
    Adds the rules.yaml weights of every triggered flag and returns the score,
    the risk level (Low / Medium / High) and the routing recommendation.

    `record_json` is what a reviewer corrected on the HITL dashboard. Scoring it
    instead of the files on disk is what lets a correction move the score: strike
    the medicine that contradicts an allergy off the prescription and
    `allergy_contradiction` stops being counted.
    """
    with SpanTimer(f"risk-{patient_id}", "tool", "calculate_risk_score") as span:
        span.inputs = {"patient_id": patient_id, "extra_flags": extra_flags,
                       "corrected_record": bool(record_json.strip())}

        record = json.loads(record_json) if record_json.strip() else None
        validated = await _validate_patient(patient_id, record)
        flags = [issue["flag"] for issue in validated["issues"]]
        flags += validated.get("completeness_flags", [])
        flags += [flag.strip() for flag in extra_flags.split(",") if flag.strip()]

        has_blocking = any(issue["action"] == "Block discharge"
                           for issue in validated["issues"])
        risk = score_risk(flags, has_blocking)
        risk["patient_id"] = patient_id
        risk["weights_used"] = {flag: weight_for(flag) for flag in risk["flags"]}
        span.outputs = {"risk_level": risk["risk_level"], "risk_score": risk["risk_score"]}
    return risk


@mcp.tool(
    name="get_population_benchmarks",
    title="Get Population Benchmarks",
    description="Returns readmission rates and length-of-stay benchmarks.",
    annotations={"readOnlyHint": True, "destructiveHint": False,
                 "idempotentHint": True, "openWorldHint": False},
)
async def get_population_benchmarks(
    patient_id: Annotated[str | None, "patient id; benchmarks of that patient's diagnoses"] = None,
    icd10: Annotated[str | None, "single ICD-10 code, e.g. E11.9"] = None,
) -> dict:
    """Benchmarks for one ICD-10 code, for a patient, or for the whole network."""
    with SpanTimer(f"benchmarks-{patient_id or icd10 or 'all'}", "tool",
                   "get_population_benchmarks") as span:
        span.inputs = {"patient_id": patient_id, "icd10": icd10}

        if icd10:
            result = {"icd10": icd10,
                      "benchmark": POPULATION_BENCHMARKS.get(icd10, DEFAULT_BENCHMARK)}
        elif patient_id:
            try:
                async with httpx.AsyncClient(timeout=30) as client:
                    response = await client.get(f"{MOCK_EHR_URL}/patients/{patient_id}")
                    response.raise_for_status()
                    codes = response.json().get("primary_dx", [])
            except Exception as error:      # noqa: BLE001
                codes, error_text = [], str(error)
                result = {"patient_id": patient_id, "error": error_text, "benchmarks": {}}
                span.outputs = result
                return result
            result = {
                "patient_id": patient_id,
                "icd10_codes": codes,
                "benchmarks": {code: POPULATION_BENCHMARKS.get(code, DEFAULT_BENCHMARK)
                               for code in codes},
            }
        else:
            result = {"all_benchmarks": POPULATION_BENCHMARKS}

        span.outputs = {"keys": list(result.keys())}
    return result


@mcp.tool(
    name="generate_risk_heatmap",
    title="Generate Risk Heatmap",
    description="Risk level of every patient with documents in the input folder.",
    annotations={"readOnlyHint": True, "destructiveHint": False,
                 "idempotentHint": True, "openWorldHint": True},
)
async def generate_risk_heatmap(
    patient_ids: Annotated[str, "comma separated patient ids; empty = all patients"] = "",
) -> dict:
    """
    Scores every patient and returns a small heat map that the dashboard and
    the host orchestrator can display.
    """
    with SpanTimer("heatmap", "tool", "generate_risk_heatmap") as span:
        wanted = [pid.strip() for pid in patient_ids.split(",") if pid.strip()] \
            or list_patient_ids()
        span.inputs = {"patients": wanted}

        rows, counts = [], {"Low": 0, "Medium": 0, "High": 0}
        for patient_id in wanted:
            validated = await _validate_patient(patient_id)
            issues = validated["issues"]
            has_blocking = any(issue["action"] == "Block discharge" for issue in issues)
            risk = score_risk([issue["flag"] for issue in issues]
                              + validated.get("completeness_flags", []), has_blocking)
            counts[risk["risk_level"]] = counts.get(risk["risk_level"], 0) + 1
            rows.append({
                "patient_id": patient_id,
                "risk_level": risk["risk_level"],
                "risk_score": risk["risk_score"],
                "recommendation": risk["recommendation"],
                "discharge_blocked": risk["discharge_blocked"],
                "critical_issues": len([i for i in issues if i["severity"] == "Critical"]),
                "flags": risk["flags"],
            })

        rows.sort(key=lambda row: row["risk_score"], reverse=True)
        result = {
            "patient_count": len(rows),
            "risk_distribution": counts,
            "heatmap": rows,
            "highest_risk": rows[0]["patient_id"] if rows else None,
        }
        span.outputs = {"patient_count": len(rows), "risk_distribution": counts}
    return result


def main():
    """Entry point for the direct execution server."""
    cprint(f"[cyan1]Secondary MCP Server (Analytics) on "
           f"http://{HOST_IP}:{PORT_MCP_SECONDARY}/analyticstools[/cyan1]")
    cprint(f"[green_yellow]Benchmarked diagnoses:[/green_yellow] "
           f"{json.dumps(list(POPULATION_BENCHMARKS.keys()))}")
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
