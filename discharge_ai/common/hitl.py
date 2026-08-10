"""
discharge_ai/common/hitl.py
===========================

The human-in-the-loop decision record and the release gate that reads it.

The HITL dashboard writes the reviewer decision (Approve / Edit / Reject, the
risk override and the comment) to data/reports/hitl_feedback.json. That file is
the record of the human decision, so the dashboard AND the Discharge Summary
Generator Agent both ask this module before a summary is released.

Release rule (rules.yaml risk tiers + spec 2.5):

    reviewer rejected            -> never release
    reviewer overrode to High    -> never release
    discharge blocked / High     -> release only after the reviewer approved
    otherwise (Low, not blocked) -> release
"""

import json
from datetime import datetime

from discharge_ai.common.config import REPORTS_DIR

FEEDBACK_FILE = REPORTS_DIR / "hitl_feedback.json"

APPROVE, EDIT, REJECT = "Approve", "Edit", "Reject"


def read_all_feedback() -> dict:
    """The whole decision file ({} when no reviewer has decided yet)."""
    if not FEEDBACK_FILE.exists():
        return {}
    try:
        return json.loads(FEEDBACK_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def read_feedback(patient_id: str) -> dict:
    """The reviewer decision recorded for one patient."""
    return read_all_feedback().get(patient_id, {}) or {}


def save_feedback(patient_id: str, decision: dict) -> dict:
    """Stores one reviewer decision, stamped with the time it was taken."""
    feedback = read_all_feedback()
    feedback[patient_id] = {**decision,
                            "saved_at": datetime.now().isoformat(timespec="seconds")}
    FEEDBACK_FILE.write_text(
        json.dumps(feedback, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return feedback[patient_id]


def summary_release_gate(patient_id: str, risk: dict | None = None) -> dict:
    """
    Decides whether the discharge summary of this patient may be generated.

    risk is the risk block of the validation result; when it is missing the
    case is treated as not yet validated and only a recorded approval releases
    it. Returns {allowed, reason, decision, ...}.
    """
    risk = risk or {}
    feedback = read_feedback(patient_id)
    decision = feedback.get("decision", "")
    override = feedback.get("risk_override", "")

    risk_level = str(risk.get("risk_level", "") or "")
    blocked = bool(risk.get("discharge_blocked")) or risk_level == "High"

    result = {
        "patient_id": patient_id,
        "decision": decision,
        "risk_override": override,
        "risk_level": risk_level,
        "discharge_blocked": blocked,
        "reviewed_at": feedback.get("saved_at", ""),
    }

    if decision == REJECT:
        return {**result, "allowed": False,
                "reason": f"The reviewer rejected the discharge of {patient_id} "
                          f"on {feedback.get('saved_at', 'an earlier review')}. "
                          f"No discharge summary is released for a rejected case."}

    if override == "High" and decision != APPROVE:
        return {**result, "allowed": False,
                "reason": "The reviewer set the risk level to High. The case "
                          "must be cleared before a summary is released."}

    if blocked and decision != APPROVE:
        pending = (f"the reviewer recorded '{decision}'" if decision
                   else "no reviewer decision has been recorded yet")
        return {**result, "allowed": False,
                "reason": f"The discharge of {patient_id} is blocked "
                          f"(risk {risk_level or 'unknown'}) and {pending}. "
                          f"Approve the case on the Review page first."}

    if not risk and decision != APPROVE:
        return {**result, "allowed": False,
                "reason": f"{patient_id} has not been checked yet. Run the safety "
                          f"check first, or approve the case on the Review page."}

    if decision == APPROVE and feedback.get("override_of_blocked_discharge"):
        reason = (f"released because the reviewer deliberately overrode a blocked "
                  f"discharge on {feedback.get('saved_at', 'an earlier review')}"
                  + (f": “{feedback['comment']}”" if feedback.get("comment") else ""))
    elif decision == APPROVE:
        reason = "released after the reviewer approved the case"
    else:
        reason = f"risk {risk_level or 'Low'} and nothing blocking"
    return {**result, "allowed": True, "reason": reason,
            "override_of_blocked_discharge": bool(
                feedback.get("override_of_blocked_discharge"))}


if __name__ == "__main__":
    from rich import print as cprint

    cprint("[cyan1]Feedback file:[/cyan1]", str(FEEDBACK_FILE))
    for pid, entry in read_all_feedback().items():
        cprint(f"[green_yellow]{pid}[/green_yellow]: {entry.get('decision')} "
               f"(override {entry.get('risk_override')}) at {entry.get('saved_at')}")
