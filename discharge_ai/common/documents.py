"""
discharge_ai/common/documents.py
================================

Reads the incoming clinical documents from Data/incoming/.

Supported formats (configs/rules.yaml -> ingestion.supported_formats):
    .txt   -> read directly
    .json  -> read directly (pretty printed back to text)
    .pdf   -> read the sidecar OCR file  <name>.pdf.ocr.txt
    .png   -> read the sidecar OCR file  <name>.png.ocr.txt

Every incoming file starts with the patient id, e.g. "P1019_labs.txt", so the
patient id is simply the first part of the file name.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

from discharge_ai.common.config import DOC_TYPE_FOLDERS, INPUT_ROOT

PATIENT_ID_PATTERN = re.compile(r"^(P\d{4})")
PATIENT_ID_ANYWHERE = re.compile(r"(P\d{4})")
OCR_SIDECAR_SUFFIX = ".ocr.txt"
BINARY_FORMATS = (".pdf", ".png", ".jpg", ".jpeg")

# What an upload may bring in. The binary formats are read through an OCR
# sidecar, so they are only useful once that sidecar exists (see below).
SUPPORTED_UPLOAD_FORMATS = (".txt", ".json", ".pdf", ".png", ".jpg", ".jpeg")

# Words in a file name that announce what the document is. A discharge arrives
# as a set - letter, labs and bill together - so each file is typed on its own.
DOC_TYPE_HINTS = {
    "lab_report": ("lab", "laborat", "pathology", "labo"),
    "bill": ("bill", "invoice", "receipt", "factuur", "factura", "rechnung"),
}


def patient_id_from_filename(file_path: str | Path) -> str | None:
    """'P1019_labs.txt' -> 'P1019'. Returns None if the name has no patient id."""
    match = PATIENT_ID_PATTERN.match(Path(file_path).name)
    return match.group(1) if match else None


def list_patient_ids() -> list[str]:
    """All patient ids that have at least one document in Data/incoming."""
    patient_ids = set()
    for folder in DOC_TYPE_FOLDERS.values():
        if not folder.is_dir():
            continue
        for file_path in folder.iterdir():
            patient_id = patient_id_from_filename(file_path)
            if patient_id:
                patient_ids.add(patient_id)
    return sorted(patient_ids)


def list_patient_files(patient_id: str) -> dict[str, list[str]]:
    """
    Returns the document files of one patient, grouped by document type.

    Example:
        {"doctor_report": ["Data/incoming/doctor_reports/P1019_thomas_wright.txt"],
         "lab_report":    [...], "bill": [...]}
    """
    files: dict[str, list[str]] = {}
    for doc_type, folder in DOC_TYPE_FOLDERS.items():
        found = []
        if folder.is_dir():
            for file_path in sorted(folder.iterdir()):
                # Skip the OCR sidecars: they are read through their binary file
                if file_path.name.endswith(OCR_SIDECAR_SUFFIX):
                    continue
                if patient_id_from_filename(file_path) == patient_id:
                    found.append(str(file_path))
        files[doc_type] = found
    return files


def read_document_text(file_path: str | Path) -> str:
    """
    Reads one clinical document and returns plain text.
    Binary formats (.pdf / .png) are read from their .ocr.txt sidecar file.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        return ""

    suffix = file_path.suffix.lower()

    # Scanned / binary documents -> use the OCR sidecar produced by Tesseract
    if suffix in BINARY_FORMATS:
        sidecar = Path(str(file_path) + OCR_SIDECAR_SUFFIX)
        if sidecar.exists():
            return sidecar.read_text(encoding="utf-8", errors="ignore")
        return f"[No OCR text available for {file_path.name}]"

    # JSON documents -> keep them readable for the LLM
    if suffix == ".json":
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
            return json.dumps(data, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            return file_path.read_text(encoding="utf-8", errors="ignore")

    # Plain text
    return file_path.read_text(encoding="utf-8", errors="ignore")


def read_patient_file_texts(patient_id: str) -> list[dict]:
    """
    One entry per document file of a patient - this is what the Clinical Data
    Harvester Tool returns, so that each file can be parsed on its own.

        [{"doc_type": "bill", "file_name": "P1020_bill.json",
          "format": "json", "text": "..."}, ...]
    """
    entries = []
    for doc_type, file_list in list_patient_files(patient_id).items():
        for path in file_list:
            entries.append({
                "doc_type": doc_type,
                "file_path": path,
                "file_name": Path(path).name,
                "format": Path(path).suffix.lower().lstrip("."),
                "text": read_document_text(path),
            })
    return entries


def read_patient_documents(patient_id: str) -> dict[str, str]:
    """
    All documents of one patient as text, keyed by document type.
    If a type has several files their texts are joined together.
    """
    documents = {}
    for doc_type, file_list in list_patient_files(patient_id).items():
        texts = [read_document_text(path) for path in file_list]
        documents[doc_type] = "\n\n".join(text for text in texts if text)
    return documents


# ---------------------------------------------------------------------------
# Uploading a new document
# ---------------------------------------------------------------------------
def _ocr_sidecar_text(file_path: Path) -> tuple[str, str]:
    """
    Extracts the text of a binary document into its `.ocr.txt` sidecar, which
    is what read_document_text() reads. Returns (text, note).

    A PDF goes through `pdftotext` (poppler). A scan goes through `tesseract`.
    Whichever tool is missing, the upload still succeeds - the note tells the
    reviewer that the sidecar has to come from somewhere else.
    """
    suffix = file_path.suffix.lower()
    tool = "pdftotext" if suffix == ".pdf" else "tesseract"
    if not shutil.which(tool):
        return "", (f"{tool} is not installed, so no text could be read from "
                    f"{file_path.name}. Upload a matching "
                    f"'{file_path.name}{OCR_SIDECAR_SUFFIX}' next to it.")

    sidecar = Path(str(file_path) + OCR_SIDECAR_SUFFIX)
    try:
        if tool == "pdftotext":
            subprocess.run([tool, "-layout", str(file_path), str(sidecar)],
                           check=True, capture_output=True, timeout=120)
        else:
            # tesseract appends its own .txt to the output base
            subprocess.run([tool, str(file_path), str(sidecar)[:-len(".txt")]],
                           check=True, capture_output=True, timeout=180)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        return "", f"{tool} failed on {file_path.name}: {error}"

    text = sidecar.read_text(encoding="utf-8", errors="ignore") if sidecar.exists() else ""
    if not text.strip():
        # An empty sidecar would look like a document with no content; without
        # one the reader says out loud that the OCR text is still missing.
        sidecar.unlink(missing_ok=True)
        return "", (f"{tool} found no readable text in {file_path.name} - it is "
                    f"probably a scan. Upload '{file_path.name}"
                    f"{OCR_SIDECAR_SUFFIX}' with the text, or install tesseract.")
    return text, ""


def guess_doc_type(file_name: str, default: str = "doctor_report") -> str:
    """
    The document type a file name announces: 'P1001_labs.txt' is a lab report,
    'P1001_bill.txt' a bill, anything else the discharge letter.

    A reviewer drops the whole set in one go, so each file has to be typed on
    its own - one selector for the batch files the labs and the bill away as
    discharge letters, and the patient then has three letters and no bill.
    """
    name = Path(file_name or "").name.lower()
    for doc_type, hints in DOC_TYPE_HINTS.items():
        if any(hint in name for hint in hints):
            return doc_type
    return default


def save_uploaded_document(file_name: str, data: bytes, doc_type: str,
                           patient_id: str = "") -> dict:
    """
    Writes one uploaded document into Data/incoming so that the rest of the
    system treats it exactly like the files that were already there: the same
    folders, the same 'P#### at the start of the name' rule, the same OCR
    sidecar for the binary formats.

    Returns {"ok", "path", "patient_id", "characters", "note"}.
    """
    # Only the file name is used - an upload must never write outside the root
    name = Path(file_name or "").name.strip().replace(" ", "_")
    if not name:
        return {"ok": False, "note": "The file has no name."}

    folder = DOC_TYPE_FOLDERS.get(doc_type)
    if folder is None:
        return {"ok": False, "note": f"Unknown document type '{doc_type}'."}

    suffix = Path(name).suffix.lower()
    # An OCR sidecar is uploaded under its own name (report.pdf.ocr.txt)
    is_sidecar = name.endswith(OCR_SIDECAR_SUFFIX)
    if not is_sidecar and suffix not in SUPPORTED_UPLOAD_FORMATS:
        return {"ok": False,
                "note": f"'{suffix or name}' is not a supported format "
                        f"({', '.join(SUPPORTED_UPLOAD_FORMATS)})."}

    # Every reader in the system finds the patient through the file name
    found = PATIENT_ID_ANYWHERE.search(name)
    patient_id = (patient_id or (found.group(1) if found else "")).strip().upper()
    if not PATIENT_ID_PATTERN.match(patient_id or ""):
        return {"ok": False,
                "note": "A patient id like P1025 is needed - either in the file "
                        "name or in the patient id box."}
    if not name.upper().startswith(patient_id):
        name = f"{patient_id}_{name}"

    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if not is_inside_root(target):      # belt and braces on the traversal check
        return {"ok": False, "note": "That file name is not allowed."}

    target.write_bytes(data)

    note = ""
    if suffix in BINARY_FORMATS:
        _, note = _ocr_sidecar_text(target)

    text = read_document_text(target)
    return {"ok": True, "path": str(target), "patient_id": patient_id,
            "file_name": target.name, "doc_type": doc_type,
            "characters": len(text), "note": note}


def is_inside_root(file_path: str | Path, root: Path = INPUT_ROOT) -> bool:
    """
    Path-traversal prevention for the MCP Roots primitive.
    Returns True only when file_path really sits inside the declared root.
    """
    try:
        Path(file_path).resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    from rich import print as cprint

    cprint("[cyan1]Patients found:[/cyan1]", list_patient_ids())
    for pid in list_patient_ids()[:1]:
        cprint(f"[cyan1]Files of {pid}:[/cyan1]", list_patient_files(pid))
        docs = read_patient_documents(pid)
        for doc_type, text in docs.items():
            cprint(f"[green_yellow]{doc_type}[/green_yellow] -> {len(text)} chars")
