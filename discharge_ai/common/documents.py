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
from pathlib import Path

from discharge_ai.common.config import DOC_TYPE_FOLDERS, INPUT_ROOT

PATIENT_ID_PATTERN = re.compile(r"^(P\d{4})")
OCR_SIDECAR_SUFFIX = ".ocr.txt"
BINARY_FORMATS = (".pdf", ".png")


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
