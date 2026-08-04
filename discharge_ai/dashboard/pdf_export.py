"""
discharge_ai/dashboard/pdf_export.py
====================================

Turns a discharge summary into a small PDF for the export button on page 5
of the HITL dashboard (spec Table 13: "Export JSON / HTML / PDF").

fpdf2 is used because it is pure Python - no system libraries such as pango
or cairo are needed, so the export also works in the lab environment.

Run it on its own to test:
    python -m discharge_ai.dashboard.pdf_export data/output/P1019_summary.txt
"""

MAX_WORD_CHARS = 40        # a longer "word" is cut so fpdf can always break it


def summary_to_pdf(patient_id: str, text: str) -> bytes | None:
    """
    Returns the PDF bytes, or None when there is nothing to export or fpdf2
    is not installed. Never raises - the dashboard page must keep working.
    """
    if not (text or "").strip():
        return None
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Every cell must send the cursor back to the left margin: multi_cell()
    # otherwise leaves it at the RIGHT margin and the next call then has no
    # horizontal space left ("Not enough horizontal space to render a single
    # character"). pdf.epw is the printable width between the two margins.
    def write(line: str, size: int = 11, style: str = "") -> None:
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(pdf.epw, 6, line, new_x="LMARGIN", new_y="NEXT")

    def fit_long_words(line: str) -> str:
        """fpdf cannot break a single word that is wider than the page."""
        words = []
        for word in line.split(" "):
            if pdf.get_string_width(word) < pdf.epw - 4:
                words.append(word)
            else:
                words.extend(word[index:index + MAX_WORD_CHARS]
                             for index in range(0, len(word), MAX_WORD_CHARS))
        return " ".join(words)

    try:
        write(f"Discharge Summary - {patient_id}", size=15, style="B")
        write("St. Marian Regional Medical Center")
        pdf.ln(3)

        for raw_line in text.splitlines():
            line = raw_line.replace("**", "").replace("*", "-").strip()
            is_heading = line.startswith("#")
            line = line.lstrip("#").strip()

            # The core PDF fonts are latin-1 only, so drop what they cannot print
            # (Hindi or Dutch accents in a name, emoji, ...).
            line = line.encode("latin-1", "ignore").decode("latin-1").strip()
            if not line:
                pdf.ln(3)
                continue

            write(fit_long_words(line),
                  size=12 if is_heading else 11,
                  style="B" if is_heading else "")

        return bytes(pdf.output())
    except Exception as error:      # noqa: BLE001 - export must never break the page
        print(f"[pdf_export] could not build the PDF: {error}")
        return None


if __name__ == "__main__":
    import sys
    from pathlib import Path

    source = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    sample = source.read_text(encoding="utf-8") if source and source.exists() else (
        "## Patient\nThomas Wright, 53 years old.\n\n"
        "## Medicines\n- Metformin 500 mg twice daily\n"
    )

    pdf_bytes = summary_to_pdf("P1019", sample)
    print("PDF bytes:", len(pdf_bytes) if pdf_bytes else None)
    if pdf_bytes:
        Path("/tmp/discharge_summary_test.pdf").write_bytes(pdf_bytes)
        print("written to /tmp/discharge_summary_test.pdf")
