import os
import json
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from datetime import datetime


def export_to_docx(filename: str, transcript_data: dict,
                   summary_data: dict, keywords: list) -> str:
    doc = Document()

    title = doc.add_heading("Meeting Summary Report", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph(
        f"File: {filename}   |   "
        f"Language: {transcript_data.get('language', 'N/A').upper()}   |   "
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph("")

    doc.add_heading("Executive Summary", level=1)
    doc.add_paragraph(summary_data.get("summary", ""))

    doc.add_heading("Overall Sentiment", level=1)
    doc.add_paragraph(summary_data.get("sentiment", ""))

    doc.add_heading("Key Decisions", level=1)
    for decision in summary_data.get("key_decisions", []):
        doc.add_paragraph(decision, style="List Bullet")

    doc.add_heading("Topics Discussed", level=1)
    topics = summary_data.get("topics", [])
    doc.add_paragraph(", ".join(topics) if topics else "None identified")

    doc.add_heading("Action Items", level=1)
    action_items = summary_data.get("action_items", [])
    if action_items:
        table = doc.add_table(rows=1, cols=3)
        table.style = "Table Grid"

        hdr = table.rows[0].cells
        hdr[0].text = "Task"
        hdr[1].text = "Owner"
        hdr[2].text = "Deadline"

        for cell in hdr:
            for para in cell.paragraphs:
                for run in para.runs:
                    run.bold = True

        for item in action_items:
            row = table.add_row().cells
            row[0].text = item.get("task", "")
            row[1].text = item.get("owner", "Unknown")
            row[2].text = item.get("deadline", "Not specified")
    else:
        doc.add_paragraph("No action items identified.")

    doc.add_heading("Top Keywords", level=1)
    kw_text = ", ".join([k["keyword"] for k in keywords[:10]])
    doc.add_paragraph(kw_text)

    doc.add_heading("Full Transcript", level=1)
    doc.add_paragraph(transcript_data.get("full_text", ""))

    output_dir = os.path.join(os.path.dirname(__file__), "..", "exports")
    os.makedirs(output_dir, exist_ok=True)

    safe_name = filename.replace(" ", "_").replace(".mp3", "").replace(".wav", "")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"{safe_name}_{timestamp}.docx")

    doc.save(output_path)
    return output_path


if __name__ == "__main__":
    test_transcript = {
        "full_text": "John said we need to finish the report by Friday.",
        "language": "english",
        "segments": [{"start": 0, "end": 10, "text": "test"}]
    }
    test_summary = {
        "summary": "Team discussed Q3 report deadline.",
        "sentiment": "Positive",
        "key_decisions": ["Submit report by Friday"],
        "topics": ["Q3 report", "deadlines"],
        "action_items": [{"task": "Write report", "owner": "John", "deadline": "Friday"}]
    }
    test_keywords = [{"keyword": "report", "score": 0.9}, {"keyword": "friday", "score": 0.8}]

    path = export_to_docx("test_meeting.mp3", test_transcript, test_summary, test_keywords)
    print(f"Exported to: {path}")