"""PDF intelligence, Word/Excel/PDF creation, and Personal Knowledge Base for NOVA."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from docx import Document as WordDocument
from openpyxl import Workbook
from PyPDF2 import PdfReader

from nova.config import BASE_DIR

OUTPUT_DIR = BASE_DIR / "output"
KB_DIR = BASE_DIR / "knowledge_base"


@dataclass
class KnowledgeHit:
    """Single matched snippet from a saved local document."""

    file_name: str
    file_path: Path
    excerpt: str
    score: int


def extract_pdf_text(pdf_path: Path, max_pages: int = 15) -> str:
    """Extract readable text from a PDF document."""
    if not pdf_path.exists() or not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    chunks: list[str] = []
    for idx, page in enumerate(reader.pages[:max_pages], start=1):
        text = (page.extract_text() or "").strip()
        if text:
            chunks.append(f"[Page {idx}]\n{text}")
    return "\n\n".join(chunks)


def _safe_filename(stem: str, ext: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clean_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem.strip()).strip("_") or "nova_doc"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return OUTPUT_DIR / f"{clean_stem}_{stamp}.{ext.lstrip('.')}"


def create_word_doc(title: str, content: str, filename: str | None = None) -> Path:
    """Generate a formatted Word (.docx) file in NOVA/output/."""
    out_path = _safe_filename(filename or title, "docx")
    doc = WordDocument()
    doc.add_heading(title, level=1)
    for para in content.split("\n\n"):
        stripped = para.strip()
        if stripped:
            doc.add_paragraph(stripped)
    doc.save(str(out_path))
    return out_path


def create_excel_sheet(
    title: str,
    headers: list[str],
    rows: list[list[str]],
    filename: str | None = None,
) -> Path:
    """Generate an Excel (.xlsx) workbook in NOVA/output/."""
    out_path = _safe_filename(filename or title, "xlsx")
    wb = Workbook()
    ws = wb.active
    ws.title = (title[:28] or "Sheet1")
    if headers:
        ws.append(headers)
    for row in rows:
        ws.append(row)
    wb.save(str(out_path))
    return out_path


def create_pdf_doc(title: str, content: str, filename: str | None = None) -> Path:
    """Generate a PDF file in NOVA/output/ using Qt's built-in PDF writer."""
    from PyQt6.QtCore import QMarginsF
    from PyQt6.QtGui import QPageLayout, QPageSize, QPdfWriter, QTextDocument
    from PyQt6.QtWidgets import QApplication

    out_path = _safe_filename(filename or title, "pdf")
    _app = QApplication.instance() or QApplication([])

    writer = QPdfWriter(str(out_path))
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(18, 18, 18, 18), QPageLayout.Unit.Millimeter)

    doc = QTextDocument()
    safe_title = html.escape(title)
    safe_body = html.escape(content).replace("\n", "<br>")
    doc.setHtml(
        f"<html><body style='font-family:Segoe UI, Arial; font-size:11pt;'>"
        f"<h1 style='color:#0B3B8C;'>{safe_title}</h1>"
        f"<p style='line-height:1.5;'>{safe_body}</p>"
        f"</body></html>"
    )
    doc.print(writer)
    return out_path


class KnowledgeBase:
    """Indexes and searches saved local documents (.txt, .md, .pdf, .docx)."""

    SUPPORTED_EXTS = {".txt", ".md", ".pdf", ".docx"}

    def __init__(self, root_dirs: list[Path] | None = None) -> None:
        KB_DIR.mkdir(parents=True, exist_ok=True)
        self.root_dirs: list[Path] = root_dirs or [KB_DIR]

    def add_folder(self, folder: Path) -> None:
        if folder.exists() and folder.is_dir() and folder not in self.root_dirs:
            self.root_dirs.append(folder)

    @staticmethod
    def _read_file_text(path: Path) -> str:
        ext = path.suffix.lower()
        if ext in {".txt", ".md"}:
            return path.read_text(encoding="utf-8", errors="ignore")
        if ext == ".pdf":
            return extract_pdf_text(path, max_pages=10)
        if ext == ".docx":
            doc = WordDocument(str(path))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return ""

    def search(self, query: str, limit: int = 5) -> list[KnowledgeHit]:
        """Search indexed documents by keyword overlap and return top excerpts."""
        terms = [t.lower() for t in re.findall(r"\w{2,}", query)]
        if not terms:
            return []

        hits: list[KnowledgeHit] = []
        for root in self.root_dirs:
            if not root.exists():
                continue
            for file_path in root.rglob("*"):
                if not file_path.is_file() or file_path.suffix.lower() not in self.SUPPORTED_EXTS:
                    continue
                try:
                    text = self._read_file_text(file_path)
                except Exception:
                    continue
                lowered = text.lower()
                score = sum(lowered.count(term) for term in terms)
                if score <= 0:
                    continue
                first_idx = min(
                    (lowered.find(term) for term in terms if term in lowered),
                    default=0,
                )
                start = max(0, first_idx - 120)
                excerpt = text[start : start + 420].replace("\n", " ").strip()
                hits.append(
                    KnowledgeHit(
                        file_name=file_path.name,
                        file_path=file_path,
                        excerpt=excerpt,
                        score=score,
                    )
                )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]
