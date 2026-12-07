"""PDF validation, page-by-page text extraction, and text cleaning using PyMuPDF."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import pymupdf as fitz  # PyMuPDF

logger = logging.getLogger(__name__)


class PDFValidationError(Exception):
    """Raised when an uploaded PDF is empty, corrupted, encrypted, or unreadable."""


@dataclass(frozen=True)
class PageContent:
    """Extracted and cleaned text for a single PDF page."""

    page_number: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PDFDocumentData:
    """Structured representation of a processed PDF document."""

    filename: str
    total_pages: int
    extracted_pages: list[PageContent]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def pages_with_text(self) -> int:
        """Return count of pages containing non-empty extracted text."""
        return len(self.extracted_pages)


def clean_text(raw_text: str) -> str:
    """Clean extracted PDF text while preserving paragraph structure and part identifiers."""
    if not raw_text:
        return ""

    # Remove null bytes, BOM, zero-width spaces, and soft hyphens
    text = raw_text.replace("\x00", "").replace("\ufeff", "").replace("\u200b", "").replace("\xad", "")
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove non-printable control characters except newline and tab
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse runs of spaces/tabs on each line and trim line edges
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    # Collapse 3 or more consecutive newlines to a clean paragraph break
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def validate_pdf_bytes(file_bytes: bytes, filename: str, max_file_size_mb: int = 50) -> None:
    """Validate raw uploaded PDF bytes before opening with PyMuPDF."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFValidationError("Unsupported file type. Please upload a valid .pdf file.")

    if not file_bytes:
        raise PDFValidationError("The uploaded PDF file is empty.")

    max_bytes = max_file_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise PDFValidationError(
            f"The uploaded PDF exceeds the maximum allowed size of {max_file_size_mb} MB."
        )

    if b"%PDF-" not in file_bytes[:1024]:
        raise PDFValidationError("Invalid PDF header. The uploaded file does not appear to be a valid PDF.")


def process_pdf(
    file_bytes: bytes,
    filename: str,
    max_file_size_mb: int = 50,
) -> PDFDocumentData:
    """Validate and extract cleaned page-by-page text and metadata from a PDF."""
    validate_pdf_bytes(file_bytes, filename, max_file_size_mb=max_file_size_mb)

    doc: fitz.Document | None = None
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        logger.exception("Failed to open PDF '%s' with PyMuPDF.", filename)
        raise PDFValidationError(
            "Unable to open the uploaded PDF. The file may be corrupted or malformed."
        ) from exc

    try:
        if doc.needs_pass or doc.is_encrypted:
            raise PDFValidationError(
                "The uploaded PDF is encrypted or password-protected. Please upload an unlocked PDF."
            )

        total_pages = doc.page_count
        if total_pages <= 0:
            raise PDFValidationError("The uploaded PDF contains no pages.")

        raw_meta = doc.metadata or {}
        doc_metadata: dict[str, Any] = {
            "filename": filename,
            "title": (raw_meta.get("title") or "").strip(),
            "author": (raw_meta.get("author") or "").strip(),
            "subject": (raw_meta.get("subject") or "").strip(),
            "creator": (raw_meta.get("creator") or "").strip(),
            "total_pages": total_pages,
        }

        extracted_pages: list[PageContent] = []
        for page_index in range(total_pages):
            page = doc.load_page(page_index)
            page_number = page_index + 1
            raw_text = page.get_text("text") or ""
            cleaned = clean_text(raw_text)
            if cleaned:
                extracted_pages.append(
                    PageContent(
                        page_number=page_number,
                        text=cleaned,
                        metadata={
                            "source": filename,
                            "page_number": page_number,
                            "total_pages": total_pages,
                        },
                    )
                )

        if not extracted_pages:
            raise PDFValidationError(
                "No extractable text was found in the uploaded PDF. "
                "Blank or image-only scanned PDFs are not supported."
            )

        doc_metadata["pages_with_text"] = len(extracted_pages)
        logger.info(
            "Processed PDF '%s': %d total pages, %d pages with extractable text.",
            filename,
            total_pages,
            len(extracted_pages),
        )
        return PDFDocumentData(
            filename=filename,
            total_pages=total_pages,
            extracted_pages=extracted_pages,
            metadata=doc_metadata,
        )
    finally:
        if doc is not None:
            doc.close()
