"""
NEXUS AI — Universal File Ingestion Engine
Version: 6.9.1

Accepts multiple enterprise file formats and converts supported
structured data into normalized pandas DataFrames while preserving
source information.

Supported:
CSV, TSV, XLSX, XLS, JSON, Parquet, TXT, PDF, DOCX, PPTX,
HTML, XML, Markdown, images, ZIP
"""

from __future__ import annotations

import io
import json
import logging
import mimetypes
import os
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

ENGINE_NAME = "universal_file_ingestion"
ENGINE_VERSION = "6.9.1"


# ---------------------------------------------------------------------
# Supported extensions
# ---------------------------------------------------------------------

STRUCTURED_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".xlsx",
    ".xls",
    ".json",
    ".parquet",
}

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".log",
}

DOCUMENT_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".pptx",
}

WEB_EXTENSIONS = {
    ".html",
    ".htm",
    ".xml",
}

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tiff",
    ".tif",
}

ARCHIVE_EXTENSIONS = {
    ".zip",
}


SUPPORTED_EXTENSIONS = (
    STRUCTURED_EXTENSIONS
    | TEXT_EXTENSIONS
    | DOCUMENT_EXTENSIONS
    | WEB_EXTENSIONS
    | IMAGE_EXTENSIONS
    | ARCHIVE_EXTENSIONS
)


# ---------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------

def _safe_name(value: Any) -> str:
    """Return a safe string representation."""
    if value is None:
        return ""

    return str(value).strip()


def _clean_column_name(value: Any, index: int) -> str:
    """Normalize dataframe column names."""
    name = _safe_name(value)

    if not name:
        name = f"column_{index + 1}"

    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^A-Za-z0-9_\-\.]", "_", name)
    name = re.sub(r"_+", "_", name)

    return name.strip("_") or f"column_{index + 1}"


def _normalize_dataframe(
    df: pd.DataFrame,
    source_file: str,
    source_type: str,
    source_sheet: str | None = None,
) -> pd.DataFrame:
    """
    Normalize a dataframe without changing business values.
    """

    if df is None:
        return pd.DataFrame()

    result = df.copy()

    # Normalize column names.
    result.columns = [
        _clean_column_name(column, index)
        for index, column in enumerate(result.columns)
    ]

    # Remove completely empty rows.
    result = result.dropna(how="all").reset_index(drop=True)

    # Preserve source metadata.
    result["__nexus_source_file"] = source_file
    result["__nexus_source_type"] = source_type

    if source_sheet:
        result["__nexus_source_sheet"] = source_sheet

    return result


# ---------------------------------------------------------------------
# CSV / TSV
# ---------------------------------------------------------------------

def _read_csv_bytes(
    content: bytes,
    filename: str,
    delimiter: str | None = None,
) -> list[dict[str, Any]]:
    """Read CSV/TSV content."""

    if delimiter is None:
        delimiter = "\t" if filename.lower().endswith(".tsv") else ","

    attempts = [
        {"encoding": "utf-8"},
        {"encoding": "utf-8-sig"},
        {"encoding": "cp1252"},
        {"encoding": "latin1"},
    ]

    last_error: Exception | None = None

    for options in attempts:
        try:
            df = pd.read_csv(
                io.BytesIO(content),
                sep=delimiter,
                **options,
            )

            return [
                {
                    "dataframe": _normalize_dataframe(
                        df,
                        filename,
                        "tsv" if delimiter == "\t" else "csv",
                    ),
                    "source_file": filename,
                    "source_type": "tsv" if delimiter == "\t" else "csv",
                    "sheet": None,
                }
            ]

        except Exception as exc:
            last_error = exc

    raise ValueError(
        f"Unable to read {filename}: {last_error}"
    )


# ---------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------

def _read_excel_bytes(
    content: bytes,
    filename: str,
) -> list[dict[str, Any]]:
    """Read every sheet from an Excel workbook."""

    workbook = pd.ExcelFile(io.BytesIO(content))

    results: list[dict[str, Any]] = []

    for sheet_name in workbook.sheet_names:
        df = pd.read_excel(
            workbook,
            sheet_name=sheet_name,
        )

        normalized = _normalize_dataframe(
            df,
            filename,
            "excel",
            str(sheet_name),
        )

        results.append(
            {
                "dataframe": normalized,
                "source_file": filename,
                "source_type": "excel",
                "sheet": str(sheet_name),
            }
        )

    return results


# ---------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------

def _read_json_bytes(
    content: bytes,
    filename: str,
) -> list[dict[str, Any]]:
    """Read JSON as either records or a structured object."""

    decoded = content.decode("utf-8-sig")

    data = json.loads(decoded)

    frames: list[pd.DataFrame] = []

    if isinstance(data, list):
        if not data:
            frames.append(pd.DataFrame())
        else:
            frames.append(pd.json_normalize(data))

    elif isinstance(data, dict):
        # Common tabular containers.
        candidate_keys = [
            "data",
            "records",
            "rows",
            "items",
            "results",
            "values",
        ]

        extracted = False

        for key in candidate_keys:
            value = data.get(key)

            if isinstance(value, list):
                frames.append(pd.json_normalize(value))
                extracted = True
                break

        if not extracted:
            # If values are dictionaries/lists, normalize them.
            frames.append(pd.json_normalize(data))

    else:
        frames.append(pd.DataFrame({"value": [data]}))

    results = []

    for df in frames:
        normalized = _normalize_dataframe(
            df,
            filename,
            "json",
        )

        results.append(
            {
                "dataframe": normalized,
                "source_file": filename,
                "source_type": "json",
                "sheet": None,
            }
        )

    return results


# ---------------------------------------------------------------------
# Parquet
# ---------------------------------------------------------------------

def _read_parquet_bytes(
    content: bytes,
    filename: str,
) -> list[dict[str, Any]]:
    """Read Parquet data."""

    df = pd.read_parquet(io.BytesIO(content))

    normalized = _normalize_dataframe(
        df,
        filename,
        "parquet",
    )

    return [
        {
            "dataframe": normalized,
            "source_file": filename,
            "source_type": "parquet",
            "sheet": None,
        }
    ]


# ---------------------------------------------------------------------
# Plain text
# ---------------------------------------------------------------------

def _read_text_bytes(
    content: bytes,
    filename: str,
) -> dict[str, Any]:
    """Extract plain text."""

    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1",
    ]

    text = None

    for encoding in encodings:
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        text = content.decode("utf-8", errors="replace")

    return {
        "source_file": filename,
        "source_type": "text",
        "text": text,
        "characters": len(text),
        "pages": None,
        "sheet": None,
    }


# ---------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------

def _read_pdf_bytes(
    content: bytes,
    filename: str,
) -> dict[str, Any]:
    """Extract text from PDF."""

    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is required for PDF processing."
        ) from exc

    reader = PdfReader(io.BytesIO(content))

    page_text: list[str] = []

    for page in reader.pages:
        try:
            page_text.append(page.extract_text() or "")
        except Exception:
            page_text.append("")

    text = "\n\n".join(page_text)

    return {
        "source_file": filename,
        "source_type": "pdf",
        "text": text,
        "characters": len(text),
        "pages": len(reader.pages),
        "sheet": None,
    }


# ---------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------

def _read_docx_bytes(
    content: bytes,
    filename: str,
) -> dict[str, Any]:
    """Extract paragraphs and tables from DOCX."""

    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "python-docx is required for DOCX processing."
        ) from exc

    document = Document(io.BytesIO(content))

    sections: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            sections.append(text)

    for table_index, table in enumerate(document.tables):
        rows = []

        for row in table.rows:
            rows.append(
                " | ".join(
                    cell.text.strip()
                    for cell in row.cells
                )
            )

        if rows:
            sections.append(
                f"[TABLE {table_index + 1}]\n"
                + "\n".join(rows)
            )

    text = "\n\n".join(sections)

    return {
        "source_file": filename,
        "source_type": "docx",
        "text": text,
        "characters": len(text),
        "pages": None,
        "sheet": None,
    }


# ---------------------------------------------------------------------
# PPTX
# ---------------------------------------------------------------------

def _read_pptx_bytes(
    content: bytes,
    filename: str,
) -> dict[str, Any]:
    """Extract text from PowerPoint slides."""

    try:
        from pptx import Presentation
    except ImportError as exc:
        raise RuntimeError(
            "python-pptx is required for PPTX processing."
        ) from exc

    presentation = Presentation(io.BytesIO(content))

    slides: list[str] = []

    for index, slide in enumerate(presentation.slides, start=1):
        slide_text: list[str] = []

        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text = str(shape.text).strip()

                if text:
                    slide_text.append(text)

        if slide_text:
            slides.append(
                f"[SLIDE {index}]\n"
                + "\n".join(slide_text)
            )

    text = "\n\n".join(slides)

    return {
        "source_file": filename,
        "source_type": "pptx",
        "text": text,
        "characters": len(text),
        "pages": len(presentation.slides),
        "sheet": None,
    }


# ---------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------

def _read_html_bytes(
    content: bytes,
    filename: str,
) -> dict[str, Any]:
    """Extract text and tables from HTML."""

    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise RuntimeError(
            "beautifulsoup4 is required for HTML processing."
        ) from exc

    soup = BeautifulSoup(
        content,
        "html.parser",
    )

    for element in soup(
        ["script", "style", "noscript"]
    ):
        element.decompose()

    text = soup.get_text(
        "\n",
        strip=True,
    )

    return {
        "source_file": filename,
        "source_type": "html",
        "text": text,
        "characters": len(text),
        "pages": None,
        "sheet": None,
    }


# ---------------------------------------------------------------------
# XML
# ---------------------------------------------------------------------

def _read_xml_bytes(
    content: bytes,
    filename: str,
) -> dict[str, Any]:
    """Extract readable XML text."""

    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise RuntimeError(
            "beautifulsoup4 is required for XML processing."
        ) from exc

    soup = BeautifulSoup(
        content,
        "xml",
    )

    text = soup.get_text(
        "\n",
        strip=True,
    )

    return {
        "source_file": filename,
        "source_type": "xml",
        "text": text,
        "characters": len(text),
        "pages": None,
        "sheet": None,
    }


# ---------------------------------------------------------------------
# Images / OCR
# ---------------------------------------------------------------------

def _read_image_bytes(
    content: bytes,
    filename: str,
) -> dict[str, Any]:
    """Extract text from an image using OCR."""

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required for image processing."
        ) from exc

    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError(
            "pytesseract is required for OCR."
        ) from exc

    image = Image.open(io.BytesIO(content))

    try:
        text = pytesseract.image_to_string(image)
    except Exception as exc:
        text = (
            "OCR unavailable or failed: "
            f"{exc}"
        )

    return {
        "source_file": filename,
        "source_type": "image",
        "text": text,
        "characters": len(text),
        "pages": None,
        "sheet": None,
    }


# ---------------------------------------------------------------------
# ZIP
# ---------------------------------------------------------------------

def _read_zip_bytes(
    content: bytes,
    filename: str,
) -> list[dict[str, Any]]:
    """Recursively process supported files inside ZIP."""

    results: list[dict[str, Any]] = []

    with zipfile.ZipFile(io.BytesIO(content)) as archive:

        for member in archive.infolist():

            if member.is_dir():
                continue

            member_name = member.filename

            # Prevent path traversal from affecting source names.
            safe_member_name = str(
                Path(member_name).as_posix()
            ).lstrip("/")

            extension = Path(
                safe_member_name
            ).suffix.lower()

            if extension not in SUPPORTED_EXTENSIONS:
                results.append(
                    {
                        "source_file": (
                            f"{filename}::{safe_member_name}"
                        ),
                        "source_type": "unsupported",
                        "text": "",
                        "characters": 0,
                        "pages": None,
                        "sheet": None,
                        "warning": (
                            f"Unsupported file inside ZIP: "
                            f"{extension or 'unknown'}"
                        ),
                    }
                )
                continue

            nested_content = archive.read(member)

            nested_results = ingest_bytes(
                nested_content,
                safe_member_name,
            )

            for item in nested_results:
                item["source_file"] = (
                    f"{filename}::{safe_member_name}"
                )

                item["source_archive"] = filename

                results.append(item)

    return results


# ---------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------

def ingest_bytes(
    content: bytes,
    filename: str,
) -> list[dict[str, Any]]:
    """
    Process one file.

    Returns a list because Excel and ZIP files can contain
    multiple logical datasets/documents.
    """

    if not isinstance(content, bytes):
        raise TypeError(
            "content must be bytes"
        )

    filename = os.path.basename(
        _safe_name(filename)
    )

    extension = Path(filename).suffix.lower()

    if not extension:
        return [
            {
                "source_file": filename,
                "source_type": "unknown",
                "text": "",
                "characters": 0,
                "pages": None,
                "sheet": None,
                "warning": (
                    "File has no recognizable extension."
                ),
            }
        ]

    # Structured data.
    if extension == ".csv":
        return _read_csv_bytes(
            content,
            filename,
            ",",
        )

    if extension == ".tsv":
        return _read_csv_bytes(
            content,
            filename,
            "\t",
        )

    if extension in {".xlsx", ".xls"}:
        return _read_excel_bytes(
            content,
            filename,
        )

    if extension == ".json":
        return _read_json_bytes(
            content,
            filename,
        )

    if extension == ".parquet":
        return _read_parquet_bytes(
            content,
            filename,
        )

    # Text.
    if extension in TEXT_EXTENSIONS:
        return [
            _read_text_bytes(
                content,
                filename,
            )
        ]

    # Documents.
    if extension == ".pdf":
        return [
            _read_pdf_bytes(
                content,
                filename,
            )
        ]

    if extension == ".docx":
        return [
            _read_docx_bytes(
                content,
                filename,
            )
        ]

    if extension == ".pptx":
        return [
            _read_pptx_bytes(
                content,
                filename,
            )
        ]

    # Web formats.
    if extension in {".html", ".htm"}:
        return [
            _read_html_bytes(
                content,
                filename,
            )
        ]

    if extension == ".xml":
        return [
            _read_xml_bytes(
                content,
                filename,
            )
        ]

    # Images.
    if extension in IMAGE_EXTENSIONS:
        return [
            _read_image_bytes(
                content,
                filename,
            )
        ]

    # Archives.
    if extension == ".zip":
        return _read_zip_bytes(
            content,
            filename,
        )

    return [
        {
            "source_file": filename,
            "source_type": "unsupported",
            "text": "",
            "characters": 0,
            "pages": None,
            "sheet": None,
            "warning": (
                f"Unsupported file type: {extension}"
            ),
        }
    ]


# ---------------------------------------------------------------------
# Multi-file ingestion
# ---------------------------------------------------------------------

def ingest_multiple_files(
    files: list[tuple[str, bytes]],
) -> dict[str, Any]:
    """
    Ingest multiple files.

    Each tuple is:
        (filename, bytes)

    Returns:
        {
            "engine": ...,
            "version": ...,
            "files": [...],
            "dataframes": [...],
            "documents": [...],
            "errors": [...],
            "summary": {...}
        }
    """

    if not isinstance(files, list):
        raise TypeError(
            "files must be a list of (filename, bytes) tuples."
        )

    processed_files: list[dict[str, Any]] = []
    dataframes: list[pd.DataFrame] = []
    documents: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for filename, content in files:

        filename = _safe_name(filename)

        file_result = {
            "filename": filename,
            "extension": Path(filename).suffix.lower(),
            "status": "processing",
            "items": 0,
        }

        try:
            results = ingest_bytes(
                content,
                filename,
            )

            for item in results:

                item_df = item.get("dataframe")

                if isinstance(
                    item_df,
                    pd.DataFrame,
                ):
                    if not item_df.empty:
                        dataframes.append(item_df)

                else:
                    if item.get("text"):
                        documents.append(item)

            file_result["items"] = len(results)
            file_result["status"] = "processed"

            warnings = [
                item.get("warning")
                for item in results
                if item.get("warning")
            ]

            if warnings:
                file_result["warnings"] = warnings

        except Exception as exc:

            logger.exception(
                "Failed to ingest %s",
                filename,
            )

            error = {
                "filename": filename,
                "error": str(exc),
                "type": type(exc).__name__,
            }

            errors.append(error)

            file_result["status"] = "failed"
            file_result["error"] = str(exc)

        processed_files.append(
            file_result
        )

    # Combine compatible structured datasets.
    combined_dataframe = None

    if dataframes:
        try:
            combined_dataframe = pd.concat(
                dataframes,
                ignore_index=True,
                sort=False,
            )
        except Exception as exc:
            logger.exception(
                "Unable to combine dataframes"
            )

            errors.append(
                {
                    "filename": "__combined__",
                    "error": str(exc),
                    "type": type(exc).__name__,
                }
            )

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "files": processed_files,
        "dataframes": dataframes,
        "combined_dataframe": combined_dataframe,
        "documents": documents,
        "errors": errors,
        "summary": {
            "total_files": len(files),
            "processed_files": sum(
                1
                for item in processed_files
                if item["status"] == "processed"
            ),
            "failed_files": sum(
                1
                for item in processed_files
                if item["status"] == "failed"
            ),
            "structured_datasets": len(dataframes),
            "documents": len(documents),
            "combined_rows": (
                int(len(combined_dataframe))
                if combined_dataframe is not None
                else 0
            ),
            "combined_columns": (
                int(len(combined_dataframe.columns))
                if combined_dataframe is not None
                else 0
            ),
        },
    }


# ---------------------------------------------------------------------
# File-path convenience function
# ---------------------------------------------------------------------

def ingest_file(
    path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Ingest a single local file."""

    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    content = file_path.read_bytes()

    result = ingest_multiple_files(
        [
            (
                file_path.name,
                content,
            )
        ]
    )

    return result


# ---------------------------------------------------------------------
# Public aliases
# ---------------------------------------------------------------------

run_ingestion = ingest_multiple_files
process_file = ingest_file


__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "SUPPORTED_EXTENSIONS",
    "STRUCTURED_EXTENSIONS",
    "TEXT_EXTENSIONS",
    "DOCUMENT_EXTENSIONS",
    "WEB_EXTENSIONS",
    "IMAGE_EXTENSIONS",
    "ARCHIVE_EXTENSIONS",
    "ingest_bytes",
    "ingest_file",
    "ingest_multiple_files",
    "run_ingestion",
    "process_file",
]