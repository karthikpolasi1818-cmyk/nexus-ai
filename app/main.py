"""
NEXUS AI — FastAPI Application
Version: 6.9.1

Multi-file enterprise ingestion API.

Supported upload types are handled by the universal ingestion engine:
CSV, TSV, XLSX, XLS, JSON, Parquet, TXT, PDF, DOCX, PPTX,
HTML, XML, Markdown, images and ZIP archives.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.intelligence.engines.orchestrator import (
    normalize_dataframe,
    run_unified_intelligence,
)

from app.intelligence.ingestion.universal_ingestion_engine import (
    ENGINE_NAME as INGESTION_ENGINE_NAME,
    ENGINE_VERSION as INGESTION_ENGINE_VERSION,
    ingest_multiple_files,
)

logger = logging.getLogger("nexus-api")


# ---------------------------------------------------------------------
# Application metadata
# ---------------------------------------------------------------------

API_VERSION = "6.9.1"
ENGINE_VERSION = "6.9.1"

APP_NAME = "NEXUS AI"
APP_DESCRIPTION = (
    "Autonomous enterprise data intelligence and decision system."
)

MAX_FILE_SIZE_MB = 100
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

SUPPORTED_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".xlsx",
    ".xls",
    ".json",
    ".parquet",
    ".txt",
    ".md",
    ".markdown",
    ".log",
    ".pdf",
    ".docx",
    ".pptx",
    ".html",
    ".htm",
    ".xml",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tiff",
    ".tif",
    ".zip",
}


# ---------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------

app = FastAPI(
    title=APP_NAME,
    description=APP_DESCRIPTION,
    version=API_VERSION,
)


# ---------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def _json_safe(value: Any) -> Any:
    """
    Convert common pandas/numpy values into JSON-safe values.
    """

    if value is None:
        return None

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _json_safe(item)
            for item in value
        ]

    if isinstance(value, pd.DataFrame):
        return value.to_dict(
            orient="records"
        )

    if isinstance(value, pd.Series):
        return value.tolist()

    # numpy scalar handling without importing numpy explicitly.
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    # pandas timestamps.
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass

    return value


def _file_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def _validate_extension(filename: str) -> None:
    extension = _file_extension(filename)

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Unsupported file type",
                "filename": filename,
                "extension": extension or None,
                "supported_extensions": sorted(
                    SUPPORTED_EXTENSIONS
                ),
            },
        )


async def _read_upload_file(
    upload: UploadFile,
) -> tuple[str, bytes]:
    """
    Read and validate one uploaded file.
    """

    filename = upload.filename or "unnamed_file"

    _validate_extension(filename)

    content = await upload.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Empty file",
                "filename": filename,
            },
        )

    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "error": "File too large",
                "filename": filename,
                "maximum_mb": MAX_FILE_SIZE_MB,
                "actual_mb": round(
                    len(content) / (1024 * 1024),
                    2,
                ),
            },
        )

    return filename, content


async def _collect_uploads(
    files: list[UploadFile] | None,
    legacy_file: UploadFile | None,
) -> list[tuple[str, bytes]]:
    """
    Collect both the new multi-file field and the legacy
    single-file field.

    This keeps compatibility with the current Flutter app.
    """

    uploads: list[UploadFile] = []

    if files:
        uploads.extend(files)

    if legacy_file is not None:
        uploads.append(legacy_file)

    if not uploads:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "No files uploaded",
                "message": (
                    "Upload one or more files using "
                    "the 'files' field."
                ),
            },
        )

    results: list[tuple[str, bytes]] = []

    seen: set[str] = set()

    for upload in uploads:

        filename, content = await _read_upload_file(
            upload
        )

        # Avoid accidentally processing the same filename
        # twice when clients send both fields.
        key = f"{filename}:{len(content)}"

        if key in seen:
            continue

        seen.add(key)
        results.append(
            (
                filename,
                content,
            )
        )

    return results


def _extract_structured_dataframe(
    ingestion_result: dict[str, Any],
) -> pd.DataFrame | None:
    """
    Return the combined structured dataframe produced by
    the ingestion engine.
    """

    combined = ingestion_result.get(
        "combined_dataframe"
    )

    if isinstance(combined, pd.DataFrame):
        if not combined.empty:
            return combined

    frames = ingestion_result.get(
        "dataframes",
        [],
    )

    valid_frames = [
        frame
        for frame in frames
        if isinstance(frame, pd.DataFrame)
        and not frame.empty
    ]

    if not valid_frames:
        return None

    return pd.concat(
        valid_frames,
        ignore_index=True,
        sort=False,
    )


# ---------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------

@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "nexus-api",
        "name": APP_NAME,
        "status": "online",
        "version": API_VERSION,
        "engine_version": ENGINE_VERSION,
        "ingestion_engine": INGESTION_ENGINE_NAME,
        "ingestion_version": INGESTION_ENGINE_VERSION,
        "multi_file": True,
        "max_file_size_mb": MAX_FILE_SIZE_MB,
    }


# ---------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------

@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "service": "nexus-api",
        "version": API_VERSION,
        "engine_version": ENGINE_VERSION,
        "ingestion_engine": INGESTION_ENGINE_NAME,
        "ingestion_version": INGESTION_ENGINE_VERSION,
        "multi_file": True,
    }


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return health()


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

@app.get("/validate")
def validate() -> dict[str, Any]:
    """
    Lightweight API validation endpoint.
    """

    return {
        "success": True,
        "service": "nexus-api",
        "version": API_VERSION,
        "engine_version": ENGINE_VERSION,
        "ingestion": {
            "engine": INGESTION_ENGINE_NAME,
            "version": INGESTION_ENGINE_VERSION,
            "multi_file": True,
            "supported_extensions": sorted(
                SUPPORTED_EXTENSIONS
            ),
        },
        "intelligence": {
            "schema": True,
            "profiling": True,
            "statistics": True,
            "predictive": True,
            "anomaly": True,
            "root_cause": True,
            "causal": True,
            "decision": True,
        },
    }


# ---------------------------------------------------------------------
# Analyze — MULTI FILE
# ---------------------------------------------------------------------

@app.post("/analyze")
async def analyze(
    files: list[UploadFile] | None = File(
        default=None
    ),
    file: UploadFile | None = File(
        default=None
    ),
) -> dict[str, Any]:
    """
    Analyze one or many uploaded files.

    Preferred field:
        files

    Legacy compatibility field:
        file

    Examples:

        files = [sales.csv, customers.xlsx]

    or:

        file = sales.csv
    """

    # -------------------------------------------------------------
    # Collect files
    # -------------------------------------------------------------

    uploaded_files = await _collect_uploads(
        files,
        file,
    )

    logger.info(
        "NEXUS received %d file(s)",
        len(uploaded_files),
    )

    # -------------------------------------------------------------
    # Universal ingestion
    # -------------------------------------------------------------

    ingestion_result = ingest_multiple_files(
        uploaded_files
    )

    # -------------------------------------------------------------
    # Structured data
    # -------------------------------------------------------------

    dataframe = _extract_structured_dataframe(
        ingestion_result
    )

    # -------------------------------------------------------------
    # No structured dataset
    #
    # Documents/images can still be successfully ingested.
    # We return their extracted information instead of crashing.
    # -------------------------------------------------------------

    if dataframe is None:

        return _json_safe(
            {
                "success": True,
                "api_version": API_VERSION,
                "engine_version": ENGINE_VERSION,
                "status": "ingested",
                "message": (
                    "Files were successfully ingested, "
                    "but no structured dataset was available "
                    "for the current tabular intelligence engines."
                ),
                "ingestion": {
                    "engine": INGESTION_ENGINE_NAME,
                    "version": INGESTION_ENGINE_VERSION,
                    "summary": ingestion_result.get(
                        "summary",
                        {},
                    ),
                    "files": ingestion_result.get(
                        "files",
                        [],
                    ),
                    "documents": ingestion_result.get(
                        "documents",
                        [],
                    ),
                    "errors": ingestion_result.get(
                        "errors",
                        [],
                    ),
                },
                "kpis": {},
                "schema_intelligence": {},
                "profiling": {},
                "statistics": {},
                "predictive_intelligence": {},
                "anomaly_intelligence": {},
                "root_cause_intelligence": {},
                "causal_intelligence": {},
                "decision_intelligence": {},
            }
        )

    # -------------------------------------------------------------
    # Normalize dataframe
    # -------------------------------------------------------------

    try:
        dataframe = normalize_dataframe(
            dataframe
        )

    except Exception as exc:
        logger.exception(
            "Dataframe normalization failed"
        )

        raise HTTPException(
            status_code=500,
            detail={
                "error": "Dataset normalization failed",
                "message": str(exc),
            },
        ) from exc

    # -------------------------------------------------------------
    # Unified NEXUS intelligence
    # -------------------------------------------------------------

    try:
        result = run_unified_intelligence(
            dataframe,
            filename="multi_file_dataset",
        )

    except Exception as exc:
        logger.exception(
            "NEXUS intelligence analysis failed"
        )

        raise HTTPException(
            status_code=500,
            detail={
                "error": "NEXUS intelligence analysis failed",
                "message": str(exc),
            },
        ) from exc

    # -------------------------------------------------------------
    # Attach ingestion metadata
    # -------------------------------------------------------------

    if not isinstance(result, dict):
        result = {
            "analysis": result
        }

    result["success"] = True
    result["api_version"] = API_VERSION
    result["engine_version"] = ENGINE_VERSION

    result["ingestion"] = {
        "engine": INGESTION_ENGINE_NAME,
        "version": INGESTION_ENGINE_VERSION,
        "multi_file": True,
        "summary": ingestion_result.get(
            "summary",
            {},
        ),
        "files": ingestion_result.get(
            "files",
            [],
        ),
        "documents": ingestion_result.get(
            "documents",
            [],
        ),
        "errors": ingestion_result.get(
            "errors",
            [],
        ),
    }

    # -------------------------------------------------------------
    # Dataset metadata
    # -------------------------------------------------------------

    result["dataset"] = {
        "rows": int(len(dataframe)),
        "columns": int(len(dataframe.columns)),
        "columns_list": [
            str(column)
            for column in dataframe.columns
        ],
    }

    # -------------------------------------------------------------
    # JSON-safe response
    # -------------------------------------------------------------

    return _json_safe(result)


# ---------------------------------------------------------------------
# Application startup
# ---------------------------------------------------------------------

@app.on_event("startup")
async def startup_event() -> None:
    logger.info(
        "NEXUS API %s started",
        API_VERSION,
    )

    logger.info(
        "Universal ingestion engine %s",
        INGESTION_ENGINE_VERSION,
    )

    logger.info(
        "Multi-file upload enabled"
    )