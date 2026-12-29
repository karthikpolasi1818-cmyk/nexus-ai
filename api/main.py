from __future__ import annotations

import io
import math
import traceback
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.agents.advanced_orchestrator import AdvancedNexusOrchestrator


# ============================================================
# NEXUS AI — API CONFIGURATION
# ============================================================

APP_NAME = "NEXUS AI"
APP_DESCRIPTION = "Autonomous Enterprise Intelligence"

API_VERSION = "4.1.0"
ENGINE_VERSION = "3.0.0"


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title=f"{APP_NAME} API",
    description=APP_DESCRIPTION,
    version=API_VERSION,
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
def startup_event() -> None:
    print("=" * 60)
    print(f"{APP_NAME} API STARTED")
    print(f"API VERSION    : {API_VERSION}")
    print(f"ENGINE VERSION : {ENGINE_VERSION}")
    print("=" * 60)


# ============================================================
# GENERAL HELPERS
# ============================================================

def utc_now() -> str:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    """
    Convert Pandas / NumPy / Python objects into JSON-safe values.
    """

    if value is None:
        return None

    # --------------------------------------------------------
    # Boolean
    # --------------------------------------------------------

    if isinstance(value, bool):
        return value

    # --------------------------------------------------------
    # Integer
    # --------------------------------------------------------

    if isinstance(value, int):
        return int(value)

    # --------------------------------------------------------
    # Float
    # --------------------------------------------------------

    if isinstance(value, float):

        if math.isnan(value) or math.isinf(value):
            return None

        return float(value)

    # --------------------------------------------------------
    # String
    # --------------------------------------------------------

    if isinstance(value, str):
        return value

    # --------------------------------------------------------
    # DataFrame
    # --------------------------------------------------------

    if isinstance(value, pd.DataFrame):

        return [
            json_safe(row)
            for row in value.to_dict(
                orient="records"
            )
        ]

    # --------------------------------------------------------
    # Series
    # --------------------------------------------------------

    if isinstance(value, pd.Series):

        return {
            str(key): json_safe(item)
            for key, item in value.to_dict().items()
        }

    # --------------------------------------------------------
    # Dictionary
    # --------------------------------------------------------

    if isinstance(value, dict):

        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    # --------------------------------------------------------
    # List / Tuple / Set
    # --------------------------------------------------------

    if isinstance(
        value,
        (list, tuple, set),
    ):

        return [
            json_safe(item)
            for item in value
        ]

    # --------------------------------------------------------
    # NumPy / Pandas scalar
    # --------------------------------------------------------

    try:

        if hasattr(value, "item"):

            converted = value.item()

            if converted is not value:
                return json_safe(converted)

    except Exception:
        pass

    # --------------------------------------------------------
    # Timestamp / datetime
    # --------------------------------------------------------

    if hasattr(value, "isoformat"):

        try:
            return value.isoformat()

        except Exception:
            pass

    # --------------------------------------------------------
    # NaN / NA fallback
    # --------------------------------------------------------

    try:

        result = pd.isna(value)

        if isinstance(result, bool) and result:
            return None

    except Exception:
        pass

    # --------------------------------------------------------
    # Final fallback
    # --------------------------------------------------------

    return str(value)


def base_response_metadata() -> dict[str, Any]:
    """Common metadata returned by API endpoints."""

    return {
        "platform": APP_NAME,
        "api_version": API_VERSION,
        "engine_version": ENGINE_VERSION,
    }


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataframe(
    dataframe: pd.DataFrame,
) -> dict[str, Any]:
    """
    Validate and summarize a dataset.
    """

    if not isinstance(
        dataframe,
        pd.DataFrame,
    ):
        raise ValueError(
            "Dataset must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise ValueError(
            "Dataset contains no rows."
        )

    if len(dataframe.columns) == 0:
        raise ValueError(
            "Dataset contains no columns."
        )

    rows = int(len(dataframe))
    columns = int(len(dataframe.columns))

    total_cells = rows * columns

    missing_values = int(
        dataframe.isna()
        .sum()
        .sum()
    )

    duplicate_rows = int(
        dataframe.duplicated()
        .sum()
    )

    numeric_columns = [
        str(column)
        for column in dataframe.select_dtypes(
            include="number"
        ).columns
    ]

    categorical_columns = [
        str(column)
        for column in dataframe.select_dtypes(
            include=[
                "object",
                "category",
                "string",
                "bool",
            ]
        ).columns
    ]

    datetime_columns = [
        str(column)
        for column in dataframe.select_dtypes(
            include=[
                "datetime",
                "datetimetz",
            ]
        ).columns
    ]

    missing_percentage = (
        (missing_values / total_cells) * 100
        if total_cells
        else 0.0
    )

    duplicate_percentage = (
        (duplicate_rows / rows) * 100
        if rows
        else 0.0
    )

    missing_by_column = {
        str(column): int(
            dataframe[column]
            .isna()
            .sum()
        )
        for column in dataframe.columns
    }

    dtype_map = {
        str(column): str(dtype)
        for column, dtype
        in dataframe.dtypes.items()
    }

    memory_usage_bytes = int(
        dataframe.memory_usage(
            deep=True
        ).sum()
    )

    return {
        "rows": rows,
        "columns": columns,

        "column_names": [
            str(column)
            for column in dataframe.columns
        ],

        "numeric_columns": numeric_columns,

        "categorical_columns": categorical_columns,

        "datetime_columns": datetime_columns,

        "missing_values": missing_values,

        "missing_by_column": missing_by_column,

        "missing_percentage": round(
            missing_percentage,
            4,
        ),

        "duplicate_rows": duplicate_rows,

        "duplicate_percentage": round(
            duplicate_percentage,
            4,
        ),

        "memory_usage_bytes": memory_usage_bytes,

        "memory_usage_mb": round(
            memory_usage_bytes
            / (1024 * 1024),
            4,
        ),

        "dtypes": dtype_map,
    }


# ============================================================
# TARGET COLUMN RESOLUTION
# ============================================================

def resolve_target_column(
    dataframe: pd.DataFrame,
    target: str | None,
) -> str | None:
    """
    Resolve target column safely.

    If target is not provided, return None.

    The orchestrator can then decide whether a target
    is required for a particular analysis.
    """

    if target is None:
        return None

    requested = target.strip()

    if not requested:
        return None

    # Exact match
    if requested in dataframe.columns:
        return requested

    # Case-insensitive match
    matches = [
        str(column)
        for column in dataframe.columns
        if str(column).strip().lower()
        == requested.lower()
    ]

    if len(matches) == 1:
        return matches[0]

    available = [
        str(column)
        for column in dataframe.columns
    ]

    raise HTTPException(
        status_code=400,
        detail=(
            f"Target column '{target}' was not found. "
            f"Available columns: {available}"
        ),
    )


# ============================================================
# CSV UPLOAD READER
# ============================================================

async def read_csv_upload(
    file: UploadFile,
) -> pd.DataFrame:
    """
    Read an uploaded CSV file.
    """

    # --------------------------------------------------------
    # Filename
    # --------------------------------------------------------

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="Uploaded file has no filename.",
        )

    filename = file.filename.lower()

    if not filename.endswith(".csv"):

        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported file format. "
                "NEXUS AI API currently accepts CSV files."
            ),
        )

    # --------------------------------------------------------
    # Read bytes
    # --------------------------------------------------------

    try:

        contents = await file.read()

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=(
                f"Unable to read uploaded file: {error}"
            ),
        ) from error

    if not contents:

        raise HTTPException(
            status_code=400,
            detail="Uploaded CSV file is empty.",
        )

    # --------------------------------------------------------
    # Parse CSV
    # --------------------------------------------------------

    dataframe = None

    parsing_errors = []

    # Try UTF-8 first
    for encoding in [
        "utf-8",
        "utf-8-sig",
        "cp1252",
        "latin1",
    ]:

        try:

            dataframe = pd.read_csv(
                io.BytesIO(contents),
                encoding=encoding,
            )

            break

        except Exception as error:

            parsing_errors.append(
                f"{encoding}: {error}"
            )

    if dataframe is None:

        raise HTTPException(
            status_code=400,
            detail=(
                "Unable to parse CSV file. "
                + " | ".join(parsing_errors)
            ),
        )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if dataframe.empty:

        raise HTTPException(
            status_code=400,
            detail="CSV contains no rows.",
        )

    if len(dataframe.columns) == 0:

        raise HTTPException(
            status_code=400,
            detail="CSV contains no columns.",
        )

    # --------------------------------------------------------
    # Normalize column names
    # --------------------------------------------------------

    dataframe.columns = [
        str(column).strip()
        for column in dataframe.columns
    ]

    # Check duplicate column names
    if dataframe.columns.duplicated().any():

        duplicated_columns = [
            str(column)
            for column in dataframe.columns[
                dataframe.columns.duplicated()
            ]
        ]

        raise HTTPException(
            status_code=400,
            detail=(
                "CSV contains duplicate column names: "
                f"{duplicated_columns}"
            ),
        )

    return dataframe


# ============================================================
# RUN ORCHESTRATOR
# ============================================================

def run_nexus_analysis(
    dataframe: pd.DataFrame,
    target: str | None,
) -> dict[str, Any]:
    """
    Execute the NEXUS AI analysis engine.
    """

    try:

        orchestrator = (
            AdvancedNexusOrchestrator()
        )

        results = orchestrator.execute(
            dataframe,
            target=target,
        )

    except Exception as error:

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail={
                "message": (
                    "NEXUS AI analysis failed."
                ),
                "error": str(error),
            },
        ) from error

    if not isinstance(
        results,
        dict,
    ):

        raise HTTPException(
            status_code=500,
            detail=(
                "NEXUS AI orchestrator returned "
                "an invalid result."
            ),
        )

    return json_safe(results)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root() -> dict[str, Any]:

    return {
        "success": True,

        "platform": APP_NAME,

        "name": APP_NAME,

        "description": APP_DESCRIPTION,

        "api_version": API_VERSION,

        "engine_version": ENGINE_VERSION,

        "status": "online",

        "timestamp": utc_now(),

        "endpoints": {
            "root": "/",
            "health": "/health",
            "version": "/version",
            "docs": "/docs",
            "redoc": "/redoc",
            "openapi": "/openapi.json",
            "preview": "POST /preview",
            "profile": "POST /profile",
            "analyze": "POST /analyze",
            "full_analysis": "POST /analyze/full",
        },
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health() -> dict[str, Any]:

    return {
        "success": True,

        "status": "healthy",

        "service": "nexus-ai-api",

        "platform": APP_NAME,

        "api_version": API_VERSION,

        "engine_version": ENGINE_VERSION,

        "timestamp": utc_now(),

        "details": {
            "api": "online",
            "analytics": "available",
            "orchestrator": "available",
        },
    }


# ============================================================
# VERSION
# ============================================================

@app.get("/version")
def version() -> dict[str, Any]:

    return {
        "success": True,

        "platform": APP_NAME,

        "api_version": API_VERSION,

        "engine_version": ENGINE_VERSION,

        "timestamp": utc_now(),
    }


# ============================================================
# PREVIEW DATASET
# ============================================================

@app.post("/preview")
async def preview_dataset(
    file: UploadFile = File(...),
) -> dict[str, Any]:

    dataframe = await read_csv_upload(file)

    validation = validate_dataframe(
        dataframe
    )

    preview_rows = min(
        len(dataframe),
        20,
    )

    preview = dataframe.head(
        preview_rows
    )

    return {
        **base_response_metadata(),

        "success": True,

        "filename": file.filename,

        "timestamp": utc_now(),

        "rows": validation["rows"],

        "columns": validation["columns"],

        "preview_rows": preview_rows,

        "column_names": validation[
            "column_names"
        ],

        "data": json_safe(preview),
    }


# ============================================================
# PROFILE DATASET
# ============================================================

@app.post("/profile")
async def profile_dataset(
    file: UploadFile = File(...),
) -> dict[str, Any]:

    dataframe = await read_csv_upload(file)

    profile = validate_dataframe(
        dataframe
    )

    return {
        **base_response_metadata(),

        "success": True,

        "filename": file.filename,

        "timestamp": utc_now(),

        **profile,
    }


# ============================================================
# STANDARD ANALYSIS
# ============================================================

@app.post("/analyze")
async def analyze_dataset(
    file: UploadFile = File(...),
    target: str | None = None,
) -> dict[str, Any]:

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    dataframe = await read_csv_upload(
        file
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validation = validate_dataframe(
        dataframe
    )

    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    target_column = resolve_target_column(
        dataframe,
        target,
    )

    # --------------------------------------------------------
    # Analysis
    # --------------------------------------------------------

    results = run_nexus_analysis(
        dataframe,
        target_column,
    )

    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {
        **base_response_metadata(),

        "success": True,

        "status": "success",

        "analysis_type": "standard",

        "filename": file.filename,

        "target": target_column,

        "rows": validation["rows"],

        "columns": validation["columns"],

        "timestamp": utc_now(),

        "validation": json_safe(
            validation
        ),

        "results": results,
    }


# ============================================================
# FULL ANALYSIS
# ============================================================

@app.post("/analyze/full")
async def full_analysis(
    file: UploadFile = File(...),
    target: str | None = None,
) -> dict[str, Any]:

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    dataframe = await read_csv_upload(
        file
    )

    # --------------------------------------------------------
    # Profile
    # --------------------------------------------------------

    validation = validate_dataframe(
        dataframe
    )

    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    target_column = resolve_target_column(
        dataframe,
        target,
    )

    # --------------------------------------------------------
    # Execute complete NEXUS pipeline
    # --------------------------------------------------------

    results = run_nexus_analysis(
        dataframe,
        target_column,
    )

    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {
        **base_response_metadata(),

        "success": True,

        "status": "success",

        "analysis_type": "full",

        "filename": file.filename,

        "target": target_column,

        "rows": validation["rows"],

        "columns": validation["columns"],

        "timestamp": utc_now(),

        "validation": json_safe(
            validation
        ),

        "results": results,
    }


# ============================================================
# DEVELOPMENT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )