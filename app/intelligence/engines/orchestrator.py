from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ENGINE_VERSION = "6.9.1"


# ============================================================
# ENGINE IMPORTS
# ============================================================

from app.intelligence.anomaly.anomaly_engine import (
    run_anomaly_intelligence,
)

from app.intelligence.causal.causal_engine import (
    run_causal_intelligence,
)

from app.intelligence.decision.decision_engine import (
    run_decision_intelligence,
)

from app.intelligence.rca.root_cause_engine import (
    run_root_cause_intelligence,
)

from app.intelligence.schema.schema_engine import (
    run_schema_intelligence,
)

from app.intelligence.ml.predictive_engine import (
    run_predictive_intelligence,
)

from app.intelligence.statistics import (
    correlation_analysis,
    group_comparison,
)


# ============================================================
# OPTIONAL ENGINES
# ============================================================

try:
    import duckdb

    DUCKDB_AVAILABLE = True
except Exception:
    duckdb = None
    DUCKDB_AVAILABLE = False


try:
    import polars as pl

    POLARS_AVAILABLE = True
except Exception:
    pl = None
    POLARS_AVAILABLE = False


# ============================================================
# JSON SAFETY
# ============================================================

def _safe_value(value: Any) -> Any:

    if value is None:
        return None

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        value = float(value)

        if np.isfinite(value):
            return value

        return None

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, float):

        if np.isfinite(value):
            return value

        return None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {
            str(key): _safe_value(value)
            for key, value in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [
            _safe_value(item)
            for item in value
        ]

    return value


def _json_safe(
    data: Any,
) -> Any:

    return json.loads(
        json.dumps(
            _safe_value(data),
            allow_nan=False,
        )
    )


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset(
    file_path: str | Path,
) -> pd.DataFrame:

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    suffix = path.suffix.lower()

    if suffix == ".csv":

        df = pd.read_csv(path)

    elif suffix in {
        ".xlsx",
        ".xls",
    }:

        df = pd.read_excel(path)

    elif suffix == ".json":

        df = pd.read_json(path)

    elif suffix == ".parquet":

        df = pd.read_parquet(path)

    else:

        raise ValueError(
            "Unsupported dataset format: "
            f"{suffix}. Supported formats: "
            "CSV, XLSX, XLS, JSON, Parquet."
        )

    if not isinstance(
        df,
        pd.DataFrame,
    ):

        raise TypeError(
            "Loaded dataset is not a pandas DataFrame."
        )

    return normalize_dataframe(df)


# ============================================================
# DATAFRAME NORMALIZATION
# ============================================================

def normalize_dataframe(
    df: pd.DataFrame,
) -> pd.DataFrame:

    result = df.copy()

    # Remove completely empty rows.
    result = result.dropna(
        how="all"
    ).reset_index(
        drop=True
    )

    # Normalize column names while preserving
    # readability and uniqueness.
    original_columns = list(
        result.columns
    )

    normalized_columns = []

    used = {}

    for column in original_columns:

        name = str(column).strip()

        if not name:
            name = "unnamed_column"

        count = used.get(
            name,
            0,
        )

        used[name] = count + 1

        if count:
            name = f"{name}_{count + 1}"

        normalized_columns.append(
            name
        )

    result.columns = normalized_columns

    return result


# ============================================================
# SAFE ENGINE EXECUTION
# ============================================================

def _safe_engine_run(
    name: str,
    function,
    *args,
    **kwargs,
) -> tuple[Any, str | None]:

    try:

        result = function(
            *args,
            **kwargs,
        )

        return result, None

    except Exception as error:

        return (
            {
                "success": False,
                "engine": name,
                "error": str(error),
            },
            str(error),
        )


# ============================================================
# CORE KPIs
# ============================================================

def _find_column(
    df: pd.DataFrame,
    candidates: list[str],
) -> str | None:

    normalized = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        key = candidate.lower()

        if key in normalized:
            return normalized[key]

    return None


def _calculate_core_kpis(
    df: pd.DataFrame,
) -> dict[str, Any]:

    sales_column = _find_column(
        df,
        [
            "sales",
            "revenue",
            "total_sales",
            "amount",
        ],
    )

    profit_column = _find_column(
        df,
        [
            "profit",
            "net_profit",
            "income",
        ],
    )

    margin_column = _find_column(
        df,
        [
            "profit_margin",
            "margin",
            "net_margin",
        ],
    )

    kpis: dict[str, Any] = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "total_sales": 0.0,
        "net_profit": 0.0,
        "total_loss": 0.0,
        "loss_records": 0,
        "loss_rate_pct": 0.0,
        "profitable_records": 0,
        "net_margin": 0.0,
    }

    if sales_column is not None:

        sales = pd.to_numeric(
            df[sales_column],
            errors="coerce",
        )

        kpis["total_sales"] = float(
            sales.sum()
        )

    if profit_column is not None:

        profit = pd.to_numeric(
            df[profit_column],
            errors="coerce",
        )

        valid_profit = profit.dropna()

        losses = valid_profit[
            valid_profit < 0
        ]

        profits = valid_profit[
            valid_profit > 0
        ]

        kpis["net_profit"] = float(
            valid_profit.sum()
        )

        kpis["total_loss"] = float(
            -losses.sum()
        )

        kpis["loss_records"] = int(
            len(losses)
        )

        kpis["profitable_records"] = int(
            len(profits)
        )

        kpis["loss_rate_pct"] = (
            float(
                len(losses)
                / len(valid_profit)
                * 100
            )
            if len(valid_profit)
            else 0.0
        )

    if margin_column is not None:

        margin = pd.to_numeric(
            df[margin_column],
            errors="coerce",
        )

        kpis["net_margin"] = float(
            margin.mean()
        )

    elif (
        sales_column is not None
        and profit_column is not None
    ):

        sales_total = kpis[
            "total_sales"
        ]

        if sales_total:

            kpis["net_margin"] = (
                kpis["net_profit"]
                / sales_total
                * 100
            )

    return _json_safe(kpis)


# ============================================================
# DATA ENGINE VALIDATION
# ============================================================

def _validate_with_duckdb(
    df: pd.DataFrame,
) -> dict[str, Any]:

    if not DUCKDB_AVAILABLE:

        return {
            "available": False,
            "rows": None,
            "status": "NOT_AVAILABLE",
        }

    try:

        connection = duckdb.connect(
            database=":memory:"
        )

        rows = connection.execute(
            "SELECT COUNT(*) FROM df"
        ).fetchone()[0]

        connection.close()

        return {
            "available": True,
            "rows": int(rows),
            "status": "OK",
        }

    except Exception as error:

        return {
            "available": True,
            "rows": None,
            "status": "ERROR",
            "error": str(error),
        }


def _validate_with_polars(
    df: pd.DataFrame,
) -> dict[str, Any]:

    if not POLARS_AVAILABLE:

        return {
            "available": False,
            "rows": None,
            "columns": None,
            "status": "NOT_AVAILABLE",
        }

    try:

        frame = pl.from_pandas(
            df
        )

        return {
            "available": True,
            "rows": int(frame.height),
            "columns": int(frame.width),
            "status": "OK",
        }

    except Exception as error:

        return {
            "available": True,
            "rows": None,
            "columns": None,
            "status": "ERROR",
            "error": str(error),
        }


# ============================================================
# STATISTICS COMPATIBILITY
# ============================================================

def _run_statistics(
    df: pd.DataFrame,
) -> dict[str, Any]:

    correlations = correlation_analysis(
        df
    )

    return {
        "engine_version": "6.3",
        "correlations": correlations,
        "numeric_summary": {},
        "outliers": {},
        "insights": [],
    }


# ============================================================
# DATA PREVIEW
# ============================================================

def _build_preview(
    df: pd.DataFrame,
    limit: int = 10,
) -> list[dict[str, Any]]:

    preview = df.head(
        limit
    ).copy()

    records = preview.to_dict(
        orient="records"
    )

    return _json_safe(
        records
    )


# ============================================================
# SYSTEM STATUS
# ============================================================

def _build_system_status(
    results: dict[str, Any],
) -> dict[str, bool]:

    engines = [
        "schema",
        "profiling",
        "statistics",
        "predictive",
        "anomaly",
        "root_cause",
        "causal",
        "decision",
    ]

    status = {}

    for engine in engines:

        if engine == "schema":

            key = "schema"

        else:

            key = engine

        value = results.get(
            key
        )

        if isinstance(
            value,
            dict,
        ):

            status[key] = (
                value.get(
                    "success",
                    True,
                )
                is not False
            )

        else:

            status[key] = value is not None

    return status


# ============================================================
# UNIFIED INTELLIGENCE
# ============================================================

def run_unified_intelligence(
    df: pd.DataFrame,
    filename: str = "dataset",
) -> dict[str, Any]:

    df = normalize_dataframe(
        df
    )

    engine_errors: dict[
        str,
        str,
    ] = {}

    results: dict[
        str,
        Any,
    ] = {}

    # --------------------------------------------------------
    # 1. SCHEMA INTELLIGENCE
    # --------------------------------------------------------

    schema_result, error = (
        _safe_engine_run(
            "schema",
            run_schema_intelligence,
            df,
        )
    )

    results["schema"] = (
        schema_result
    )

    if error:
        engine_errors[
            "schema"
        ] = error

    # --------------------------------------------------------
    # 2. CORE PROFILING
    # --------------------------------------------------------

    metadata = {
        "filename": filename,
        "rows": int(len(df)),
        "columns": int(
            len(df.columns)
        ),
        "column_names": [
            str(column)
            for column in df.columns
        ],
        "dtypes": {
            str(column): str(
                dtype
            )
            for column, dtype
            in df.dtypes.items()
        },
    }

    results["profiling"] = {
        "success": True,
        "metadata": metadata,
    }

    # --------------------------------------------------------
    # 3. STATISTICS
    # --------------------------------------------------------

    statistics_result, error = (
        _safe_engine_run(
            "statistics",
            _run_statistics,
            df,
        )
    )

    results["statistics"] = (
        statistics_result
    )

    if error:
        engine_errors[
            "statistics"
        ] = error

    # --------------------------------------------------------
    # 4. PREDICTIVE
    # --------------------------------------------------------

    predictive_result, error = (
        _safe_engine_run(
            "predictive",
            run_predictive_intelligence,
            df,
        )
    )

    results["predictive"] = (
        predictive_result
    )

    if error:
        engine_errors[
            "predictive"
        ] = error

    # --------------------------------------------------------
    # 5. ANOMALY
    # --------------------------------------------------------

    anomaly_result, error = (
        _safe_engine_run(
            "anomaly",
            run_anomaly_intelligence,
            df,
        )
    )

    results["anomaly"] = (
        anomaly_result
    )

    if error:
        engine_errors[
            "anomaly"
        ] = error

    # --------------------------------------------------------
    # 6. ROOT CAUSE
    # --------------------------------------------------------

    rca_result, error = (
        _safe_engine_run(
            "root_cause",
            run_root_cause_intelligence,
            df,
        )
    )

    results["root_cause"] = (
        rca_result
    )

    if error:
        engine_errors[
            "root_cause"
        ] = error

    # --------------------------------------------------------
    # 7. CAUSAL
    # --------------------------------------------------------

    causal_result, error = (
        _safe_engine_run(
            "causal",
            run_causal_intelligence,
            df,
        )
    )

    results["causal"] = (
        causal_result
    )

    if error:
        engine_errors[
            "causal"
        ] = error

    # --------------------------------------------------------
    # 8. CORE KPIs
    # --------------------------------------------------------

    kpis = _calculate_core_kpis(
        df
    )

    results["kpis"] = kpis

    # --------------------------------------------------------
    # 9. DECISION INTELLIGENCE
    # --------------------------------------------------------

    decision_result, error = (
        _safe_engine_run(
            "decision",
            run_decision_intelligence,
            rca_result,
            statistics_result,
            predictive_result,
            anomaly_result,
        )
    )

    results["decision"] = (
        decision_result
    )

    if error:
        engine_errors[
            "decision"
        ] = error

    # --------------------------------------------------------
    # 10. ENGINE VALIDATION
    # --------------------------------------------------------

    duckdb_validation = (
        _validate_with_duckdb(
            df
        )
    )

    polars_validation = (
        _validate_with_polars(
            df
        )
    )

    # --------------------------------------------------------
    # 11. SYSTEM STATUS
    # --------------------------------------------------------

    system_status = (
        _build_system_status(
            results
        )
    )

    # --------------------------------------------------------
    # 12. FINAL RESPONSE
    # --------------------------------------------------------

    response = {
        "success": (
            len(engine_errors) == 0
        ),
        "version": ENGINE_VERSION,
        "engine_version": ENGINE_VERSION,
        "filename": filename,
        "metadata": metadata,
        "kpis": kpis,
        "schema": results.get(
            "schema"
        ),
        "profiling": results.get(
            "profiling"
        ),
        "statistics": results.get(
            "statistics"
        ),
        "predictive": results.get(
            "predictive"
        ),
        "anomaly": results.get(
            "anomaly"
        ),
        "root_cause": results.get(
            "root_cause"
        ),
        "causal": results.get(
            "causal"
        ),
        "decision_intelligence": (
            results.get(
                "decision"
            )
        ),
        "data_validation": {
            "duckdb": duckdb_validation,
            "polars": polars_validation,
        },
        "preview": _build_preview(
            df
        ),
        "system_status": system_status,
        "engine_errors": engine_errors,
    }

    return _json_safe(
        response
    )


# ============================================================
# FILE-BASED ENTRY POINT
# ============================================================

def analyze_file(
    file_path: str | Path,
) -> dict[str, Any]:

    path = Path(
        file_path
    )

    df = load_dataset(
        path
    )

    return run_unified_intelligence(
        df,
        filename=path.name,
    )