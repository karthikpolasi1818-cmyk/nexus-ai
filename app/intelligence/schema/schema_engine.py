from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd


ENGINE_VERSION = "6.9.1"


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
        return value if math.isfinite(value) else None

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, dict):
        return {
            str(k): _safe_value(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [
            _safe_value(v)
            for v in value
        ]

    return value


# ============================================================
# NAME NORMALIZATION
# ============================================================

def _normalize_name(name: Any) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(name).strip().lower(),
    ).strip("_")


def _tokenize(name: Any) -> list[str]:
    normalized = _normalize_name(name)

    if not normalized:
        return []

    return normalized.split("_")


def _pattern_match(
    name: str,
    patterns: list[str],
) -> bool:
    normalized = _normalize_name(name)
    tokens = set(_tokenize(name))

    for pattern in patterns:
        if pattern.startswith("TOKEN:"):
            token = pattern.replace(
                "TOKEN:",
                "",
                1,
            )

            if token in tokens:
                return True

        elif re.search(
            pattern,
            normalized,
        ):
            return True

    return False


# ============================================================
# IDENTIFIER PATTERNS
# ============================================================

IDENTIFIER_PATTERNS = [
    r"^id$",
    r"_id$",
    r"^id_",
    r"identifier",
    r"uuid",
    r"guid",
    r"customer_id",
    r"order_id",
    r"transaction_id",
    r"invoice_id",
    r"employee_id",
    r"account_id",
    r"record_id",
]


# ============================================================
# DATE PATTERNS
# ============================================================

DATE_PATTERNS = [
    r"date",
    r"time",
    r"timestamp",
    r"datetime",
    r"created",
    r"updated",
    r"start_date",
    r"end_date",
]


# ============================================================
# TARGET PATTERNS
# ============================================================

TARGET_PATTERNS = [
    r"target",
    r"label",
    r"outcome",
    r"profit",
    r"revenue",
    r"sales",
    r"price",
    r"amount",
    r"income",
    r"loss",
    r"score",
    r"churn",
    r"default",
    r"fraud",
    r"status",
]


# ============================================================
# TREATMENT PATTERNS
# ============================================================

TREATMENT_PATTERNS = [
    r"treatment",
    r"intervention",
    r"discount",
    r"price",
    r"promotion",
    r"campaign",
    r"offer",
    r"exposure",
    r"policy",
]


# ============================================================
# DERIVED METRIC PATTERNS
# ============================================================

DERIVED_PATTERNS = [
    r"margin",
    r"ratio",
    r"percentage",
    r"percent",
    r"pct",
    r"rate",
    r"share",
    r"growth",
    r"change",
]


# ============================================================
# IDENTIFIER DETECTION
# ============================================================

def _is_identifier(
    df: pd.DataFrame,
    column: str,
) -> tuple[bool, str]:

    series = df[column]

    normalized = _normalize_name(column)

    # --------------------------------------------------------
    # Strong name-based identification
    # --------------------------------------------------------

    if _pattern_match(
        normalized,
        IDENTIFIER_PATTERNS,
    ):
        return True, "name_pattern"

    # --------------------------------------------------------
    # Empty columns are not automatically IDs
    # --------------------------------------------------------

    if len(series) == 0:
        return False, ""

    # --------------------------------------------------------
    # Unique-ratio heuristic is ONLY applied to
    # non-numeric / object-like columns.
    #
    # This prevents business measures such as Sales,
    # Revenue, Amount or Profit from becoming IDs merely
    # because their values happen to be mostly unique.
    # --------------------------------------------------------

    if not pd.api.types.is_numeric_dtype(series):

        unique_ratio = (
            series.nunique(dropna=True)
            / len(series)
        )

        if unique_ratio >= 0.995:
            return True, "near_unique_text"

    return False, ""


# ============================================================
# DATE DETECTION
# ============================================================

def _is_date_column(
    series: pd.Series,
    column: str,
) -> tuple[bool, str]:

    if _pattern_match(
        column,
        DATE_PATTERNS,
    ):
        return True, "name_pattern"

    if pd.api.types.is_datetime64_any_dtype(
        series
    ):
        return True, "datetime_dtype"

    # --------------------------------------------------------
    # Only attempt parsing for object/string columns.
    # Avoid parsing numeric columns as dates.
    # --------------------------------------------------------

    if not (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):
        return False, ""

    sample = series.dropna().head(100)

    if len(sample) < 10:
        return False, ""

    # --------------------------------------------------------
    # Suppress format-inference warnings because this is
    # only a heuristic check. The actual date engine can
    # later use explicit formats.
    # --------------------------------------------------------

    with pd.option_context(
        "future.no_silent_downcasting",
        True,
    ):
        parsed = pd.to_datetime(
            sample,
            errors="coerce",
            format="mixed",
        )

    success_rate = float(
        parsed.notna().mean()
    )

    if success_rate >= 0.85:
        return True, "parseable_datetime"

    return False, ""


# ============================================================
# COLUMN PROFILE
# ============================================================

def _profile_column(
    df: pd.DataFrame,
    column: str,
) -> dict[str, Any]:

    series = df[column]

    row_count = len(series)

    missing_count = int(
        series.isna().sum()
    )

    missing_pct = (
        missing_count
        / row_count
        * 100
        if row_count
        else 0.0
    )

    unique_count = int(
        series.nunique(
            dropna=True
        )
    )

    unique_ratio = (
        unique_count
        / row_count
        if row_count
        else 0.0
    )

    is_numeric = bool(
        pd.api.types.is_numeric_dtype(
            series
        )
    )

    is_boolean = bool(
        pd.api.types.is_bool_dtype(
            series
        )
    )

    is_date, date_reason = (
        _is_date_column(
            series,
            column,
        )
    )

    identifier, identifier_reason = (
        _is_identifier(
            df,
            column,
        )
    )

    constant = unique_count <= 1

    if is_numeric:
        inferred_type = "numeric"

    elif is_boolean:
        inferred_type = "boolean"

    elif is_date:
        inferred_type = "datetime"

    elif pd.api.types.is_categorical_dtype(
        series
    ):
        inferred_type = "categorical"

    else:
        inferred_type = (
            "text_or_categorical"
        )

    cardinality = "low"

    if unique_ratio >= 0.50:
        cardinality = "high"

    elif unique_ratio >= 0.10:
        cardinality = "medium"

    potentially_derived = (
        _pattern_match(
            column,
            DERIVED_PATTERNS,
        )
    )

    target_candidate = (
        _pattern_match(
            column,
            TARGET_PATTERNS,
        )
        and not identifier
        and is_numeric
        and not potentially_derived
    )

    treatment_candidate = (
        _pattern_match(
            column,
            TREATMENT_PATTERNS,
        )
        and not identifier
        and not potentially_derived
    )

    return {
        "name": str(column),
        "normalized_name": _normalize_name(
            column
        ),
        "dtype": str(series.dtype),
        "inferred_type": inferred_type,
        "numeric": is_numeric,
        "categorical": (
            not is_numeric
            and not is_date
            and not is_boolean
        ),
        "datetime": is_date,
        "boolean": is_boolean,
        "rows": row_count,
        "missing_count": missing_count,
        "missing_pct": round(
            missing_pct,
            4,
        ),
        "unique_count": unique_count,
        "unique_ratio": round(
            unique_ratio,
            6,
        ),
        "cardinality": cardinality,
        "constant": constant,
        "identifier": identifier,
        "identifier_reason": identifier_reason,
        "date_detection_reason": date_reason,
        "potentially_derived": (
            potentially_derived
        ),
        "target_candidate": (
            target_candidate
        ),
        "treatment_candidate": (
            treatment_candidate
        ),
    }


# ============================================================
# DATASET PROFILE
# ============================================================

def profile_dataset(
    df: pd.DataFrame,
) -> dict[str, Any]:

    if not isinstance(
        df,
        pd.DataFrame,
    ):
        raise TypeError(
            "Schema Intelligence requires "
            "a pandas DataFrame."
        )

    rows, columns = df.shape

    profiles = [
        _profile_column(
            df,
            column,
        )
        for column in df.columns
    ]

    numeric_columns = [
        p["name"]
        for p in profiles
        if p["numeric"]
        and not p["identifier"]
    ]

    all_numeric_columns = [
        p["name"]
        for p in profiles
        if p["numeric"]
    ]

    categorical_columns = [
        p["name"]
        for p in profiles
        if p["categorical"]
    ]

    datetime_columns = [
        p["name"]
        for p in profiles
        if p["datetime"]
    ]

    identifier_columns = [
        p["name"]
        for p in profiles
        if p["identifier"]
    ]

    constant_columns = [
        p["name"]
        for p in profiles
        if p["constant"]
    ]

    high_cardinality_columns = [
        p["name"]
        for p in profiles
        if p["cardinality"] == "high"
        and not p["identifier"]
    ]

    target_candidates = [
        p["name"]
        for p in profiles
        if p["target_candidate"]
    ]

    treatment_candidates = [
        p["name"]
        for p in profiles
        if p["treatment_candidate"]
    ]

    derived_candidates = [
        p["name"]
        for p in profiles
        if p["potentially_derived"]
    ]

    duplicate_rows = int(
        df.duplicated().sum()
    )

    total_missing = int(
        df.isna().sum().sum()
    )

    missing_cells = rows * columns

    missing_pct = (
        total_missing
        / missing_cells
        * 100
        if missing_cells
        else 0.0
    )

    return {
        "engine_version": ENGINE_VERSION,
        "rows": int(rows),
        "columns": int(columns),
        "column_profiles": profiles,
        "numeric_columns": numeric_columns,
        "all_numeric_columns": (
            all_numeric_columns
        ),
        "categorical_columns": (
            categorical_columns
        ),
        "datetime_columns": (
            datetime_columns
        ),
        "identifier_columns": (
            identifier_columns
        ),
        "constant_columns": (
            constant_columns
        ),
        "high_cardinality_columns": (
            high_cardinality_columns
        ),
        "target_candidates": (
            target_candidates
        ),
        "treatment_candidates": (
            treatment_candidates
        ),
        "derived_candidates": (
            derived_candidates
        ),
        "duplicate_rows": duplicate_rows,
        "duplicate_row_pct": round(
            (
                duplicate_rows
                / rows
                * 100
                if rows
                else 0.0
            ),
            4,
        ),
        "total_missing_cells": (
            total_missing
        ),
        "missing_cell_pct": round(
            missing_pct,
            4,
        ),
    }


# ============================================================
# DATASET TYPE
# ============================================================

def infer_dataset_type(
    profile: dict[str, Any],
) -> dict[str, Any]:

    rows = profile["rows"]

    numeric = len(
        profile["numeric_columns"]
    )

    categorical = len(
        profile["categorical_columns"]
    )

    dates = len(
        profile["datetime_columns"]
    )

    targets = len(
        profile["target_candidates"]
    )

    treatments = len(
        profile["treatment_candidates"]
    )

    if rows == 0:
        dataset_type = "empty"

    elif targets > 0 and treatments > 0:
        dataset_type = (
            "business_decision_dataset"
        )

    elif targets > 0:
        dataset_type = (
            "supervised_learning_candidate"
        )

    elif dates > 0 and numeric > 0:
        dataset_type = (
            "time_series_or_business_dataset"
        )

    elif numeric >= 2 and categorical >= 1:
        dataset_type = "mixed_tabular"

    elif numeric >= 2:
        dataset_type = "numeric_analytical"

    elif categorical >= 1:
        dataset_type = "categorical_tabular"

    else:
        dataset_type = "general_tabular"

    return {
        "type": dataset_type,
        "reason": {
            "rows": rows,
            "numeric_columns": numeric,
            "categorical_columns": categorical,
            "datetime_columns": dates,
            "target_candidates": targets,
            "treatment_candidates": treatments,
        },
    }


# ============================================================
# DATA QUALITY
# ============================================================

def build_quality_intelligence(
    profile: dict[str, Any],
) -> dict[str, Any]:

    warnings: list[str] = []

    severity = "LOW"

    if profile[
        "missing_cell_pct"
    ] > 20:

        warnings.append(
            "More than 20% of dataset "
            "cells are missing."
        )

        severity = "HIGH"

    elif profile[
        "missing_cell_pct"
    ] > 5:

        warnings.append(
            "Dataset contains meaningful "
            "missing-value volume."
        )

        severity = "MEDIUM"

    if profile[
        "duplicate_row_pct"
    ] > 5:

        warnings.append(
            "More than 5% of rows are duplicates."
        )

        severity = "HIGH"

    elif profile[
        "duplicate_rows"
    ] > 0:

        warnings.append(
            "Duplicate rows were detected."
        )

    if profile[
        "constant_columns"
    ]:

        warnings.append(
            "Constant columns were detected: "
            + ", ".join(
                profile[
                    "constant_columns"
                ]
            )
        )

    if profile[
        "identifier_columns"
    ]:

        warnings.append(
            "Identifier-like columns should "
            "normally be excluded from "
            "statistical and ML modeling."
        )

    if profile[
        "high_cardinality_columns"
    ]:

        warnings.append(
            "High-cardinality categorical "
            "columns may require special "
            "encoding or grouping."
        )

    if profile[
        "derived_candidates"
    ]:

        warnings.append(
            "Derived metric candidates were "
            "detected: "
            + ", ".join(
                profile[
                    "derived_candidates"
                ]
            )
        )

    return {
        "quality_status": (
            "ATTENTION"
            if warnings
            else "GOOD"
        ),
        "severity": severity,
        "warnings": warnings,
    }


# ============================================================
# AUTOMATIC ROLES
# ============================================================

def infer_roles(
    profile: dict[str, Any],
) -> dict[str, Any]:

    profiles = profile[
        "column_profiles"
    ]

    identifiers = [
        p["name"]
        for p in profiles
        if p["identifier"]
    ]

    dates = [
        p["name"]
        for p in profiles
        if p["datetime"]
    ]

    targets = [
        p["name"]
        for p in profiles
        if p["target_candidate"]
    ]

    treatments = [
        p["name"]
        for p in profiles
        if p["treatment_candidate"]
    ]

    derived = [
        p["name"]
        for p in profiles
        if p["potentially_derived"]
    ]

    return {
        "identifier_columns": identifiers,
        "datetime_columns": dates,
        "target_candidates": targets,
        "treatment_candidates": treatments,
        "derived_candidates": derived,
    }


# ============================================================
# RECOMMENDATIONS
# ============================================================

def build_recommendations(
    profile: dict[str, Any],
    dataset_type: dict[str, Any],
    quality: dict[str, Any],
) -> list[dict[str, Any]]:

    recommendations: list[
        dict[str, Any]
    ] = []

    if profile[
        "identifier_columns"
    ]:

        recommendations.append({
            "priority": "HIGH",
            "category": "modeling",
            "recommendation": (
                "Exclude identifier-like columns "
                "from ML and correlation modeling "
                "unless explicitly needed."
            ),
        })

    if profile[
        "datetime_columns"
    ]:

        recommendations.append({
            "priority": "MEDIUM",
            "category": "temporal",
            "recommendation": (
                "Extract temporal features and "
                "evaluate time-based patterns "
                "and forecasting opportunities."
            ),
        })

    if profile[
        "target_candidates"
    ]:

        recommendations.append({
            "priority": "HIGH",
            "category": "prediction",
            "recommendation": (
                "Evaluate candidate target variables "
                "using leakage-aware supervised learning."
            ),
        })

    if profile[
        "derived_candidates"
    ]:

        recommendations.append({
            "priority": "MEDIUM",
            "category": "feature_engineering",
            "recommendation": (
                "Review derived metrics for leakage "
                "before using them as predictive targets "
                "or features."
            ),
        })

    if profile[
        "treatment_candidates"
    ]:

        recommendations.append({
            "priority": "MEDIUM",
            "category": "causal",
            "recommendation": (
                "Evaluate treatment candidates for "
                "causal analysis only after temporal "
                "and process validation."
            ),
        })

    if quality[
        "warnings"
    ]:

        recommendations.append({
            "priority": quality[
                "severity"
            ],
            "category": "data_quality",
            "recommendation": (
                "Resolve or explicitly account "
                "for detected data-quality risks "
                "before high-stakes decisions."
            ),
        })

    recommendations.append({
        "priority": "MEDIUM",
        "category": "intelligence",
        "recommendation": (
            "Route dataset through the "
            f"{dataset_type['type']} "
            "intelligence workflow."
        ),
    })

    return recommendations


# ============================================================
# MAIN ENGINE
# ============================================================

def run_schema_intelligence(
    df: pd.DataFrame,
) -> dict[str, Any]:

    profile = profile_dataset(df)

    dataset_type = infer_dataset_type(
        profile
    )

    quality = build_quality_intelligence(
        profile
    )

    roles = infer_roles(
        profile
    )

    recommendations = (
        build_recommendations(
            profile,
            dataset_type,
            quality,
        )
    )

    result = {
        "success": True,
        "engine": "schema_intelligence",
        "engine_version": ENGINE_VERSION,
        "dataset_type": dataset_type,
        "roles": roles,
        "profile": profile,
        "quality": quality,
        "recommendations": recommendations,
    }

    return _safe_value(result)


# ============================================================
# COMPATIBILITY ALIAS
# ============================================================

def analyze_schema(
    df: pd.DataFrame,
) -> dict[str, Any]:

    return run_schema_intelligence(df)