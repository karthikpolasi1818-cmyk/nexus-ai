from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# NEXUS AI STATISTICS COMPATIBILITY LAYER
# ============================================================
#
# This module provides the public API expected by:
#
#     app.intelligence.engines.orchestrator
#
# Public functions:
#
#     correlation_analysis()
#     group_comparison()
#
# The functions are intentionally kept compatible with the
# existing orchestrator while using robust statistical logic.
# ============================================================


ENGINE_VERSION = "6.3"


# ============================================================
# JSON-SAFE UTILITIES
# ============================================================

def _safe_float(
    value: Any,
    default: float | None = None,
) -> float | None:

    try:
        if value is None:
            return default

        value = float(value)

        if not np.isfinite(value):
            return default

        return value

    except Exception:
        return default


def _safe_int(
    value: Any,
    default: int = 0,
) -> int:

    try:
        return int(value)
    except Exception:
        return default


def _json_safe(value: Any) -> Any:

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            _json_safe(item)
            for item in value
        ]

    if isinstance(value, tuple):
        return [
            _json_safe(item)
            for item in value
        ]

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

    return value


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def correlation_analysis(
    df: pd.DataFrame,
    threshold: float = 0.30,
) -> list[dict[str, Any]]:
    """
    Calculate pairwise Pearson correlations for numeric
    variables.

    Returns a list compatible with the existing orchestrator.

    Parameters
    ----------
    df:
        Input dataframe.

    threshold:
        Minimum absolute correlation required for a relationship
        to be included.

    Returns
    -------
    list[dict]
    """

    if df is None or df.empty:
        return []

    numeric_df = df.select_dtypes(
        include=[np.number]
    ).copy()

    if numeric_df.shape[1] < 2:
        return []

    correlation_matrix = numeric_df.corr(
        method="pearson"
    )

    results: list[dict[str, Any]] = []

    columns = list(
        correlation_matrix.columns
    )

    # --------------------------------------------------------
    # Only take the upper triangle.
    # This prevents duplicate pairs such as:
    #
    # Sales -> Profit
    # Profit -> Sales
    # --------------------------------------------------------

    for i in range(len(columns)):

        column_a = columns[i]

        for j in range(i + 1, len(columns)):

            column_b = columns[j]

            correlation = correlation_matrix.loc[
                column_a,
                column_b,
            ]

            if pd.isna(correlation):
                continue

            correlation = float(correlation)

            if abs(correlation) < threshold:
                continue

            if correlation >= 0.70:
                strength = "VERY_STRONG"
            elif correlation >= 0.50:
                strength = "STRONG"
            elif correlation >= 0.30:
                strength = "MODERATE"
            else:
                strength = "WEAK"

            direction = (
                "POSITIVE"
                if correlation > 0
                else "NEGATIVE"
                if correlation < 0
                else "NONE"
            )

            pair_df = numeric_df[
                [column_a, column_b]
            ].dropna()

            results.append(
                {
                    "variable_1": str(column_a),
                    "variable_2": str(column_b),
                    "correlation": round(
                        correlation,
                        6,
                    ),
                    "absolute_correlation": round(
                        abs(correlation),
                        6,
                    ),
                    "direction": direction,
                    "strength": strength,
                    "sample_size": int(
                        len(pair_df)
                    ),
                    "method": "Pearson",
                    "evidence_type": "ASSOCIATIONAL",
                    "causal_warning": (
                        "Correlation does not establish causation."
                    ),
                }
            )

    # Strongest relationships first.
    results.sort(
        key=lambda item: abs(
            item["correlation"]
        ),
        reverse=True,
    )

    return _json_safe(results)


# ============================================================
# GROUP COMPARISON
# ============================================================

def group_comparison(
    df: pd.DataFrame,
    metric_column: str,
) -> list[dict[str, Any]]:
    """
    Compare numeric business metric across categorical
    dimensions.

    This is used by the existing orchestrator as a general
    business comparison layer.
    """

    if df is None or df.empty:
        return []

    if metric_column not in df.columns:
        return []

    metric = pd.to_numeric(
        df[metric_column],
        errors="coerce",
    )

    working_df = df.copy()

    working_df["__metric__"] = metric

    working_df = working_df[
        working_df["__metric__"].notna()
    ]

    if working_df.empty:
        return []

    results: list[dict[str, Any]] = []

    # --------------------------------------------------------
    # Candidate dimensions
    # --------------------------------------------------------

    dimensions = []

    for column in df.columns:

        if column == metric_column:
            continue

        series = df[column]

        # Object / category / boolean dimensions.
        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_categorical_dtype(series)
            or pd.api.types.is_bool_dtype(series)
        ):

            unique_count = series.nunique(
                dropna=True
            )

            # Avoid extremely high-cardinality identifiers.
            if (
                unique_count >= 2
                and unique_count <= 100
            ):
                dimensions.append(column)

    # --------------------------------------------------------
    # Analyze each dimension
    # --------------------------------------------------------

    for dimension in dimensions:

        grouped = (
            working_df
            .groupby(
                dimension,
                dropna=False,
            )["__metric__"]
            .agg(
                [
                    "count",
                    "sum",
                    "mean",
                    "median",
                    "min",
                    "max",
                ]
            )
            .reset_index()
        )

        if grouped.empty:
            continue

        # Overall metric for contribution calculations.
        total_metric = float(
            working_df["__metric__"].sum()
        )

        for _, row in grouped.iterrows():

            group_value = row[dimension]

            count = _safe_int(
                row["count"]
            )

            total = _safe_float(
                row["sum"],
                0.0,
            ) or 0.0

            mean = _safe_float(
                row["mean"]
            )

            median = _safe_float(
                row["median"]
            )

            minimum = _safe_float(
                row["min"]
            )

            maximum = _safe_float(
                row["max"]
            )

            contribution = None

            if (
                total_metric is not None
                and total_metric != 0
            ):
                contribution = (
                    total
                    / total_metric
                    * 100.0
                )

            results.append(
                {
                    "dimension": str(dimension),
                    "group": (
                        None
                        if pd.isna(group_value)
                        else str(group_value)
                    ),
                    "count": count,
                    "total": round(
                        total,
                        4,
                    ),
                    "mean": _safe_float(
                        mean
                    ),
                    "median": _safe_float(
                        median
                    ),
                    "minimum": _safe_float(
                        minimum
                    ),
                    "maximum": _safe_float(
                        maximum
                    ),
                    "contribution_percent": (
                        round(
                            contribution,
                            4,
                        )
                        if contribution is not None
                        else None
                    ),
                    "metric": str(
                        metric_column
                    ),
                }
            )

    # --------------------------------------------------------
    # Sort by absolute total impact.
    # --------------------------------------------------------

    results.sort(
        key=lambda item: abs(
            item.get("total") or 0
        ),
        reverse=True,
    )

    return _json_safe(results)


# ============================================================
# NUMERIC SUMMARY
# ============================================================

def numeric_summary(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Return descriptive statistics for numeric columns.
    """

    if df is None or df.empty:
        return {}

    numeric_df = df.select_dtypes(
        include=[np.number]
    )

    if numeric_df.empty:
        return {}

    summary = {}

    for column in numeric_df.columns:

        series = pd.to_numeric(
            numeric_df[column],
            errors="coerce",
        ).dropna()

        if series.empty:
            continue

        summary[str(column)] = {
            "count": int(len(series)),
            "mean": _safe_float(
                series.mean()
            ),
            "std": _safe_float(
                series.std()
            ),
            "min": _safe_float(
                series.min()
            ),
            "q25": _safe_float(
                series.quantile(0.25)
            ),
            "median": _safe_float(
                series.median()
            ),
            "q75": _safe_float(
                series.quantile(0.75)
            ),
            "max": _safe_float(
                series.max()
            ),
        }

    return _json_safe(summary)


# ============================================================
# OUTLIER ANALYSIS
# ============================================================

def outlier_analysis(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    IQR-based outlier analysis.
    """

    if df is None or df.empty:
        return {}

    numeric_df = df.select_dtypes(
        include=[np.number]
    )

    results = {}

    for column in numeric_df.columns:

        series = pd.to_numeric(
            numeric_df[column],
            errors="coerce",
        ).dropna()

        if len(series) < 4:
            continue

        q1 = float(
            series.quantile(0.25)
        )

        q3 = float(
            series.quantile(0.75)
        )

        iqr = q3 - q1

        if iqr == 0:
            outliers = pd.Series(
                False,
                index=series.index,
            )
        else:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            outliers = (
                (series < lower)
                | (series > upper)
            )

        count = int(
            outliers.sum()
        )

        results[str(column)] = {
            "outlier_count": count,
            "outlier_rate": round(
                count / len(series) * 100,
                4,
            ),
            "q1": round(q1, 6),
            "q3": round(q3, 6),
            "iqr": round(iqr, 6),
        }

    return _json_safe(results)


# ============================================================
# PUBLIC API
# ============================================================

__all__ = [
    "ENGINE_VERSION",
    "correlation_analysis",
    "group_comparison",
    "numeric_summary",
    "outlier_analysis",
]