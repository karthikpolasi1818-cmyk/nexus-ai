from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def correlation_analysis(
    df: pd.DataFrame,
    threshold: float = 0.30,
) -> list[dict[str, Any]]:
    numeric = df.select_dtypes(include=[np.number])

    if numeric.shape[1] < 2:
        return []

    corr = numeric.corr(numeric_only=True)

    results: list[dict[str, Any]] = []

    columns = list(corr.columns)

    for i, first in enumerate(columns):
        for second in columns[i + 1:]:
            value = corr.loc[first, second]

            if pd.isna(value):
                continue

            if abs(float(value)) >= threshold:
                results.append(
                    {
                        "feature_a": str(first),
                        "feature_b": str(second),
                        "correlation": round(float(value), 4),
                        "strength": (
                            "strong"
                            if abs(value) >= 0.70
                            else "moderate"
                        ),
                        "direction": (
                            "positive"
                            if value > 0
                            else "negative"
                        ),
                        "interpretation": (
                            "Association detected; "
                            "this does not establish causation."
                        ),
                    }
                )

    results.sort(
        key=lambda item: abs(item["correlation"]),
        reverse=True,
    )

    return results[:30]


def numeric_summary(
    df: pd.DataFrame,
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    numeric = df.select_dtypes(include=[np.number])

    for column in numeric.columns:
        series = pd.to_numeric(
            numeric[column],
            errors="coerce",
        ).dropna()

        if not len(series):
            continue

        result[str(column)] = {
            "mean": float(series.mean()),
            "median": float(series.median()),
            "std": float(series.std()) if len(series) > 1 else 0.0,
            "min": float(series.min()),
            "max": float(series.max()),
            "skewness": float(
                stats.skew(series)
            ) if len(series) > 2 else 0.0,
        }

    return result


def group_comparison(
    df: pd.DataFrame,
    target_column: str,
    max_groups: int = 15,
) -> list[dict[str, Any]]:
    if target_column not in df.columns:
        return []

    numeric = df[target_column]

    results: list[dict[str, Any]] = []

    for column in df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns:

        grouped = (
            pd.DataFrame(
                {
                    "group": df[column],
                    "value": numeric,
                }
            )
            .dropna()
            .groupby("group")["value"]
            .agg(["count", "mean", "sum", "median"])
            .sort_values("sum")
            .head(max_groups)
        )

        for group, row in grouped.iterrows():
            results.append(
                {
                    "dimension": str(column),
                    "group": str(group),
                    "count": int(row["count"]),
                    "mean": float(row["mean"]),
                    "median": float(row["median"]),
                    "sum": float(row["sum"]),
                }
            )

    return results