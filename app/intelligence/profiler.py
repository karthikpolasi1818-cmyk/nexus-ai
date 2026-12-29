from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _clean_number(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)

    return value


def infer_business_columns(df: pd.DataFrame) -> dict[str, str | None]:
    columns = list(df.columns)

    lower_map = {
        str(column).strip().lower(): column
        for column in columns
    }

    def find(*names: str) -> str | None:
        for name in names:
            if name.lower() in lower_map:
                return str(lower_map[name.lower()])

        for column in columns:
            normalized = str(column).lower().replace("_", " ").strip()

            for name in names:
                if name.lower() in normalized:
                    return str(column)

        return None

    return {
        "sales": find(
            "sales",
            "revenue",
            "revenue_amount",
            "amount",
            "turnover",
        ),
        "profit": find(
            "profit",
            "net profit",
            "gross profit",
            "income",
        ),
        "margin": find(
            "profit_margin",
            "profit margin",
            "margin",
            "gross margin",
        ),
        "quantity": find(
            "quantity",
            "qty",
            "units",
            "volume",
        ),
        "discount": find(
            "discount",
            "discount_pct",
            "discount_percent",
        ),
        "date": find(
            "date",
            "order_date",
            "transaction_date",
            "created_at",
            "timestamp",
        ),
    }


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    numeric = df.select_dtypes(include=[np.number])
    categorical = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    missing_total = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    quality = 100.0

    if len(df) > 0:
        quality -= min(
            30.0,
            (missing_total / (len(df) * max(len(df.columns), 1))) * 100,
        )

    if len(df) > 0:
        quality -= min(
            20.0,
            duplicate_rows / len(df) * 100,
        )

    quality = max(0.0, min(100.0, quality))

    columns: list[dict[str, Any]] = []

    for column in df.columns:
        series = df[column]

        item: dict[str, Any] = {
            "column": str(column),
            "dtype": str(series.dtype),
            "rows": int(len(series)),
            "missing": int(series.isna().sum()),
            "missing_rate": round(
                float(series.isna().mean() * 100),
                4,
            ),
            "unique": int(series.nunique(dropna=True)),
        }

        if pd.api.types.is_numeric_dtype(series):
            clean = pd.to_numeric(series, errors="coerce").dropna()

            if len(clean):
                q1 = float(clean.quantile(0.25))
                q3 = float(clean.quantile(0.75))
                iqr = q3 - q1

                outliers = int(
                    ((clean < q1 - 1.5 * iqr) |
                     (clean > q3 + 1.5 * iqr)).sum()
                )

                item["statistics"] = {
                    "min": _clean_number(clean.min()),
                    "max": _clean_number(clean.max()),
                    "mean": _clean_number(clean.mean()),
                    "median": _clean_number(clean.median()),
                    "std": _clean_number(clean.std()),
                    "q1": _clean_number(q1),
                    "q3": _clean_number(q3),
                    "outliers_iqr": outliers,
                }

        elif pd.api.types.is_datetime64_any_dtype(series):
            item["semantic_type"] = "datetime"

        else:
            top = series.astype(str).value_counts().head(10)

            item["top_values"] = [
                {
                    "value": str(index),
                    "count": int(value),
                    "percentage": round(
                        float(value / max(len(series), 1) * 100),
                        2,
                    ),
                }
                for index, value in top.items()
            ]

        columns.append(item)

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": [str(c) for c in df.columns],
        "numeric_columns": [
            str(c) for c in numeric.columns
        ],
        "categorical_columns": [
            str(c) for c in categorical.columns
        ],
        "missing_cells": missing_total,
        "duplicate_rows": duplicate_rows,
        "data_quality_score": round(quality, 2),
        "business_columns": infer_business_columns(df),
        "columns": columns,
    }