from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.05,
) -> dict[str, Any]:

    numeric = df.select_dtypes(include=[np.number]).copy()

    if numeric.shape[1] == 0 or len(numeric) < 10:
        return {
            "available": False,
            "count": 0,
            "rate": 0.0,
            "columns": [],
        }

    numeric = numeric.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    numeric = numeric.fillna(numeric.median())

    if numeric.shape[1] > 30:
        numeric = numeric.iloc[:, :30]

    try:
        scaled = StandardScaler().fit_transform(numeric)

        model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=200,
            n_jobs=-1,
        )

        labels = model.fit_predict(scaled)

        anomaly_mask = labels == -1

        count = int(anomaly_mask.sum())

        feature_outliers: list[dict[str, Any]] = []

        for column in numeric.columns:
            series = numeric[column]

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1

            if iqr == 0:
                continue

            mask = (
                (series < q1 - 1.5 * iqr)
                | (series > q3 + 1.5 * iqr)
            )

            amount = int(mask.sum())

            if amount:
                feature_outliers.append(
                    {
                        "column": str(column),
                        "outlier_count": amount,
                        "outlier_rate": round(
                            amount / len(df) * 100,
                            3,
                        ),
                    }
                )

        return {
            "available": True,
            "method": "IsolationForest + IQR",
            "count": count,
            "rate": round(
                count / len(df) * 100,
                3,
            ),
            "feature_outliers": sorted(
                feature_outliers,
                key=lambda x: x["outlier_count"],
                reverse=True,
            )[:20],
        }

    except Exception as exc:
        return {
            "available": False,
            "count": 0,
            "rate": 0.0,
            "error": str(exc),
        }