from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


ENGINE_VERSION = "6.4.0"


# ============================================================
# JSON SAFETY
# ============================================================

def safe_float(value: Any):

    if value is None:
        return None

    try:

        value = float(value)

        if np.isnan(value) or np.isinf(value):
            return None

        return round(value, 6)

    except Exception:

        return None


# ============================================================
# NUMERIC FEATURES
# ============================================================

def get_numeric_features(
    df: pd.DataFrame,
) -> list[str]:

    numeric = list(
        df.select_dtypes(
            include=np.number
        ).columns
    )

    cleaned = []

    for column in numeric:

        name = column.lower()

        # Ignore internal NEXUS ingestion metadata.
        # These fields are provenance only and must never be
        # treated as business variables for anomaly modelling.
        if name.startswith("__nexus_"):
            continue

        # Ignore identifiers for anomaly modelling.
        if (
            name == "id"
            or name.endswith("_id")
            or name in {
                "order_id",
                "customer_id",
                "transaction_id",
            }
        ):
            continue

        cleaned.append(column)

    return cleaned


# ============================================================
# IQR ANOMALIES
# ============================================================

def iqr_anomalies(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:

    results = []

    for column in get_numeric_features(df):

        series = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        valid = series.dropna()

        if len(valid) < 10:
            continue

        q1 = valid.quantile(0.25)
        q3 = valid.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        mask = (
            (series < lower)
            | (series > upper)
        )

        count = int(mask.sum())

        percentage = (
            count / len(valid)
        ) * 100

        results.append(
            {
                "feature": str(column),
                "method": "IQR",
                "anomaly_count": count,
                "anomaly_percentage": round(
                    percentage,
                    4,
                ),
                "lower_bound": safe_float(
                    lower
                ),
                "upper_bound": safe_float(
                    upper
                ),
            }
        )

    results.sort(
        key=lambda item: item[
            "anomaly_percentage"
        ],
        reverse=True,
    )

    return results


# ============================================================
# Z-SCORE ANOMALIES
# ============================================================

def zscore_anomalies(
    df: pd.DataFrame,
    threshold: float = 3.0,
) -> list[dict[str, Any]]:

    results = []

    for column in get_numeric_features(df):

        series = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        valid = series.dropna()

        if len(valid) < 10:
            continue

        mean = valid.mean()
        std = valid.std()

        if std == 0 or pd.isna(std):
            continue

        z_scores = (
            (valid - mean)
            / std
        )

        mask = (
            z_scores.abs()
            >= threshold
        )

        count = int(
            mask.sum()
        )

        percentage = (
            count / len(valid)
        ) * 100

        results.append(
            {
                "feature": str(column),
                "method": "Z_SCORE",
                "threshold": threshold,
                "anomaly_count": count,
                "anomaly_percentage": round(
                    percentage,
                    4,
                ),
                "mean": safe_float(
                    mean
                ),
                "std": safe_float(
                    std
                ),
                "max_absolute_z": safe_float(
                    z_scores.abs().max()
                ),
            }
        )

    results.sort(
        key=lambda item: item[
            "anomaly_percentage"
        ],
        reverse=True,
    )

    return results


# ============================================================
# ISOLATION FOREST
# ============================================================

def isolation_forest_analysis(
    df: pd.DataFrame,
) -> dict[str, Any]:

    features = get_numeric_features(
        df
    )

    if len(features) < 2:

        return {
            "available": False,
            "reason": (
                "At least two numeric "
                "features are required."
            ),
        }

    X = df[features].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    imputer = SimpleImputer(
        strategy="median"
    )

    scaler = StandardScaler()

    try:

        X_imputed = imputer.fit_transform(
            X
        )

        X_scaled = scaler.fit_transform(
            X_imputed
        )

        contamination = min(
            0.05,
            max(
                0.01,
                10 / len(df),
            ),
        )

        model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )

        predictions = model.fit_predict(
            X_scaled
        )

        scores = (
            -model.score_samples(
                X_scaled
            )
        )

        anomaly_mask = (
            predictions == -1
        )

        anomaly_count = int(
            anomaly_mask.sum()
        )

        ranking = pd.DataFrame(
            {
                "row_index": df.index,
                "anomaly_score": scores,
                "is_anomaly": anomaly_mask,
            }
        )

        ranking = ranking.sort_values(
            "anomaly_score",
            ascending=False,
        )

        top_records = []

        for _, row in ranking.head(
            25
        ).iterrows():

            row_index = row[
                "row_index"
            ]

            top_records.append(
                {
                    "row_index": (
                        int(row_index)
                        if isinstance(
                            row_index,
                            (int, np.integer),
                        )
                        else str(row_index)
                    ),
                    "anomaly_score": safe_float(
                        row[
                            "anomaly_score"
                        ]
                    ),
                    "is_anomaly": bool(
                        row[
                            "is_anomaly"
                        ]
                    ),
                }
            )

        return {
            "available": True,
            "method": "IsolationForest",
            "feature_count": len(
                features
            ),
            "features": features,
            "contamination": safe_float(
                contamination
            ),
            "anomaly_count": anomaly_count,
            "anomaly_percentage": round(
                (
                    anomaly_count
                    / len(df)
                )
                * 100,
                4,
            ),
            "top_records": top_records,
        }

    except Exception as exc:

        return {
            "available": False,
            "reason": str(exc),
        }


# ============================================================
# ANOMALY SEVERITY
# ============================================================

def classify_severity(
    percentage: float,
) -> str:

    if percentage >= 15:
        return "CRITICAL"

    if percentage >= 10:
        return "HIGH"

    if percentage >= 5:
        return "MEDIUM"

    if percentage > 0:
        return "LOW"

    return "NORMAL"


# ============================================================
# ANOMALY INSIGHTS
# ============================================================

def generate_anomaly_insights(
    iqr_results: list[dict[str, Any]],
    z_results: list[dict[str, Any]],
    isolation_result: dict[str, Any],
) -> list[str]:

    insights = []

    # --------------------------------------------------------
    # IQR
    # --------------------------------------------------------

    for item in iqr_results[:5]:

        percentage = item[
            "anomaly_percentage"
        ]

        if percentage >= 5:

            severity = classify_severity(
                percentage
            )

            insights.append(
                (
                    f"{item['feature']} has "
                    f"{percentage}% IQR anomalies "
                    f"({severity})."
                )
            )

    # --------------------------------------------------------
    # Isolation Forest
    # --------------------------------------------------------

    if isolation_result.get(
        "available"
    ):

        percentage = isolation_result.get(
            "anomaly_percentage",
            0,
        )

        count = isolation_result.get(
            "anomaly_count",
            0,
        )

        insights.append(
            (
                f"Isolation Forest identified "
                f"{count} potentially unusual "
                f"records "
                f"({percentage}%)."
            )
        )

    # --------------------------------------------------------
    # Z-score
    # --------------------------------------------------------

    for item in z_results[:5]:

        if (
            item[
                "anomaly_percentage"
            ]
            >= 1
        ):

            insights.append(
                (
                    f"{item['feature']} contains "
                    f"{item['anomaly_count']} "
                    f"observations beyond the "
                    f"{item['threshold']}-sigma "
                    f"threshold."
                )
            )

    if not insights:

        insights.append(
            "No major anomaly concentration "
            "was detected."
        )

    return insights


# ============================================================
# PUBLIC API
# ============================================================

def run_anomaly_intelligence(
    df: pd.DataFrame,
) -> dict[str, Any]:

    if df is None or df.empty:

        return {
            "available": False,
            "engine_version": ENGINE_VERSION,
            "reason": "Dataset is empty.",
        }

    iqr_results = (
        iqr_anomalies(df)
    )

    z_results = (
        zscore_anomalies(df)
    )

    isolation_result = (
        isolation_forest_analysis(
            df
        )
    )

    insights = (
        generate_anomaly_insights(
            iqr_results,
            z_results,
            isolation_result,
        )
    )

    return {
        "available": True,
        "engine_version": ENGINE_VERSION,
        "numeric_feature_count": len(
            get_numeric_features(df)
        ),
        "iqr": iqr_results,
        "z_score": z_results,
        "isolation_forest": (
            isolation_result
        ),
        "automated_insights": insights,
    }