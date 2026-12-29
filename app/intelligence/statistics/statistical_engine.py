from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


ENGINE_VERSION = "6.3.0"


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
# NUMERIC SUMMARY
# ============================================================

def numeric_summary(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:

    results = []

    numeric = df.select_dtypes(
        include=np.number
    ).loc[
        :,
        [
            column
            for column in df.select_dtypes(
                include=np.number
            ).columns
            if not str(column).startswith("__nexus_")
        ],
    ]

    for column in numeric.columns:

        series = pd.to_numeric(
            numeric[column],
            errors="coerce",
        ).dropna()

        if series.empty:
            continue

        results.append(
            {
                "feature": str(column),
                "count": int(series.count()),
                "mean": safe_float(
                    series.mean()
                ),
                "median": safe_float(
                    series.median()
                ),
                "std": safe_float(
                    series.std()
                ),
                "min": safe_float(
                    series.min()
                ),
                "max": safe_float(
                    series.max()
                ),
                "q25": safe_float(
                    series.quantile(0.25)
                ),
                "q75": safe_float(
                    series.quantile(0.75)
                ),
                "skewness": safe_float(
                    series.skew()
                ),
                "kurtosis": safe_float(
                    series.kurtosis()
                ),
            }
        )

    return results


# ============================================================
# OUTLIER DETECTION
# ============================================================

def detect_outliers(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:

    results = []

    numeric = df.select_dtypes(
        include=np.number
    ).loc[
        :,
        [
            column
            for column in df.select_dtypes(
                include=np.number
            ).columns
            if not str(column).startswith("__nexus_")
        ],
    ]

    for column in numeric.columns:

        series = pd.to_numeric(
            numeric[column],
            errors="coerce",
        ).dropna()

        if len(series) < 10:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - (
            1.5 * iqr
        )

        upper = q3 + (
            1.5 * iqr
        )

        mask = (
            (series < lower)
            | (series > upper)
        )

        count = int(
            mask.sum()
        )

        percentage = (
            count / len(series)
        ) * 100

        results.append(
            {
                "feature": str(column),
                "outlier_count": count,
                "outlier_percentage": round(
                    percentage,
                    4,
                ),
                "lower_bound": safe_float(
                    lower
                ),
                "upper_bound": safe_float(
                    upper
                ),
                "method": "IQR",
            }
        )

    results.sort(
        key=lambda item: item[
            "outlier_percentage"
        ],
        reverse=True,
    )

    return results


# ============================================================
# CORRELATION INTELLIGENCE
# ============================================================

def correlation_analysis(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:

    numeric = df.select_dtypes(
        include=np.number
    ).loc[
        :,
        [
            column
            for column in df.select_dtypes(
                include=np.number
            ).columns
            if not str(column).startswith("__nexus_")
        ],
    ]

    if numeric.shape[1] < 2:
        return []

    correlation = numeric.corr(
        method="pearson"
    )

    results = []

    columns = list(
        correlation.columns
    )

    for i in range(
        len(columns)
    ):

        for j in range(
            i + 1,
            len(columns),
        ):

            a = columns[i]
            b = columns[j]

            value = correlation.loc[
                a,
                b,
            ]

            if pd.isna(value):
                continue

            strength = abs(
                float(value)
            )

            if strength >= 0.8:
                level = "VERY_STRONG"

            elif strength >= 0.6:
                level = "STRONG"

            elif strength >= 0.4:
                level = "MODERATE"

            elif strength >= 0.2:
                level = "WEAK"

            else:
                level = "VERY_WEAK"

            direction = (
                "positive"
                if value > 0
                else "negative"
                if value < 0
                else "neutral"
            )

            results.append(
                {
                    "feature_a": str(a),
                    "feature_b": str(b),
                    "correlation": safe_float(
                        value
                    ),
                    "direction": direction,
                    "strength": level,
                }
            )

    results.sort(
        key=lambda item: abs(
            item["correlation"]
        ),
        reverse=True,
    )

    return results


# ============================================================
# TARGET CORRELATIONS
# ============================================================

def target_correlations(
    df: pd.DataFrame,
    target: str | None = None,
) -> list[dict[str, Any]]:

    if target is None:
        return []

    if target not in df.columns:
        return []

    numeric = df.select_dtypes(
        include=np.number
    ).loc[
        :,
        [
            column
            for column in df.select_dtypes(
                include=np.number
            ).columns
            if not str(column).startswith("__nexus_")
        ],
    ]

    if target not in numeric.columns:
        return []

    correlations = (
        numeric.corr()[target]
        .drop(
            labels=[target],
            errors="ignore",
        )
        .dropna()
    )

    results = []

    for feature, value in (
        correlations.items()
    ):

        results.append(
            {
                "feature": str(feature),
                "correlation": safe_float(
                    value
                ),
                "absolute_correlation": safe_float(
                    abs(value)
                ),
                "direction": (
                    "positive"
                    if value > 0
                    else "negative"
                    if value < 0
                    else "neutral"
                ),
            }
        )

    results.sort(
        key=lambda item: item[
            "absolute_correlation"
        ],
        reverse=True,
    )

    return results


# ============================================================
# NORMALITY TEST
# ============================================================

def normality_tests(
    df: pd.DataFrame,
) -> list[dict[str, Any]]:

    results = []

    numeric = df.select_dtypes(
        include=np.number
    ).loc[
        :,
        [
            column
            for column in df.select_dtypes(
                include=np.number
            ).columns
            if not str(column).startswith("__nexus_")
        ],
    ]

    for column in numeric.columns:

        series = pd.to_numeric(
            numeric[column],
            errors="coerce",
        ).dropna()

        if len(series) < 8:
            continue

        # Shapiro is expensive / statistically
        # over-sensitive on very large datasets.
        sample = series

        if len(sample) > 5000:
            sample = sample.sample(
                5000,
                random_state=42,
            )

        try:

            statistic, p_value = (
                stats.shapiro(
                    sample
                )
            )

            results.append(
                {
                    "feature": str(column),
                    "test": "Shapiro-Wilk",
                    "statistic": safe_float(
                        statistic
                    ),
                    "p_value": safe_float(
                        p_value
                    ),
                    "approximately_normal": (
                        bool(
                            p_value >= 0.05
                        )
                    ),
                }
            )

        except Exception:
            continue

    return results


# ============================================================
# STATISTICAL SIGNIFICANCE
# ============================================================

def correlation_significance(
    df: pd.DataFrame,
    target: str | None = None,
) -> list[dict[str, Any]]:

    if target is None:
        return []

    if target not in df.columns:
        return []

    numeric = df.select_dtypes(
        include=np.number
    ).loc[
        :,
        [
            column
            for column in df.select_dtypes(
                include=np.number
            ).columns
            if not str(column).startswith("__nexus_")
        ],
    ]

    if target not in numeric.columns:
        return []

    results = []

    target_values = pd.to_numeric(
        numeric[target],
        errors="coerce",
    )

    for column in numeric.columns:

        if column == target:
            continue

        pair = pd.concat(
            [
                target_values,
                pd.to_numeric(
                    numeric[column],
                    errors="coerce",
                ),
            ],
            axis=1,
        ).dropna()

        if len(pair) < 10:
            continue

        try:

            r, p = stats.pearsonr(
                pair.iloc[:, 0],
                pair.iloc[:, 1],
            )

            results.append(
                {
                    "feature": str(column),
                    "pearson_r": safe_float(
                        r
                    ),
                    "p_value": safe_float(
                        p
                    ),
                    "sample_size": int(
                        len(pair)
                    ),
                    "statistically_significant": (
                        bool(
                            p < 0.05
                        )
                    ),
                }
            )

        except Exception:
            continue

    results.sort(
        key=lambda item: abs(
            item["pearson_r"]
        ),
        reverse=True,
    )

    return results


# ============================================================
# AUTOMATED STATISTICAL INSIGHTS
# ============================================================

def generate_insights(
    df: pd.DataFrame,
    target: str | None,
    correlations: list[dict[str, Any]],
    outliers: list[dict[str, Any]],
) -> list[str]:

    insights = []

    # --------------------------------------------------------
    # Strong correlations
    # --------------------------------------------------------

    if correlations:

        strongest = correlations[0]

        if abs(
            strongest["correlation"]
        ) >= 0.8:

            insights.append(
                (
                    f"{strongest['feature_a']} and "
                    f"{strongest['feature_b']} show a "
                    f"very strong {strongest['direction']} "
                    f"association "
                    f"(r={strongest['correlation']})."
                )
            )

    # --------------------------------------------------------
    # Target relationship
    # --------------------------------------------------------

    target_results = (
        target_correlations(
            df,
            target,
        )
    )

    if target_results:

        strongest_target = (
            target_results[0]
        )

        if (
            strongest_target[
                "absolute_correlation"
            ]
            >= 0.6
        ):

            insights.append(
                (
                    f"{strongest_target['feature']} "
                    f"has a strong "
                    f"{strongest_target['direction']} "
                    f"association with "
                    f"{target}."
                )
            )

    # --------------------------------------------------------
    # Outliers
    # --------------------------------------------------------

    significant_outliers = [
        item
        for item in outliers
        if item[
            "outlier_percentage"
        ] >= 5
    ]

    if significant_outliers:

        feature = (
            significant_outliers[0]
            ["feature"]
        )

        percentage = (
            significant_outliers[0]
            ["outlier_percentage"]
        )

        insights.append(
            (
                f"{feature} contains "
                f"{percentage}% IQR-based "
                f"outliers and should be "
                f"investigated."
            )
        )

    if not insights:

        insights.append(
            "No dominant statistical pattern "
            "was detected automatically."
        )

    return insights


# ============================================================
# PUBLIC ENGINE
# ============================================================

def run_statistical_intelligence(
    df: pd.DataFrame,
    target: str | None = None,
) -> dict[str, Any]:

    if df is None or df.empty:

        return {
            "available": False,
            "engine_version": ENGINE_VERSION,
            "reason": "Dataset is empty.",
        }

    correlations = (
        correlation_analysis(df)
    )

    target_result = (
        target_correlations(
            df,
            target,
        )
    )

    outliers = (
        detect_outliers(df)
    )

    summary = (
        numeric_summary(df)
    )

    normality = (
        normality_tests(df)
    )

    significance = (
        correlation_significance(
            df,
            target,
        )
    )

    insights = (
        generate_insights(
            df,
            target,
            correlations,
            outliers,
        )
    )

    return {
        "available": True,
        "engine_version": ENGINE_VERSION,
        "numeric_summary": summary,
        "correlations": correlations[:50],
        "target_correlations": (
            target_result[:30]
        ),
        "outliers": outliers[:30],
        "normality_tests": normality,
        "significance_tests": (
            significance[:30]
        ),
        "automated_insights": insights,
    }