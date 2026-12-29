# ============================================================
# NEXUS AI
# Autonomous Insight Agent
# ============================================================

from __future__ import annotations

from typing import Any

import pandas as pd


class InsightAgent:
    """
    NEXUS AI Insight Agent.

    Generates structured executive-level insights from:
        - Dataset profile
        - KPI results
        - Anomaly results
        - Raw dataframe

    Output contract:

    {
        "executive_summary": str,
        "overall_status": str,
        "total_insights": int,
        "critical_count": int,
        "warning_count": int,
        "positive_count": int,
        "info_count": int,
        "insights": [...],
        "critical_insights": [...],
        "warnings": [...],
        "positive_insights": [...],
        "info_insights": [...],
        "recommendations": [...]
    }
    """

    # ========================================================
    # SAFE HELPERS
    # ========================================================

    @staticmethod
    def _safe_number(
        value: Any,
        default: float = 0.0,
    ) -> float:

        try:
            if value is None:
                return default

            return float(value)

        except (
            TypeError,
            ValueError,
        ):
            return default

    @staticmethod
    def _safe_int(
        value: Any,
        default: int = 0,
    ) -> int:

        try:
            return int(value)

        except (
            TypeError,
            ValueError,
        ):
            return default

    @staticmethod
    def _safe_text(
        value: Any,
        default: str = "",
    ) -> str:

        if value is None:
            return default

        return str(value)

    @staticmethod
    def _format_number(
        value: Any,
    ) -> str:

        try:

            number = float(value)

            if number.is_integer():
                return f"{int(number):,}"

            return f"{number:,.2f}"

        except (
            TypeError,
            ValueError,
        ):

            return str(value)

    @staticmethod
    def _add(
        insights: list[dict[str, Any]],
        category: str,
        title: str,
        message: str,
        severity: str = "info",
        recommendation: str = "",
        metric: str = "",
        value: Any = None,
    ) -> None:

        severity = str(
            severity
        ).lower().strip()

        if severity not in {
            "critical",
            "warning",
            "positive",
            "info",
        }:

            severity = "info"

        insights.append(
            {
                "category": category,
                "title": title,
                "message": message,
                "severity": severity,
                "recommendation": recommendation,
                "metric": metric,
                "value": value,
            }
        )

    # ========================================================
    # DATASET INSIGHTS
    # ========================================================

    @classmethod
    def _dataset_insights(
        cls,
        df: pd.DataFrame,
        profile: dict[str, Any],
        insights: list[dict[str, Any]],
    ) -> None:

        if df is None:

            df = pd.DataFrame()

        rows = cls._safe_int(
            profile.get(
                "rows",
                len(df),
            )
        )

        columns = cls._safe_int(
            profile.get(
                "columns",
                len(df.columns),
            )
        )

        missing = cls._safe_int(
            profile.get(
                "missing_values",
                profile.get(
                    "missing_cells",
                    int(
                        df.isna()
                        .sum()
                        .sum()
                    )
                    if not df.empty
                    else 0,
                ),
            )
        )

        duplicates = cls._safe_int(
            profile.get(
                "duplicate_rows",
                int(
                    df.duplicated().sum()
                )
                if not df.empty
                else 0,
            )
        )

        total_cells = rows * columns

        missing_percentage = (
            missing / total_cells * 100
            if total_cells
            else 0.0
        )

        # ----------------------------------------------------
        # Dataset baseline
        # ----------------------------------------------------

        self_message = (
            f"The dataset contains {rows:,} records "
            f"across {columns:,} columns."
        )

        cls._add(
            insights,
            category="Dataset",
            title="Dataset baseline established",
            message=self_message,
            severity="info",
            metric="Records",
            value=rows,
        )

        # ----------------------------------------------------
        # Missing values
        # ----------------------------------------------------

        if missing == 0:

            cls._add(
                insights,
                category="Data Quality",
                title="Data completeness is strong",
                message=(
                    "No missing values were detected "
                    "across the dataset."
                ),
                severity="positive",
                metric="Missing Values",
                value=0,
            )

        elif missing_percentage < 5:

            cls._add(
                insights,
                category="Data Quality",
                title="Minor missing-data issue",
                message=(
                    f"{missing:,} missing values were detected "
                    f"({missing_percentage:.2f}% of all cells)."
                ),
                severity="warning",
                metric="Missing Values",
                value=missing,
                recommendation=(
                    "Review missing values before using the "
                    "dataset for high-impact decisions."
                ),
            )

        else:

            cls._add(
                insights,
                category="Data Quality",
                title="Significant missing data detected",
                message=(
                    f"{missing:,} missing values were detected "
                    f"({missing_percentage:.2f}% of all cells)."
                ),
                severity="critical",
                metric="Missing Values",
                value=missing,
                recommendation=(
                    "Investigate the source of missing records "
                    "and apply an appropriate cleaning or "
                    "imputation strategy."
                ),
            )

        # ----------------------------------------------------
        # Duplicates
        # ----------------------------------------------------

        if duplicates > 0:

            duplicate_percentage = (
                duplicates / rows * 100
                if rows
                else 0.0
            )

            cls._add(
                insights,
                category="Data Quality",
                title="Duplicate records detected",
                message=(
                    f"{duplicates:,} duplicate records were "
                    f"detected ({duplicate_percentage:.2f}% "
                    f"of the dataset)."
                ),
                severity="warning",
                metric="Duplicate Rows",
                value=duplicates,
                recommendation=(
                    "Validate whether duplicate records are "
                    "legitimate repeated transactions before "
                    "removing them."
                ),
            )

        else:

            cls._add(
                insights,
                category="Data Quality",
                title="No duplicate records detected",
                message=(
                    "No exact duplicate rows were detected."
                ),
                severity="positive",
                metric="Duplicate Rows",
                value=0,
            )

    # ========================================================
    # KPI INSIGHTS
    # ========================================================

    @classmethod
    def _kpi_insights(
        cls,
        kpis: dict[str, Any],
        insights: list[dict[str, Any]],
    ) -> None:

        if not isinstance(
            kpis,
            dict,
        ):
            return

        # ----------------------------------------------------
        # Handle nested KPI structures
        # ----------------------------------------------------

        for name, raw_value in kpis.items():

            key = str(name)

            normalized = key.upper()

            # Nested KPI object
            if isinstance(
                raw_value,
                dict,
            ):

                total = raw_value.get(
                    "sum",
                    raw_value.get(
                        "total"
                    ),
                )

                average = raw_value.get(
                    "average",
                    raw_value.get(
                        "mean"
                    ),
                )

                if total is not None:

                    cls._add(
                        insights,
                        category="Business KPI",
                        title=f"{key} total",
                        message=(
                            f"Detected total {key.replace('_', ' ').lower()} "
                            f"is {cls._format_number(total)}."
                        ),
                        severity="info",
                        metric=key,
                        value=total,
                    )

                if average is not None:

                    cls._add(
                        insights,
                        category="Business KPI",
                        title=f"{key} average",
                        message=(
                            f"Average {key.replace('_', ' ').lower()} "
                            f"is {cls._format_number(average)}."
                        ),
                        severity="info",
                        metric=f"{key} Average",
                        value=average,
                    )

                continue

            value = raw_value

            if value is None:
                continue

            # ------------------------------------------------
            # Revenue
            # ------------------------------------------------

            if (
                "REVENUE" in normalized
                or "SALES" in normalized
            ):

                numeric_value = cls._safe_number(
                    value
                )

                cls._add(
                    insights,
                    category="Business Performance",
                    title="Revenue / sales baseline established",
                    message=(
                        f"Detected {key.replace('_', ' ').lower()} "
                        f"is {numeric_value:,.2f}."
                    ),
                    severity=(
                        "positive"
                        if numeric_value > 0
                        else "warning"
                    ),
                    metric=key,
                    value=numeric_value,
                )

            # ------------------------------------------------
            # Profit
            # ------------------------------------------------

            elif "PROFIT" in normalized:

                numeric_value = cls._safe_number(
                    value
                )

                if numeric_value > 0:

                    severity = "positive"

                    title = (
                        "Positive aggregate profitability"
                    )

                    recommendation = ""

                elif numeric_value < 0:

                    severity = "critical"

                    title = (
                        "Aggregate loss detected"
                    )

                    recommendation = (
                        "Investigate pricing, costs, and "
                        "the segments contributing most "
                        "to the loss."
                    )

                else:

                    severity = "warning"

                    title = (
                        "Profit is approximately neutral"
                    )

                    recommendation = (
                        "Review revenue and cost structure "
                        "to improve profitability."
                    )

                cls._add(
                    insights,
                    category="Profitability",
                    title=title,
                    message=(
                        f"Detected {key.replace('_', ' ').lower()} "
                        f"is {numeric_value:,.2f}."
                    ),
                    severity=severity,
                    metric=key,
                    value=numeric_value,
                    recommendation=recommendation,
                )

            # ------------------------------------------------
            # Profit margin
            # ------------------------------------------------

            elif "MARGIN" in normalized:

                margin = cls._safe_number(
                    value
                )

                if margin >= 20:

                    severity = "positive"

                elif margin >= 10:

                    severity = "info"

                elif margin >= 0:

                    severity = "warning"

                else:

                    severity = "critical"

                cls._add(
                    insights,
                    category="Profitability",
                    title="Profit margin analyzed",
                    message=(
                        f"Detected profit margin is "
                        f"{margin:.2f}%."
                    ),
                    severity=severity,
                    metric="Profit Margin",
                    value=round(
                        margin,
                        2,
                    ),
                    recommendation=(
                        "Maintain pricing discipline and "
                        "protect high-margin revenue streams."
                        if margin >= 20
                        else
                        "Investigate pricing and cost drivers "
                        "to improve the current margin."
                    ),
                )

    # ========================================================
    # NUMERIC DATA INSIGHTS
    # ========================================================

    @classmethod
    def _numeric_insights(
        cls,
        df: pd.DataFrame,
        insights: list[dict[str, Any]],
    ) -> None:

        if df is None or df.empty:
            return

        numeric_columns = (
            df
            .select_dtypes(
                include="number"
            )
            .columns
            .tolist()
        )

        if not numeric_columns:
            return

        # ----------------------------------------------------
        # Statistics for important numeric columns
        # ----------------------------------------------------

        for column in numeric_columns[:10]:

            series = pd.to_numeric(
                df[column],
                errors="coerce",
            ).dropna()

            if series.empty:
                continue

            mean = float(
                series.mean()
            )

            median = float(
                series.median()
            )

            minimum = float(
                series.min()
            )

            maximum = float(
                series.max()
            )

            if mean != 0:

                coefficient_variation = (
                    float(series.std())
                    / abs(mean)
                    * 100
                )

            else:

                coefficient_variation = 0.0

            # High variation
            if coefficient_variation > 50:

                cls._add(
                    insights,
                    category="Statistical Intelligence",
                    title=f"High variability in {column}",
                    message=(
                        f"{column} has a coefficient of "
                        f"variation of approximately "
                        f"{coefficient_variation:.2f}%."
                    ),
                    severity="warning",
                    metric=column,
                    value=round(
                        coefficient_variation,
                        2,
                    ),
                    recommendation=(
                        f"Investigate the records and segments "
                        f"driving the large variation in {column}."
                    ),
                )

            # Negative mean
            if mean < 0:

                cls._add(
                    insights,
                    category="Statistical Intelligence",
                    title=f"Negative average detected in {column}",
                    message=(
                        f"The average value of {column} "
                        f"is {mean:,.2f}."
                    ),
                    severity="warning",
                    metric=column,
                    value=round(
                        mean,
                        2,
                    ),
                )

            # Baseline information
            cls._add(
                insights,
                category="Statistical Intelligence",
                title=f"{column} statistical baseline",
                message=(
                    f"{column} ranges from {minimum:,.2f} "
                    f"to {maximum:,.2f}, with an average "
                    f"of {mean:,.2f}."
                ),
                severity="info",
                metric=column,
                value=round(
                    mean,
                    2,
                ),
            )

    # ========================================================
    # ANOMALY INSIGHTS
    # ========================================================

    @classmethod
    def _anomaly_insights(
        cls,
        anomaly_results: Any,
        insights: list[dict[str, Any]],
    ) -> None:

        if anomaly_results is None:
            return

        # ----------------------------------------------------
        # DataFrame anomaly result
        # ----------------------------------------------------

        if isinstance(
            anomaly_results,
            pd.DataFrame,
        ):

            if "anomaly" in anomaly_results.columns:

                anomaly_count = int(
                    anomaly_results[
                        "anomaly"
                    ].sum()
                )

                total = len(
                    anomaly_results
                )

                percentage = (
                    anomaly_count
                    / total
                    * 100
                    if total
                    else 0
                )

                if anomaly_count > 0:

                    severity = (
                        "critical"
                        if percentage >= 10
                        else "warning"
                    )

                    cls._add(
                        insights,
                        category="Anomaly Intelligence",
                        title="Potential anomalies detected",
                        message=(
                            f"{anomaly_count:,} potential anomalies "
                            f"were detected ({percentage:.2f}% of "
                            f"analyzed records)."
                        ),
                        severity=severity,
                        metric="Anomalies",
                        value=anomaly_count,
                        recommendation=(
                            "Investigate anomalous records and "
                            "determine whether they represent "
                            "data-quality problems or legitimate "
                            "business events."
                        ),
                    )

                else:

                    cls._add(
                        insights,
                        category="Anomaly Intelligence",
                        title="No significant anomalies detected",
                        message=(
                            "The selected anomaly analysis did not "
                            "identify significant outliers."
                        ),
                        severity="positive",
                        metric="Anomalies",
                        value=0,
                    )

            return

        # ----------------------------------------------------
        # Dictionary anomaly result
        # ----------------------------------------------------

        if isinstance(
            anomaly_results,
            dict,
        ):

            total_anomalies = 0

            for _, result in anomaly_results.items():

                if isinstance(
                    result,
                    dict,
                ):

                    total_anomalies += cls._safe_int(
                        result.get(
                            "count",
                            result.get(
                                "anomaly_count",
                                0,
                            ),
                        )
                    )

            if total_anomalies > 0:

                cls._add(
                    insights,
                    category="Anomaly Intelligence",
                    title="Potential anomalies detected",
                    message=(
                        f"{total_anomalies:,} potential "
                        "anomalous observations were detected."
                    ),
                    severity="warning",
                    metric="Anomalies",
                    value=total_anomalies,
                    recommendation=(
                        "Investigate anomalous observations before "
                        "using the affected metrics for decisions."
                    ),
                )

    # ========================================================
    # FINAL CONTRACT
    # ========================================================

    @classmethod
    def generate(
        cls,
        df: pd.DataFrame | None,
        profile: dict[str, Any] | None = None,
        kpis: dict[str, Any] | None = None,
        anomaly_results: Any = None,
        results: dict[str, Any] | None = None,
    ) -> dict[str, Any]:

        if df is None:

            df = pd.DataFrame()

        if not isinstance(
            profile,
            dict,
        ):

            profile = {}

        if not isinstance(
            kpis,
            dict,
        ):

            kpis = {}

        if not isinstance(
            results,
            dict,
        ):

            results = {}

        insights: list[
            dict[str, Any]
        ] = []

        # ----------------------------------------------------
        # Generate
        # ----------------------------------------------------

        cls._dataset_insights(
            df,
            profile,
            insights,
        )

        cls._kpi_insights(
            kpis,
            insights,
        )

        cls._numeric_insights(
            df,
            insights,
        )

        cls._anomaly_insights(
            anomaly_results,
            insights,
        )

        # ----------------------------------------------------
        # Remove duplicate messages
        # ----------------------------------------------------

        unique_insights = []

        seen = set()

        for insight in insights:

            fingerprint = (
                insight.get("category"),
                insight.get("title"),
                insight.get("message"),
            )

            if fingerprint in seen:
                continue

            seen.add(
                fingerprint
            )

            unique_insights.append(
                insight
            )

        insights = unique_insights

        # ----------------------------------------------------
        # Severity buckets
        # ----------------------------------------------------

        critical = [
            item
            for item in insights
            if item.get("severity")
            == "critical"
        ]

        warnings = [
            item
            for item in insights
            if item.get("severity")
            == "warning"
        ]

        positive = [
            item
            for item in insights
            if item.get("severity")
            == "positive"
        ]

        info = [
            item
            for item in insights
            if item.get("severity")
            == "info"
        ]

        # ----------------------------------------------------
        # Overall status
        # ----------------------------------------------------

        if critical:

            overall_status = "critical"

            executive_summary = (
                "NEXUS identified critical business or "
                "data-quality issues requiring immediate "
                "investigation."
            )

        elif warnings:

            overall_status = "warning"

            executive_summary = (
                "NEXUS identified important areas requiring "
                "management attention while overall performance "
                "remains actionable."
            )

        elif positive:

            overall_status = "positive"

            executive_summary = (
                "NEXUS identified positive business and "
                "data-quality signals with no major issues "
                "detected by the current analysis."
            )

        else:

            overall_status = "info"

            executive_summary = (
                "NEXUS completed the analysis but found "
                "insufficient evidence for strong business "
                "conclusions."
            )

        # ----------------------------------------------------
        # Recommendations
        # ----------------------------------------------------

        recommendations = []

        for insight in insights:

            recommendation = (
                insight.get(
                    "recommendation",
                    "",
                )
            )

            if (
                recommendation
                and recommendation
                not in recommendations
            ):

                recommendations.append(
                    recommendation
                )

        # ----------------------------------------------------
        # Final response
        # ----------------------------------------------------

        return {
            "status": "success",

            "executive_summary":
                executive_summary,

            "overall_status":
                overall_status,

            "total_insights":
                len(insights),

            "critical_count":
                len(critical),

            "warning_count":
                len(warnings),

            "positive_count":
                len(positive),

            "info_count":
                len(info),

            "insights":
                insights,

            "critical_insights":
                critical,

            "warnings":
                warnings,

            "positive_insights":
                positive,

            "info_insights":
                info,

            "recommendations":
                recommendations,
        }


# ============================================================
# CONVENIENCE FUNCTION
# ============================================================

def generate_insights(
    df: pd.DataFrame | None,
    profile: dict[str, Any] | None = None,
    kpis: dict[str, Any] | None = None,
    anomaly_results: Any = None,
) -> dict[str, Any]:

    return InsightAgent.generate(
        df=df,
        profile=profile,
        kpis=kpis,
        anomaly_results=anomaly_results,
    )