# app/agents/advanced_orchestrator.py

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


class AdvancedNexusOrchestrator:
    """
    NEXUS AI - Autonomous Enterprise Intelligence Engine.

    Stable result contract:
        version
        metadata
        health
        quality
        schema
        correlations
        outliers
        drivers
        distributions
        target_analysis
        risks
        kpis
        ml_readiness
        executive_summary
        recommendations
        numeric_columns
        categorical_columns
        datetime_columns
        decision_intelligence
    """

    VERSION = "4.2.0"

    # =========================================================
    # PUBLIC API
    # =========================================================

    def execute(
        self,
        df: pd.DataFrame,
        target: str | None = None,
    ) -> dict[str, Any]:

        self._validate(df)

        data = df.copy()

        # -----------------------------------------------------
        # Normalize column names
        # -----------------------------------------------------

        original_columns = list(data.columns)

        data.columns = self._unique_column_names(
            [
                str(column).strip()
                for column in data.columns
            ]
        )

        # -----------------------------------------------------
        # Resolve target
        # -----------------------------------------------------

        resolved_target = self._resolve_target(
            data,
            target,
        )

        # -----------------------------------------------------
        # Column discovery
        # -----------------------------------------------------

        numeric_columns = [
            str(column)
            for column in data.select_dtypes(
                include=np.number
            ).columns
        ]

        datetime_columns = (
            self._detect_datetime_columns(data)
        )

        datetime_set = set(datetime_columns)

        categorical_columns = [
            str(column)
            for column in data.select_dtypes(
                include=[
                    "object",
                    "category",
                    "string",
                    "bool",
                ]
            ).columns
            if str(column) not in datetime_set
        ]

        # -----------------------------------------------------
        # Core intelligence
        # -----------------------------------------------------

        quality = self._quality(
            data,
            numeric_columns,
            categorical_columns,
            datetime_columns,
        )

        schema = self._schema(
            data,
            numeric_columns,
            categorical_columns,
            datetime_columns,
        )

        health = self._health(
            data,
            quality,
        )

        correlations = self._correlations(
            data,
            numeric_columns,
        )

        outliers = self._outliers(
            data,
            numeric_columns,
        )

        distributions = self._distributions(
            data,
            numeric_columns,
        )

        target_analysis = self._target_analysis(
            data,
            resolved_target,
        )

        drivers = self._drivers(
            data,
            resolved_target,
        )

        kpis = self._kpis(
            data,
            numeric_columns,
        )

        ml_readiness = self._ml_readiness(
            data,
            resolved_target,
            quality,
        )

        risks = self._risks(
            data,
            quality,
            correlations,
            outliers,
            ml_readiness,
            resolved_target,
        )

        recommendations = self._recommendations(
            data,
            quality,
            correlations,
            outliers,
            ml_readiness,
            risks,
            resolved_target,
        )

        executive_summary = self._executive_summary(
            data,
            resolved_target,
            health,
            quality,
            correlations,
            outliers,
            risks,
            ml_readiness,
        )

        decision_intelligence = (
            self._decision_intelligence(
                data,
                resolved_target,
                health,
                correlations,
                outliers,
                risks,
                ml_readiness,
            )
        )

        # -----------------------------------------------------
        # Metadata
        # -----------------------------------------------------

        metadata = {
            "engine": "NEXUS AI",
            "version": self.VERSION,
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "rows": int(len(data)),
            "columns": int(len(data.columns)),
            "total_cells": int(
                len(data) * len(data.columns)
            ),
            "target": resolved_target,
            "original_column_count": int(
                len(original_columns)
            ),
            "memory_mb": round(
                data.memory_usage(
                    deep=True
                ).sum()
                / 1024
                / 1024,
                4,
            ),
        }

        # -----------------------------------------------------
        # FINAL CONTRACT
        # -----------------------------------------------------

        return {
            "version": self.VERSION,
            "metadata": metadata,
            "health": health,
            "quality": quality,
            "schema": schema,
            "correlations": correlations,
            "outliers": outliers,
            "drivers": drivers,
            "distributions": distributions,
            "target_analysis": target_analysis,
            "risks": risks,
            "kpis": kpis,
            "ml_readiness": ml_readiness,
            "executive_summary": executive_summary,
            "recommendations": recommendations,
            "decision_intelligence": decision_intelligence,
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "datetime_columns": datetime_columns,
        }

    # =========================================================
    # VALIDATION
    # =========================================================

    @staticmethod
    def _validate(
        df: pd.DataFrame,
    ) -> None:

        if df is None:
            raise ValueError(
                "NEXUS received no dataset."
            )

        if not isinstance(
            df,
            pd.DataFrame,
        ):
            raise TypeError(
                "NEXUS expects a pandas DataFrame."
            )

        if df.empty:
            raise ValueError(
                "NEXUS received an empty dataset."
            )

        if len(df.columns) == 0:
            raise ValueError(
                "Dataset contains no columns."
            )

    # =========================================================
    # COLUMN NAMES
    # =========================================================

    @staticmethod
    def _unique_column_names(
        columns: list[str],
    ) -> list[str]:

        seen: dict[str, int] = {}
        result: list[str] = []

        for column in columns:

            base = column or "Unnamed"

            if base not in seen:
                seen[base] = 0
                result.append(base)
                continue

            seen[base] += 1

            candidate = (
                f"{base}_{seen[base]}"
            )

            while candidate in seen:
                seen[base] += 1
                candidate = (
                    f"{base}_{seen[base]}"
                )

            seen[candidate] = 0
            result.append(candidate)

        return result

    # =========================================================
    # TARGET DETECTION
    # =========================================================

    @classmethod
    def _resolve_target(
        cls,
        df: pd.DataFrame,
        target: str | None,
    ) -> str | None:

        if target:

            target_clean = str(
                target
            ).strip()

            # Exact match
            if target_clean in df.columns:
                return target_clean

            # Case-insensitive match
            for column in df.columns:

                if (
                    str(column).lower()
                    == target_clean.lower()
                ):
                    return str(column)

        preferred = [
            "sales",
            "revenue",
            "profit",
            "income",
            "amount",
            "value",
            "target",
            "y",
        ]

        for preferred_name in preferred:

            for column in df.columns:

                if (
                    str(column).strip().lower()
                    == preferred_name
                ):
                    if pd.api.types.is_numeric_dtype(
                        df[column]
                    ):
                        return str(column)

        numeric = (
            df.select_dtypes(
                include=np.number
            )
            .columns
            .tolist()
        )

        if numeric:
            return str(numeric[0])

        return None

    # =========================================================
    # DATE DETECTION
    # =========================================================

    @staticmethod
    def _detect_datetime_columns(
        df: pd.DataFrame,
    ) -> list[str]:

        dates: list[str] = []

        keywords = (
            "date",
            "time",
            "timestamp",
            "year",
            "month",
            "day",
        )

        for column in df.columns:

            series = df[column]

            if pd.api.types.is_datetime64_any_dtype(
                series
            ):
                dates.append(str(column))
                continue

            name = str(
                column
            ).lower()

            if not any(
                keyword in name
                for keyword in keywords
            ):
                continue

            converted = pd.to_datetime(
                series,
                errors="coerce",
            )

            if (
                len(series) > 0
                and converted.notna().mean()
                >= 0.70
            ):
                dates.append(str(column))

        return dates

    # =========================================================
    # QUALITY
    # =========================================================

    @staticmethod
    def _quality(
        df: pd.DataFrame,
        numeric_columns: list[str],
        categorical_columns: list[str],
        datetime_columns: list[str],
    ) -> dict[str, Any]:

        rows = len(df)
        columns = len(df.columns)

        total_cells = rows * columns

        missing_cells = int(
            df.isna().sum().sum()
        )

        duplicate_rows = int(
            df.duplicated().sum()
        )

        missing_percentage = (
            missing_cells
            / total_cells
            * 100
            if total_cells
            else 0.0
        )

        duplicate_percentage = (
            duplicate_rows
            / rows
            * 100
            if rows
            else 0.0
        )

        constant_columns = [
            str(column)
            for column in df.columns
            if df[column].nunique(
                dropna=False
            ) <= 1
        ]

        high_cardinality = []

        for column in df.columns:

            unique_count = df[column].nunique(
                dropna=True
            )

            if (
                rows >= 20
                and unique_count / rows >= 0.95
                and not pd.api.types.is_numeric_dtype(
                    df[column]
                )
            ):
                high_cardinality.append(
                    str(column)
                )

        score = 100.0

        score -= min(
            missing_percentage * 0.8,
            50,
        )

        score -= min(
            duplicate_percentage * 0.5,
            25,
        )

        score -= min(
            len(constant_columns) * 5,
            15,
        )

        score = max(
            0.0,
            min(
                100.0,
                score,
            ),
        )

        warnings: list[str] = []

        if missing_percentage > 0:
            warnings.append(
                f"{missing_percentage:.2f}% "
                "of cells contain missing values."
            )

        if duplicate_rows:
            warnings.append(
                f"{duplicate_rows:,} duplicate rows detected."
            )

        if constant_columns:
            warnings.append(
                "Constant columns detected: "
                + ", ".join(
                    constant_columns
                )
            )

        if high_cardinality:
            warnings.append(
                "High-cardinality columns detected: "
                + ", ".join(
                    high_cardinality
                )
            )

        if rows < 30:
            warnings.append(
                "Small dataset: statistical and ML "
                "conclusions may have low confidence."
            )

        return {
            "score": round(score, 2),
            "rows": rows,
            "columns": columns,
            "missing_cells": missing_cells,
            "missing_percentage": round(
                missing_percentage,
                4,
            ),
            "duplicate_rows": duplicate_rows,
            "duplicate_percentage": round(
                duplicate_percentage,
                4,
            ),
            "constant_columns": constant_columns,
            "high_cardinality_columns": high_cardinality,
            "numeric_columns": len(
                numeric_columns
            ),
            "categorical_columns": len(
                categorical_columns
            ),
            "datetime_columns": len(
                datetime_columns
            ),
            "warnings": warnings,
        }

    # =========================================================
    # HEALTH
    # =========================================================

    @staticmethod
    def _health(
        df: pd.DataFrame,
        quality: dict[str, Any],
    ) -> dict[str, Any]:

        score = float(
            quality.get(
                "score",
                0,
            )
        )

        if score >= 90:
            status = "Excellent"

        elif score >= 80:
            status = "Good"

        elif score >= 70:
            status = "Fair"

        elif score >= 60:
            status = "Poor"

        else:
            status = "Critical"

        return {
            "score": round(score, 2),
            "status": status,
            "missing_pct": quality.get(
                "missing_percentage",
                0,
            ),
            "duplicate_pct": quality.get(
                "duplicate_percentage",
                0,
            ),
        }

    # =========================================================
    # SCHEMA
    # =========================================================

    @staticmethod
    def _schema(
        df: pd.DataFrame,
        numeric_columns: list[str],
        categorical_columns: list[str],
        datetime_columns: list[str],
    ) -> list[dict[str, Any]]:

        numeric_set = set(
            numeric_columns
        )

        categorical_set = set(
            categorical_columns
        )

        datetime_set = set(
            datetime_columns
        )

        output = []

        for column in df.columns:

            name = str(column)

            if name in datetime_set:
                role = "date"

            elif name in numeric_set:
                role = "numeric"

            elif name in categorical_set:
                role = "categorical"

            else:
                role = "other"

            series = df[column]

            sample_values = (
                series
                .dropna()
                .head(3)
                .tolist()
            )

            output.append(
                {
                    "column": name,
                    "dtype": str(
                        series.dtype
                    ),
                    "role": role,
                    "missing": int(
                        series.isna().sum()
                    ),
                    "missing_pct": round(
                        series.isna().mean()
                        * 100,
                        4,
                    ),
                    "unique": int(
                        series.nunique(
                            dropna=True
                        )
                    ),
                    "unique_pct": round(
                        (
                            series.nunique(
                                dropna=True
                            )
                            / max(
                                len(df),
                                1,
                            )
                        )
                        * 100,
                        4,
                    ),
                    "constant": bool(
                        series.nunique(
                            dropna=False
                        )
                        <= 1
                    ),
                    "sample": ", ".join(
                        str(value)
                        for value in sample_values
                    ),
                }
            )

        return output

    # =========================================================
    # CORRELATIONS
    # =========================================================

    @staticmethod
    def _correlations(
        df: pd.DataFrame,
        numeric_columns: list[str],
    ) -> pd.DataFrame:

        columns = [
            "feature_a",
            "feature_b",
            "correlation",
            "abs_correlation",
            "strength",
        ]

        if len(numeric_columns) < 2:
            return pd.DataFrame(
                columns=columns
            )

        matrix = df[
            numeric_columns
        ].corr()

        rows = []

        for i, feature_a in enumerate(
            numeric_columns
        ):

            for feature_b in numeric_columns[
                i + 1:
            ]:

                value = matrix.loc[
                    feature_a,
                    feature_b,
                ]

                if pd.isna(value):
                    continue

                value = float(value)
                absolute = abs(value)

                if absolute >= 0.80:
                    strength = "Very Strong"

                elif absolute >= 0.60:
                    strength = "Strong"

                elif absolute >= 0.40:
                    strength = "Moderate"

                elif absolute >= 0.20:
                    strength = "Weak"

                else:
                    strength = "Very Weak"

                rows.append(
                    {
                        "feature_a": str(
                            feature_a
                        ),
                        "feature_b": str(
                            feature_b
                        ),
                        "correlation": round(
                            value,
                            4,
                        ),
                        "abs_correlation": round(
                            absolute,
                            4,
                        ),
                        "strength": strength,
                    }
                )

        if not rows:
            return pd.DataFrame(
                columns=columns
            )

        return (
            pd.DataFrame(rows)
            .sort_values(
                "abs_correlation",
                ascending=False,
            )
            .head(30)
            .reset_index(
                drop=True
            )
        )

    # =========================================================
    # OUTLIERS
    # =========================================================

    @staticmethod
    def _outliers(
        df: pd.DataFrame,
        numeric_columns: list[str],
    ) -> dict[str, Any]:

        output: dict[str, Any] = {}

        for column in numeric_columns:

            series = pd.to_numeric(
                df[column],
                errors="coerce",
            )

            valid = series.replace(
                [np.inf, -np.inf],
                np.nan,
            ).dropna()

            if len(valid) < 4:
                continue

            q1 = float(
                valid.quantile(0.25)
            )

            q3 = float(
                valid.quantile(0.75)
            )

            iqr = q3 - q1

            if abs(iqr) < 1e-12:
                continue

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            mask = (
                (series < lower)
                | (series > upper)
            )

            indices = (
                df.index[mask]
                .tolist()
            )

            output[str(column)] = {
                "count": int(
                    len(indices)
                ),
                "percentage": round(
                    len(indices)
                    / max(len(df), 1)
                    * 100,
                    2,
                ),
                "lower_bound": round(
                    lower,
                    6,
                ),
                "upper_bound": round(
                    upper,
                    6,
                ),
                "indices": [
                    int(index)
                    if isinstance(
                        index,
                        (np.integer, int),
                    )
                    else str(index)
                    for index in indices[:500]
                ],
            }

        return output

    # =========================================================
    # DISTRIBUTIONS
    # =========================================================

    @staticmethod
    def _distributions(
        df: pd.DataFrame,
        numeric_columns: list[str],
    ) -> dict[str, Any]:

        output = {}

        for column in numeric_columns:

            series = pd.to_numeric(
                df[column],
                errors="coerce",
            )

            series = series.replace(
                [np.inf, -np.inf],
                np.nan,
            ).dropna()

            if series.empty:
                continue

            mean = float(
                series.mean()
            )

            std = float(
                series.std()
            )

            output[str(column)] = {
                "count": int(
                    series.count()
                ),
                "mean": mean,
                "median": float(
                    series.median()
                ),
                "std": std,
                "min": float(
                    series.min()
                ),
                "max": float(
                    series.max()
                ),
                "q25": float(
                    series.quantile(0.25)
                ),
                "q75": float(
                    series.quantile(0.75)
                ),
                "cv": (
                    std / abs(mean)
                    if mean != 0
                    else None
                ),
            }

        return output

    # =========================================================
    # TARGET ANALYSIS
    # =========================================================

    @staticmethod
    def _target_analysis(
        df: pd.DataFrame,
        target: str | None,
    ) -> dict[str, Any]:

        if (
            target is None
            or target not in df.columns
        ):
            return {
                "available": False,
                "target": None,
            }

        series = pd.to_numeric(
            df[target],
            errors="coerce",
        )

        valid = series.replace(
            [np.inf, -np.inf],
            np.nan,
        ).dropna()

        if valid.empty:
            return {
                "available": False,
                "target": target,
                "reason": (
                    "Target contains no valid "
                    "numeric observations."
                ),
            }

        return {
            "available": True,
            "target": target,
            "count": int(
                valid.count()
            ),
            "mean": float(
                valid.mean()
            ),
            "median": float(
                valid.median()
            ),
            "std": float(
                valid.std()
            ),
            "min": float(
                valid.min()
            ),
            "max": float(
                valid.max()
            ),
            "q25": float(
                valid.quantile(0.25)
            ),
            "q75": float(
                valid.quantile(0.75)
            ),
        }

    # =========================================================
    # DRIVER ANALYSIS
    # =========================================================

    @staticmethod
    def _drivers(
        df: pd.DataFrame,
        target: str | None,
    ) -> dict[str, Any]:

        if (
            target is None
            or target not in df.columns
        ):
            return {
                "available": False,
                "target": target,
                "drivers": [],
            }

        target_series = pd.to_numeric(
            df[target],
            errors="coerce",
        )

        rows = []

        for column in df.select_dtypes(
            include=np.number
        ).columns:

            if column == target:
                continue

            feature = pd.to_numeric(
                df[column],
                errors="coerce",
            )

            pair = pd.concat(
                [
                    feature,
                    target_series,
                ],
                axis=1,
            ).dropna()

            if len(pair) < 3:
                continue

            correlation = pair.iloc[
                :, 0
            ].corr(
                pair.iloc[:, 1]
            )

            if pd.isna(correlation):
                continue

            rows.append(
                {
                    "feature": str(
                        column
                    ),
                    "correlation": round(
                        float(correlation),
                        4,
                    ),
                    "abs_correlation": round(
                        abs(
                            float(correlation)
                        ),
                        4,
                    ),
                }
            )

        rows.sort(
            key=lambda item: item[
                "abs_correlation"
            ],
            reverse=True,
        )

        return {
            "available": True,
            "target": target,
            "drivers": rows[:20],
        }

    # =========================================================
    # KPI ENGINE
    # =========================================================

    @staticmethod
    def _kpis(
        df: pd.DataFrame,
        numeric_columns: list[str],
    ) -> dict[str, Any]:

        output = {}

        preferred = [
            "sales",
            "revenue",
            "profit",
            "income",
            "amount",
            "quantity",
            "units",
        ]

        ordered = []

        for preferred_name in preferred:

            for column in numeric_columns:

                if (
                    column.lower()
                    == preferred_name
                    and column not in ordered
                ):
                    ordered.append(column)

        for column in numeric_columns:

            if column not in ordered:
                ordered.append(column)

        for column in ordered[:15]:

            series = pd.to_numeric(
                df[column],
                errors="coerce",
            ).replace(
                [np.inf, -np.inf],
                np.nan,
            ).dropna()

            if series.empty:
                continue

            output[column] = {
                "sum": round(
                    float(series.sum()),
                    4,
                ),
                "average": round(
                    float(series.mean()),
                    4,
                ),
                "median": round(
                    float(series.median()),
                    4,
                ),
                "min": round(
                    float(series.min()),
                    4,
                ),
                "max": round(
                    float(series.max()),
                    4,
                ),
                "count": int(
                    series.count()
                ),
            }

        return output

    # =========================================================
    # ML READINESS
    # =========================================================

    @staticmethod
    def _ml_readiness(
        df: pd.DataFrame,
        target: str | None,
        quality: dict[str, Any],
    ) -> dict[str, Any]:

        rows = len(df)

        numeric_count = len(
            df.select_dtypes(
                include=np.number
            ).columns
        )

        categorical_count = len(
            df.select_dtypes(
                include=[
                    "object",
                    "category",
                    "string",
                    "bool",
                ]
            ).columns
        )

        score = 0

        if rows >= 1000:
            score += 35
        elif rows >= 100:
            score += 30
        elif rows >= 30:
            score += 20
        elif rows >= 10:
            score += 10

        if numeric_count >= 3:
            score += 25
        elif numeric_count >= 1:
            score += 15

        if categorical_count >= 1:
            score += 15

        if target is not None:
            score += 15

        if quality.get(
            "missing_percentage",
            0,
        ) <= 5:
            score += 10

        score = min(
            100,
            score,
        )

        if score >= 80:
            status = "Ready"
        elif score >= 60:
            status = "Conditionally Ready"
        else:
            status = "Needs Preparation"

        return {
            "score": int(score),
            "status": status,
            "rows": int(rows),
            "features": int(
                len(df.columns)
            ),
            "numeric_features": int(
                numeric_count
            ),
            "categorical_features": int(
                categorical_count
            ),
            "target": target,
            "ready_for_ml": bool(
                score >= 60
                and target is not None
            ),
        }

    # =========================================================
    # RISK ENGINE
    # =========================================================

    @staticmethod
    def _risks(
        df: pd.DataFrame,
        quality: dict[str, Any],
        correlations: pd.DataFrame,
        outliers: dict[str, Any],
        ml_readiness: dict[str, Any],
        target: str | None,
    ) -> list[dict[str, Any]]:

        risks = []

        missing_pct = float(
            quality.get(
                "missing_percentage",
                0,
            )
        )

        duplicate_pct = float(
            quality.get(
                "duplicate_percentage",
                0,
            )
        )

        if missing_pct >= 10:

            risks.append(
                {
                    "type": "Data Quality",
                    "severity": "HIGH",
                    "message": (
                        f"{missing_pct:.2f}% "
                        "missing data detected."
                    ),
                }
            )

        elif missing_pct > 0:

            risks.append(
                {
                    "type": "Data Quality",
                    "severity": "MEDIUM",
                    "message": (
                        f"{missing_pct:.2f}% "
                        "missing data detected."
                    ),
                }
            )

        if duplicate_pct > 5:

            risks.append(
                {
                    "type": "Duplicate Records",
                    "severity": "MEDIUM",
                    "message": (
                        f"{duplicate_pct:.2f}% "
                        "of rows are duplicates."
                    ),
                }
            )

        total_outliers = sum(
            int(item.get("count", 0))
            for item in outliers.values()
        )

        if total_outliers > 0:

            risks.append(
                {
                    "type": "Anomaly",
                    "severity": "MEDIUM",
                    "message": (
                        f"{total_outliers:,} "
                        "potential outlier observations detected."
                    ),
                }
            )

        if not correlations.empty:

            strongest = correlations.iloc[0]

            if float(
                strongest[
                    "abs_correlation"
                ]
            ) >= 0.90:

                risks.append(
                    {
                        "type": "Feature Dependency",
                        "severity": "MEDIUM",
                        "message": (
                            f"{strongest['feature_a']} and "
                            f"{strongest['feature_b']} "
                            "have an extremely strong "
                            "numeric relationship."
                        ),
                    }
                )

        if target is None:

            risks.append(
                {
                    "type": "Target Definition",
                    "severity": "LOW",
                    "message": (
                        "No explicit analytical target "
                        "was supplied."
                    ),
                }
            )

        if ml_readiness.get(
            "score",
            0,
        ) < 60:

            risks.append(
                {
                    "type": "ML Readiness",
                    "severity": "MEDIUM",
                    "message": (
                        "Dataset requires additional "
                        "preparation before reliable ML modeling."
                    ),
                }
            )

        return risks

    # =========================================================
    # RECOMMENDATIONS
    # =========================================================

    @staticmethod
    def _recommendations(
        df: pd.DataFrame,
        quality: dict[str, Any],
        correlations: pd.DataFrame,
        outliers: dict[str, Any],
        ml_readiness: dict[str, Any],
        risks: list[dict[str, Any]],
        target: str | None,
    ) -> list[dict[str, Any]]:

        recommendations = []

        if quality.get(
            "missing_percentage",
            0,
        ) > 0:

            recommendations.append(
                {
                    "priority": "High",
                    "category": "Data Quality",
                    "action": (
                        "Investigate missing values and "
                        "apply an appropriate treatment strategy."
                    ),
                }
            )

        if quality.get(
            "duplicate_rows",
            0,
        ) > 0:

            recommendations.append(
                {
                    "priority": "Medium",
                    "category": "Data Quality",
                    "action": (
                        "Validate duplicate records before "
                        "removing or aggregating them."
                    ),
                }
            )

        total_outliers = sum(
            int(item.get("count", 0))
            for item in outliers.values()
        )

        if total_outliers:

            recommendations.append(
                {
                    "priority": "Medium",
                    "category": "Anomaly Detection",
                    "action": (
                        "Investigate detected outliers to "
                        "separate genuine business events "
                        "from data-quality problems."
                    ),
                }
            )

        if not correlations.empty:

            strongest = correlations.iloc[0]

            if float(
                strongest["abs_correlation"]
            ) >= 0.80:

                recommendations.append(
                    {
                        "priority": "Medium",
                        "category": "Feature Engineering",
                        "action": (
                            f"Review the strong relationship "
                            f"between {strongest['feature_a']} "
                            f"and {strongest['feature_b']} "
                            "for multicollinearity or "
                            "business dependency."
                        ),
                    }
                )

        if target is None:

            recommendations.append(
                {
                    "priority": "Medium",
                    "category": "Machine Learning",
                    "action": (
                        "Select a business target to "
                        "activate target-specific analysis."
                    ),
                }
            )

        if ml_readiness.get(
            "score",
            0,
        ) < 60:

            recommendations.append(
                {
                    "priority": "High",
                    "category": "ML Readiness",
                    "action": (
                        "Improve sample size, data quality, "
                        "feature engineering, and target definition "
                        "before production ML."
                    ),
                }
            )

        if not recommendations:

            recommendations.append(
                {
                    "priority": "Low",
                    "category": "Optimization",
                    "action": (
                        "Dataset is suitable for deeper "
                        "analytics and decision intelligence."
                    ),
                }
            )

        return recommendations

    # =========================================================
    # EXECUTIVE SUMMARY
    # =========================================================

    @staticmethod
    def _executive_summary(
        df: pd.DataFrame,
        target: str | None,
        health: dict[str, Any],
        quality: dict[str, Any],
        correlations: pd.DataFrame,
        outliers: dict[str, Any],
        risks: list[dict[str, Any]],
        ml_readiness: dict[str, Any],
    ) -> dict[str, Any]:

        total_outliers = sum(
            int(item.get("count", 0))
            for item in outliers.values()
        )

        strongest_relationship = None

        if not correlations.empty:

            strongest = correlations.iloc[0]

            strongest_relationship = (
                f"{strongest['feature_a']} ↔ "
                f"{strongest['feature_b']} "
                f"(r={float(strongest['correlation']):.2f})"
            )

        headline = (
            "NEXUS AI completed an autonomous "
            "dataset intelligence assessment."
        )

        summary_parts = [
            f"Dataset contains {len(df):,} rows "
            f"and {len(df.columns):,} columns.",
            (
                f"Data health score is "
                f"{health.get('score', 0):.1f}/100 "
                f"({health.get('status', 'Unknown')})."
            ),
        ]

        if target:
            summary_parts.append(
                f"Primary analytical target: {target}."
            )

        if risks:
            summary_parts.append(
                f"{len(risks)} potential risk(s) "
                "require attention."
            )

        if total_outliers:
            summary_parts.append(
                f"{total_outliers:,} potential "
                "outlier observations were detected."
            )

        if strongest_relationship:
            summary_parts.append(
                "Strongest numeric relationship: "
                + strongest_relationship
                + "."
            )

        return {
            "headline": headline,
            "summary": " ".join(
                summary_parts
            ),
            "high_priority_risks": sum(
                1
                for risk in risks
                if str(
                    risk.get(
                        "severity",
                        ""
                    )
                ).upper()
                == "HIGH"
            ),
            "total_risks": len(risks),
            "target": target,
            "health_score": health.get(
                "score",
                0,
            ),
            "ml_readiness": ml_readiness.get(
                "status",
                "Unknown",
            ),
        }

    # =========================================================
    # DECISION INTELLIGENCE
    # =========================================================

    @staticmethod
    def _decision_intelligence(
        df: pd.DataFrame,
        target: str | None,
        health: dict[str, Any],
        correlations: pd.DataFrame,
        outliers: dict[str, Any],
        risks: list[dict[str, Any]],
        ml_readiness: dict[str, Any],
    ) -> dict[str, Any]:

        signals = []

        if health.get(
            "score",
            0,
        ) >= 90:

            signals.append(
                "Data quality is currently strong."
            )

        elif health.get(
            "score",
            0,
        ) < 70:

            signals.append(
                "Data quality may materially affect decisions."
            )

        if not correlations.empty:

            strongest = correlations.iloc[0]

            signals.append(
                f"Strongest observed relationship is "
                f"{strongest['feature_a']} with "
                f"{strongest['feature_b']} "
                f"(r={float(strongest['correlation']):.2f})."
            )

        total_outliers = sum(
            int(item.get("count", 0))
            for item in outliers.values()
        )

        if total_outliers:
            signals.append(
                f"{total_outliers:,} potential "
                "outlier observations require review."
            )

        if target:
            decision = (
                f"Use {target} as the primary "
                "analytical target for deeper modeling."
            )
        else:
            decision = (
                "Define a business target before "
                "building target-specific predictive models."
            )

        return {
            "status": (
                "action_required"
                if risks
                else "stable"
            ),
            "decision": decision,
            "signals": signals,
            "risk_count": len(risks),
            "ml_ready": bool(
                ml_readiness.get(
                    "ready_for_ml",
                    False,
                )
            ),
        }