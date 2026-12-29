from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class ProfitLossIntelligence:
    """
    NEXUS AI Profit & Loss Intelligence Engine.

    Detects:
    - profitable records
    - loss-making records
    - total profit
    - total loss
    - loss rate
    - loss drivers by categorical dimensions
    - evidence-based possible reasons
    - recommended actions
    - worst loss transactions

    Important:
    The engine reports observed relationships and signals.
    It does not claim statistical causation unless supported
    by an appropriate causal analysis.
    """

    # =========================================================
    # HELPERS
    # =========================================================

    @staticmethod
    def _find_column(
        df: pd.DataFrame,
        candidates: list[str],
    ) -> str | None:

        normalized = {
            str(column).strip().lower(): column
            for column in df.columns
        }

        # Exact match first
        for candidate in candidates:
            if candidate.lower() in normalized:
                return normalized[candidate.lower()]

        # Partial match second
        for column in df.columns:

            column_text = str(column).strip().lower()

            for candidate in candidates:

                if candidate.lower() in column_text:
                    return column

        return None

    @staticmethod
    def _clean_numeric(
        series: pd.Series,
    ) -> pd.Series:

        return (
            pd.to_numeric(
                series,
                errors="coerce",
            )
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .fillna(0)
        )

    @staticmethod
    def _safe_float(
        value: Any,
    ) -> float:

        try:

            number = float(value)

            if not np.isfinite(number):
                return 0.0

            return number

        except Exception:

            return 0.0

    @staticmethod
    def _round_record(
        record: dict[str, Any],
    ) -> dict[str, Any]:

        result = {}

        for key, value in record.items():

            if isinstance(value, (np.integer,)):
                result[key] = int(value)

            elif isinstance(value, (np.floating,)):
                result[key] = round(float(value), 4)

            elif isinstance(value, float):
                result[key] = round(value, 4)

            elif pd.isna(value):
                result[key] = None

            else:
                result[key] = value

        return result

    # =========================================================
    # DRIVER ANALYSIS
    # =========================================================

    @classmethod
    def _dimension_analysis(
        cls,
        df: pd.DataFrame,
        dimension: str,
        profit_column: str,
        discount_column: str | None,
        sales_column: str | None,
    ) -> list[dict[str, Any]]:

        if dimension not in df.columns:
            return []

        working = df.copy()

        working[profit_column] = cls._clean_numeric(
            working[profit_column]
        )

        if discount_column:

            working[discount_column] = cls._clean_numeric(
                working[discount_column]
            )

        if sales_column:

            working[sales_column] = cls._clean_numeric(
                working[sales_column]
            )

        working[dimension] = (
            working[dimension]
            .astype(str)
            .replace(
                "nan",
                "Unknown",
            )
        )

        grouped = (
            working
            .groupby(dimension, dropna=False)
            .agg(
                records=(profit_column, "size"),
                total_profit=(profit_column, "sum"),
                average_profit=(profit_column, "mean"),
                loss_records=(
                    profit_column,
                    lambda x: int((x < 0).sum()),
                ),
                profit_records=(
                    profit_column,
                    lambda x: int((x > 0).sum()),
                ),
            )
            .reset_index()
        )

        if discount_column:

            discount_stats = (
                working
                .groupby(dimension)[discount_column]
                .mean()
                .reset_index(
                    name="average_discount"
                )
            )

            grouped = grouped.merge(
                discount_stats,
                on=dimension,
                how="left",
            )

        if sales_column:

            sales_stats = (
                working
                .groupby(dimension)[sales_column]
                .sum()
                .reset_index(
                    name="total_sales"
                )
            )

            grouped = grouped.merge(
                sales_stats,
                on=dimension,
                how="left",
            )

        grouped["loss_rate"] = (
            grouped["loss_records"]
            / grouped["records"]
            * 100
        )

        grouped["loss_amount"] = (
            -grouped["total_profit"]
        ).clip(lower=0)

        result = []

        for _, row in grouped.iterrows():

            item = {
                "dimension": dimension,
                "value": str(row[dimension]),
                "records": int(row["records"]),
                "total_profit": round(
                    cls._safe_float(
                        row["total_profit"]
                    ),
                    2,
                ),
                "average_profit": round(
                    cls._safe_float(
                        row["average_profit"]
                    ),
                    2,
                ),
                "profit_records": int(
                    row["profit_records"]
                ),
                "loss_records": int(
                    row["loss_records"]
                ),
                "loss_rate": round(
                    cls._safe_float(
                        row["loss_rate"]
                    ),
                    2,
                ),
                "loss_amount": round(
                    cls._safe_float(
                        row["loss_amount"]
                    ),
                    2,
                ),
            }

            if discount_column:

                item["average_discount"] = round(
                    cls._safe_float(
                        row.get(
                            "average_discount",
                            0,
                        )
                    ),
                    4,
                )

            if sales_column:

                item["total_sales"] = round(
                    cls._safe_float(
                        row.get(
                            "total_sales",
                            0,
                        )
                    ),
                    2,
                )

            result.append(item)

        # Most financially important loss drivers first
        result.sort(
            key=lambda x: (
                x["loss_amount"],
                x["loss_rate"],
            ),
            reverse=True,
        )

        return result[:10]

    # =========================================================
    # REASON GENERATION
    # =========================================================

    @classmethod
    def _generate_reasons(
        cls,
        df: pd.DataFrame,
        profit_column: str,
        discount_column: str | None,
        sales_column: str | None,
        margin_column: str | None,
    ) -> list[dict[str, Any]]:

        reasons: list[dict[str, Any]] = []

        profit = cls._clean_numeric(
            df[profit_column]
        )

        profitable = df.loc[profit > 0].copy()
        loss = df.loc[profit < 0].copy()

        # -----------------------------------------------------
        # LOSS RECORDS
        # -----------------------------------------------------

        if not loss.empty:

            loss_total = abs(
                float(
                    profit.loc[
                        profit < 0
                    ].sum()
                )
            )

            reasons.append(
                {
                    "type": "Loss transactions",
                    "severity": "critical",
                    "finding": (
                        f"{len(loss):,} records have negative "
                        f"profit, representing approximately "
                        f"{loss_total:,.2f} in total loss."
                    ),
                    "action": (
                        "Review these transactions first and "
                        "identify the products, segments and "
                        "channels responsible for the losses."
                    ),
                }
            )

        # -----------------------------------------------------
        # DISCOUNT SIGNAL
        # -----------------------------------------------------

        if (
            discount_column
            and not loss.empty
            and not profitable.empty
        ):

            loss_discount = cls._clean_numeric(
                loss[discount_column]
            ).mean()

            profit_discount = cls._clean_numeric(
                profitable[discount_column]
            ).mean()

            difference = (
                loss_discount
                - profit_discount
            )

            if difference > 0:

                reasons.append(
                    {
                        "type": "Discount signal",
                        "severity": "warning",
                        "finding": (
                            f"Loss-making records have an average "
                            f"discount of {loss_discount:.2%}, "
                            f"compared with {profit_discount:.2%} "
                            f"for profitable records."
                        ),
                        "action": (
                            "Review discount thresholds and require "
                            "approval for discounts that push "
                            "transactions below acceptable margins."
                        ),
                    }
                )

        # -----------------------------------------------------
        # MARGIN SIGNAL
        # -----------------------------------------------------

        if (
            margin_column
            and not loss.empty
            and not profitable.empty
        ):

            loss_margin = cls._clean_numeric(
                loss[margin_column]
            ).mean()

            profit_margin = cls._clean_numeric(
                profitable[margin_column]
            ).mean()

            if loss_margin < profit_margin:

                reasons.append(
                    {
                        "type": "Margin signal",
                        "severity": "warning",
                        "finding": (
                            f"Loss-making records have an average "
                            f"profit margin of {loss_margin:.2%}, "
                            f"versus {profit_margin:.2%} for "
                            f"profitable records."
                        ),
                        "action": (
                            "Review pricing and underlying costs "
                            "for low-margin transactions."
                        ),
                    }
                )

        # -----------------------------------------------------
        # SALES / PROFIT SIGNAL
        # -----------------------------------------------------

        if (
            sales_column
            and not loss.empty
        ):

            sales = cls._clean_numeric(
                df[sales_column]
            )

            loss_sales = (
                sales.loc[
                    profit < 0
                ].sum()
            )

            total_sales = sales.sum()

            if total_sales:

                loss_sales_share = (
                    loss_sales
                    / total_sales
                    * 100
                )

                reasons.append(
                    {
                        "type": "Revenue exposure",
                        "severity": (
                            "critical"
                            if loss_sales_share >= 20
                            else "info"
                        ),
                        "finding": (
                            f"Loss-making transactions account for "
                            f"approximately {loss_sales_share:.2f}% "
                            f"of total sales value."
                        ),
                        "action": (
                            "Prioritize high-value loss transactions "
                            "because correcting them can have a "
                            "larger financial impact."
                        ),
                    }
                )

        if not reasons:

            reasons.append(
                {
                    "type": "Profitability",
                    "severity": "info",
                    "finding": (
                        "No strong loss-driver signal was detected "
                        "from the available profitability fields."
                    ),
                    "action": (
                        "Review pricing, costs, discounts and "
                        "segment-level profitability."
                    ),
                }
            )

        return reasons

    # =========================================================
    # MAIN ANALYSIS
    # =========================================================

    @classmethod
    def analyze(
        cls,
        df: pd.DataFrame,
    ) -> dict[str, Any]:

        if df is None or df.empty:

            return {
                "success": False,
                "message": "Dataset is empty.",
            }

        working = df.copy()

        profit_column = cls._find_column(
            working,
            [
                "profit",
                "earnings",
                "net_profit",
                "net income",
            ],
        )

        sales_column = cls._find_column(
            working,
            [
                "sales",
                "revenue",
                "turnover",
                "income",
            ],
        )

        discount_column = cls._find_column(
            working,
            [
                "discount",
                "discount_rate",
            ],
        )

        margin_column = cls._find_column(
            working,
            [
                "profit_margin",
                "margin",
                "profit margin",
            ],
        )

        if profit_column is None:

            return {
                "success": False,
                "message": (
                    "No profit column was detected. "
                    "Expected a column such as Profit, "
                    "Net Profit or Earnings."
                ),
            }

        # -----------------------------------------------------
        # CLEAN PROFIT
        # -----------------------------------------------------

        working[profit_column] = cls._clean_numeric(
            working[profit_column]
        )

        profit = working[profit_column]

        profitable_df = working.loc[
            profit > 0
        ].copy()

        loss_df = working.loc[
            profit < 0
        ].copy()

        neutral_df = working.loc[
            profit == 0
        ].copy()

        total_profit = float(
            profitable_df[profit_column].sum()
        )

        total_loss = abs(
            float(
                loss_df[profit_column].sum()
            )
        )

        net_profit = float(
            profit.sum()
        )

        total_records = len(working)

        profitable_records = len(
            profitable_df
        )

        loss_records = len(
            loss_df
        )

        neutral_records = len(
            neutral_df
        )

        loss_rate = (
            loss_records
            / total_records
            * 100
            if total_records
            else 0
        )

        profit_rate = (
            profitable_records
            / total_records
            * 100
            if total_records
            else 0
        )

        # -----------------------------------------------------
        # OVERALL STATUS
        # -----------------------------------------------------

        if net_profit > 0:

            overall_status = "profitable"

        elif net_profit < 0:

            overall_status = "loss"

        else:

            overall_status = "neutral"

        # -----------------------------------------------------
        # DIMENSIONS
        # -----------------------------------------------------

        candidate_dimensions = [
            "Product",
            "Category",
            "Region",
            "Customer_Segment",
            "Sales_Channel",
        ]

        available_dimensions = [
            column
            for column in candidate_dimensions
            if column in working.columns
        ]

        drivers = {}

        for dimension in available_dimensions:

            drivers[dimension] = cls._dimension_analysis(
                working,
                dimension,
                profit_column,
                discount_column,
                sales_column,
            )

        # -----------------------------------------------------
        # WORST LOSS TRANSACTIONS
        # -----------------------------------------------------

        worst_loss = loss_df.sort_values(
            by=profit_column,
            ascending=True,
        ).head(20)

        worst_loss_records = []

        for _, row in worst_loss.iterrows():

            record = {}

            for column in working.columns:

                value = row[column]

                if isinstance(value, (np.integer,)):
                    value = int(value)

                elif isinstance(value, (np.floating,)):
                    value = float(value)

                elif pd.isna(value):
                    value = None

                record[str(column)] = value

            worst_loss_records.append(
                cls._round_record(record)
            )

        # -----------------------------------------------------
        # BEST PROFIT TRANSACTIONS
        # -----------------------------------------------------

        best_profit = (
            profitable_df
            .sort_values(
                by=profit_column,
                ascending=False,
            )
            .head(10)
        )

        best_profit_records = []

        for _, row in best_profit.iterrows():

            record = {}

            for column in working.columns:

                value = row[column]

                if isinstance(value, (np.integer,)):
                    value = int(value)

                elif isinstance(value, (np.floating,)):
                    value = float(value)

                elif pd.isna(value):
                    value = None

                record[str(column)] = value

            best_profit_records.append(
                cls._round_record(record)
            )

        # -----------------------------------------------------
        # REASONS
        # -----------------------------------------------------

        reasons = cls._generate_reasons(
            working,
            profit_column,
            discount_column,
            sales_column,
            margin_column,
        )

        # -----------------------------------------------------
        # RECOMMENDATION
        # -----------------------------------------------------

        if loss_records == 0:

            recommendation = (
                "No loss-making transactions were detected. "
                "Maintain pricing discipline and continue "
                "monitoring margins."
            )

        else:

            recommendation = (
                "Prioritize the highest-loss products and "
                "segments, review their pricing and discount "
                "levels, investigate underlying costs, and "
                "set minimum acceptable profit margins."
            )

        # -----------------------------------------------------
        # TOP LOSS DRIVERS
        # -----------------------------------------------------

        top_loss_drivers = []

        for dimension, values in drivers.items():

            if not values:
                continue

            strongest = values[0]

            if strongest["loss_amount"] > 0:

                top_loss_drivers.append(
                    {
                        "dimension": dimension,
                        "value": strongest["value"],
                        "loss_amount": strongest[
                            "loss_amount"
                        ],
                        "loss_records": strongest[
                            "loss_records"
                        ],
                        "loss_rate": strongest[
                            "loss_rate"
                        ],
                    }
                )

        top_loss_drivers.sort(
            key=lambda item: item["loss_amount"],
            reverse=True,
        )

        return {
            "success": True,
            "status": overall_status,

            "columns": {
                "profit": profit_column,
                "sales": sales_column,
                "discount": discount_column,
                "profit_margin": margin_column,
            },

            "summary": {
                "total_records": total_records,
                "profitable_records": profitable_records,
                "loss_records": loss_records,
                "neutral_records": neutral_records,
                "profit_rate": round(
                    profit_rate,
                    2,
                ),
                "loss_rate": round(
                    loss_rate,
                    2,
                ),
                "total_profit": round(
                    total_profit,
                    2,
                ),
                "total_loss": round(
                    total_loss,
                    2,
                ),
                "net_profit": round(
                    net_profit,
                    2,
                ),
            },

            "reasons": reasons,

            "top_loss_drivers": top_loss_drivers,

            "drivers": drivers,

            "worst_loss_transactions": (
                worst_loss_records
            ),

            "best_profit_transactions": (
                best_profit_records
            ),

            "recommendation": recommendation,

            "interpretation": (
                "Reasons are generated from observed differences "
                "between profitable and loss-making records and "
                "segment-level patterns. They should be treated "
                "as analytical signals, not proof of causation."
            ),
        }