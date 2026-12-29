from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


ENGINE_VERSION = "6.5.1"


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
# METRIC DETECTION
# ============================================================

def find_metric(
    df: pd.DataFrame,
    candidates: list[str],
) -> str | None:

    lookup = {
        column.lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in lookup:

            return lookup[
                candidate.lower()
            ]

    return None


# ============================================================
# DIMENSION DETECTION
# ============================================================

def find_dimension_columns(
    df: pd.DataFrame,
) -> list[str]:

    dimensions = []

    for column in df.columns:

        series = df[column]

        name = column.lower()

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

        if (
            "date" in name
            or "time" in name
        ):
            continue

        if (
            series.dtype == "object"
            or str(
                series.dtype
            ) == "category"
            or series.dtype == "bool"
        ):

            unique_count = (
                series.nunique(
                    dropna=True
                )
            )

            if (
                unique_count >= 2
                and unique_count <= 100
            ):

                dimensions.append(
                    column
                )

    return dimensions


# ============================================================
# DIMENSION ANALYSIS
# ============================================================

def analyze_dimension(
    df: pd.DataFrame,
    dimension: str,
    profit_column: str | None,
    sales_column: str | None,
    quantity_column: str | None,
    discount_column: str | None,
) -> dict[str, Any]:

    columns = [
        dimension
    ]

    for column in [
        profit_column,
        sales_column,
        quantity_column,
        discount_column,
    ]:

        if (
            column
            and column not in columns
        ):

            columns.append(
                column
            )

    working = df[columns].copy()

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    for column in [
        profit_column,
        sales_column,
        quantity_column,
        discount_column,
    ]:

        if column:

            working[column] = pd.to_numeric(
                working[column],
                errors="coerce",
            )

    grouped = working.groupby(
        dimension,
        dropna=False,
    )

    results = []

    total_profit = (
        working[profit_column].sum()
        if profit_column
        else None
    )

    total_sales = (
        working[sales_column].sum()
        if sales_column
        else None
    )

    # Total gross loss across the entire dataset.
    total_gross_loss = None

    if profit_column:

        negative_profit = (
            working[
                profit_column
            ]
            .clip(upper=0)
        )

        total_gross_loss = float(
            -negative_profit.sum()
        )

    for value, group in grouped:

        row = {
            "dimension": str(
                dimension
            ),
            "value": (
                "Unknown"
                if pd.isna(value)
                else str(value)
            ),
            "rows": int(
                len(group)
            ),
        }

        # ----------------------------------------------------
        # PROFIT INTELLIGENCE
        # ----------------------------------------------------

        if profit_column:

            profit = group[
                profit_column
            ].dropna()

            if not profit.empty:

                total_group_profit = (
                    float(
                        profit.sum()
                    )
                )

                negative_values = (
                    profit[
                        profit < 0
                    ]
                )

                gross_loss = float(
                    -negative_values.sum()
                )

                loss_count = int(
                    len(
                        negative_values
                    )
                )

                loss_rate = (
                    loss_count
                    / len(profit)
                ) * 100

                average_loss = (
                    float(
                        negative_values.mean()
                    )
                    if loss_count
                    else 0.0
                )

                row.update(
                    {
                        "profit": safe_float(
                            total_group_profit
                        ),

                        "average_profit": safe_float(
                            profit.mean()
                        ),

                        "median_profit": safe_float(
                            profit.median()
                        ),

                        "gross_loss": safe_float(
                            gross_loss
                        ),

                        "loss_count": loss_count,

                        "loss_rate": round(
                            loss_rate,
                            4,
                        ),

                        "average_loss": safe_float(
                            average_loss
                        ),
                    }
                )

                if (
                    total_gross_loss
                    and total_gross_loss > 0
                ):

                    row[
                        "loss_contribution"
                    ] = safe_float(
                        gross_loss
                        / total_gross_loss
                    )

                else:

                    row[
                        "loss_contribution"
                    ] = 0.0

                if (
                    total_profit
                    and total_profit != 0
                ):

                    row[
                        "profit_contribution"
                    ] = safe_float(
                        total_group_profit
                        / total_profit
                    )

        # ----------------------------------------------------
        # SALES
        # ----------------------------------------------------

        if sales_column:

            sales = group[
                sales_column
            ].dropna()

            if not sales.empty:

                total_group_sales = (
                    float(
                        sales.sum()
                    )
                )

                row[
                    "sales"
                ] = safe_float(
                    total_group_sales
                )

                row[
                    "average_sales"
                ] = safe_float(
                    sales.mean()
                )

                if (
                    total_sales
                    and total_sales != 0
                ):

                    row[
                        "sales_contribution"
                    ] = safe_float(
                        total_group_sales
                        / total_sales
                    )

        # ----------------------------------------------------
        # QUANTITY
        # ----------------------------------------------------

        if quantity_column:

            quantity = group[
                quantity_column
            ].dropna()

            if not quantity.empty:

                row[
                    "quantity"
                ] = safe_float(
                    quantity.sum()
                )

                row[
                    "average_quantity"
                ] = safe_float(
                    quantity.mean()
                )

        # ----------------------------------------------------
        # DISCOUNT
        # ----------------------------------------------------

        if discount_column:

            discount = group[
                discount_column
            ].dropna()

            if not discount.empty:

                row[
                    "average_discount"
                ] = safe_float(
                    discount.mean()
                )

        results.append(
            row
        )

    return {
        "dimension": dimension,
        "group_count": len(
            results
        ),
        "groups": results,
    }


# ============================================================
# LOSS DRIVER RANKING
# ============================================================

def rank_loss_drivers(
    dimension_results: list[
        dict[str, Any]
    ],
) -> list[dict[str, Any]]:

    drivers = []

    for dimension_result in (
        dimension_results
    ):

        dimension = (
            dimension_result[
                "dimension"
            ]
        )

        for group in (
            dimension_result[
                "groups"
            ]
        ):

            gross_loss = group.get(
                "gross_loss",
                0,
            )

            loss_count = group.get(
                "loss_count",
                0,
            )

            loss_rate = group.get(
                "loss_rate",
                0,
            )

            if gross_loss <= 0:
                continue

            # ------------------------------------------------
            # Driver score
            #
            # Primarily driven by gross loss.
            # Loss count and loss rate provide
            # secondary weighting.
            # ------------------------------------------------

            score = (
                gross_loss
                * (
                    1
                    + min(
                        loss_rate / 100,
                        1.0,
                    )
                )
                * (
                    1
                    + min(
                        loss_count / 100,
                        1.0,
                    )
                )
            )

            drivers.append(
                {
                    "dimension": dimension,

                    "value": group[
                        "value"
                    ],

                    "gross_loss": safe_float(
                        gross_loss
                    ),

                    "profit": group.get(
                        "profit"
                    ),

                    "sales": group.get(
                        "sales"
                    ),

                    "loss_count": (
                        loss_count
                    ),

                    "loss_rate": (
                        loss_rate
                    ),

                    "average_loss": group.get(
                        "average_loss"
                    ),

                    "loss_contribution": group.get(
                        "loss_contribution",
                        0,
                    ),

                    "driver_score": safe_float(
                        score
                    ),
                }
            )

    drivers.sort(
        key=lambda item: item[
            "driver_score"
        ],
        reverse=True,
    )

    return drivers[:50]


# ============================================================
# LOSS-MAKING GROUPS
# ============================================================

def identify_loss_making_groups(
    dimension_results: list[
        dict[str, Any]
    ],
) -> list[dict[str, Any]]:

    results = []

    for dimension_result in (
        dimension_results
    ):

        dimension = (
            dimension_result[
                "dimension"
            ]
        )

        for group in (
            dimension_result[
                "groups"
            ]
        ):

            gross_loss = group.get(
                "gross_loss",
                0,
            )

            if gross_loss <= 0:
                continue

            results.append(
                {
                    "dimension": dimension,

                    "value": group[
                        "value"
                    ],

                    "profit": group.get(
                        "profit"
                    ),

                    "gross_loss": (
                        gross_loss
                    ),

                    "sales": group.get(
                        "sales"
                    ),

                    "loss_count": group.get(
                        "loss_count",
                        0,
                    ),

                    "loss_rate": group.get(
                        "loss_rate"
                    ),

                    "average_loss": group.get(
                        "average_loss"
                    ),

                    "loss_contribution": group.get(
                        "loss_contribution",
                        0,
                    ),

                    "rows": group.get(
                        "rows"
                    ),
                }
            )

    results.sort(
        key=lambda item: item[
            "gross_loss"
        ],
        reverse=True,
    )

    return results[:50]


# ============================================================
# RCA INSIGHTS
# ============================================================

def generate_rca_insights(
    loss_drivers: list[
        dict[str, Any]
    ],
    loss_groups: list[
        dict[str, Any]
    ],
) -> list[str]:

    insights = []

    # --------------------------------------------------------
    # Strongest gross-loss concentration
    # --------------------------------------------------------

    if loss_drivers:

        driver = loss_drivers[0]

        insights.append(
            (
                f"The largest observed gross-loss "
                f"concentration is "
                f"{driver['dimension']}="
                f"{driver['value']}, accounting for "
                f"{driver['gross_loss']} in gross losses."
            )
        )

        if (
            driver.get(
                "loss_contribution"
            )
            is not None
        ):

            contribution = (
                driver[
                    "loss_contribution"
                ]
                * 100
            )

            insights.append(
                (
                    f"This group represents "
                    f"{round(contribution, 2)}% "
                    f"of total observed gross loss."
                )
            )

    # --------------------------------------------------------
    # Highest loss rate
    # --------------------------------------------------------

    if loss_groups:

        highest_rate = max(
            loss_groups,
            key=lambda item: (
                item.get(
                    "loss_rate"
                )
                or 0
            ),
        )

        if (
            highest_rate.get(
                "loss_rate"
            )
            is not None
        ):

            insights.append(
                (
                    f"The highest observed loss "
                    f"rate is "
                    f"{highest_rate['dimension']}="
                    f"{highest_rate['value']} at "
                    f"{highest_rate['loss_rate']}%."
                )
            )

    # --------------------------------------------------------
    # Largest individual average loss
    # --------------------------------------------------------

    if loss_groups:

        deepest = min(
            loss_groups,
            key=lambda item: (
                item.get(
                    "average_loss"
                )
                or 0
            ),
        )

        insights.append(
            (
                f"The deepest average loss is "
                f"associated with "
                f"{deepest['dimension']}="
                f"{deepest['value']}, at "
                f"{deepest['average_loss']} per "
                f"loss-making transaction."
            )
        )

    if not insights:

        insights.append(
            "No loss-making business groups "
            "were identified."
        )

    return insights


# ============================================================
# PUBLIC API
# ============================================================

def run_root_cause_intelligence(
    df: pd.DataFrame,
) -> dict[str, Any]:

    if df is None or df.empty:

        return {
            "available": False,
            "engine_version": ENGINE_VERSION,
            "reason": "Dataset is empty.",
        }

    profit_column = find_metric(
        df,
        [
            "Profit",
            "Net_Profit",
            "Net Profit",
        ],
    )

    sales_column = find_metric(
        df,
        [
            "Sales",
            "Revenue",
        ],
    )

    quantity_column = find_metric(
        df,
        [
            "Quantity",
            "Units",
            "Volume",
        ],
    )

    discount_column = find_metric(
        df,
        [
            "Discount",
            "Discount_Rate",
            "Discount Rate",
        ],
    )

    dimensions = (
        find_dimension_columns(df)
    )

    dimension_results = []

    for dimension in dimensions:

        try:

            result = analyze_dimension(
                df,
                dimension,
                profit_column,
                sales_column,
                quantity_column,
                discount_column,
            )

            dimension_results.append(
                result
            )

        except Exception:
            continue

    loss_drivers = (
        rank_loss_drivers(
            dimension_results
        )
    )

    loss_groups = (
        identify_loss_making_groups(
            dimension_results
        )
    )

    insights = (
        generate_rca_insights(
            loss_drivers,
            loss_groups,
        )
    )

    total_gross_loss = 0.0

    if profit_column:

        profit = pd.to_numeric(
            df[profit_column],
            errors="coerce",
        )

        total_gross_loss = float(
            -profit[
                profit < 0
            ].sum()
        )

    return {
        "available": True,

        "engine_version": ENGINE_VERSION,

        "metrics": {
            "profit": profit_column,
            "sales": sales_column,
            "quantity": quantity_column,
            "discount": discount_column,
        },

        "dimensions_analyzed": dimensions,

        "total_gross_loss": safe_float(
            total_gross_loss
        ),

        "dimension_analysis": (
            dimension_results
        ),

        "loss_drivers": loss_drivers,

        "loss_making_groups": (
            loss_groups
        ),

        "automated_insights": insights,

        "causal_note": (
            "These results identify observed "
            "associations and concentrations. "
            "They do not establish causation."
        ),
    }