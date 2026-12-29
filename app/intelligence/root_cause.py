from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def investigate_losses(
    df: pd.DataFrame,
    profit_column: str | None,
) -> dict[str, Any]:

    if not profit_column or profit_column not in df.columns:
        return {
            "available": False,
            "loss_records": 0,
            "total_loss": 0.0,
            "drivers": [],
            "interactions": [],
        }

    profit = pd.to_numeric(
        df[profit_column],
        errors="coerce",
    )

    loss_mask = profit < 0
    loss_df = df.loc[loss_mask].copy()

    total_loss = float(
        abs(profit.loc[loss_mask].sum())
    )

    drivers: list[dict[str, Any]] = []

    categorical_columns = list(
        df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns
    )

    for column in categorical_columns:

        if loss_df.empty:
            continue

        grouped = (
            loss_df.groupby(column)[profit_column]
            .agg(["count", "sum"])
            .sort_values("sum")
        )

        for group, row in grouped.head(10).iterrows():

            loss_amount = abs(float(row["sum"]))

            if loss_amount <= 0:
                continue

            drivers.append(
                {
                    "dimension": str(column),
                    "value": str(group),
                    "loss": round(loss_amount, 2),
                    "loss_records": int(row["count"]),
                    "loss_share": round(
                        (
                            loss_amount / total_loss * 100
                            if total_loss
                            else 0
                        ),
                        2,
                    ),
                    "evidence": (
                        f"{column}={group} contains "
                        f"{int(row['count'])} loss-making "
                        f"records with "
                        f"{loss_amount:.2f} aggregate loss."
                    ),
                }
            )

    drivers.sort(
        key=lambda x: x["loss"],
        reverse=True,
    )

    interactions: list[dict[str, Any]] = []

    if len(categorical_columns) >= 2 and not loss_df.empty:

        candidates = categorical_columns[:8]

        for i, first in enumerate(candidates):
            for second in candidates[i + 1:]:

                grouped = (
                    loss_df.groupby(
                        [first, second]
                    )[profit_column]
                    .agg(["count", "sum"])
                    .sort_values("sum")
                    .head(5)
                )

                for (
                    first_value,
                    second_value,
                ), row in grouped.iterrows():

                    loss_amount = abs(float(row["sum"]))

                    if loss_amount <= 0:
                        continue

                    interactions.append(
                        {
                            "dimensions": [
                                str(first),
                                str(second),
                            ],
                            "values": [
                                str(first_value),
                                str(second_value),
                            ],
                            "loss": round(
                                loss_amount,
                                2,
                            ),
                            "records": int(row["count"]),
                            "loss_share": round(
                                (
                                    loss_amount
                                    / total_loss
                                    * 100
                                    if total_loss
                                    else 0
                                ),
                                2,
                            ),
                        }
                    )

    interactions.sort(
        key=lambda x: x["loss"],
        reverse=True,
    )

    return {
        "available": True,
        "loss_records": int(loss_mask.sum()),
        "total_loss": round(total_loss, 2),
        "loss_rate": round(
            float(loss_mask.mean() * 100),
            4,
        ),
        "drivers": drivers[:30],
        "interactions": interactions[:30],
        "methodology": (
            "Observed loss concentration and interaction "
            "analysis. These results identify associations "
            "and concentration patterns; they do not by "
            "themselves prove causation."
        ),
    }