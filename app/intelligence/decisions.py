from __future__ import annotations

from typing import Any


def build_decision(
    *,
    rows: int,
    net_profit: float,
    total_loss: float,
    loss_rate: float,
    quality_score: float,
    loss_analysis: dict[str, Any],
    anomaly_analysis: dict[str, Any],
) -> dict[str, Any]:

    signals: list[str] = []
    actions: list[dict[str, Any]] = []
    risks: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []

    # ---------------------------------------------------------
    # PROFITABILITY INTELLIGENCE
    # ---------------------------------------------------------

    if net_profit > 0:
        signals.append(
            "Overall profitability is positive."
        )
    elif net_profit < 0:
        signals.append(
            "Overall profitability is negative."
        )
    else:
        signals.append(
            "The dataset shows approximately zero net profit."
        )

    # ---------------------------------------------------------
    # LOSS INTELLIGENCE
    # ---------------------------------------------------------

    if loss_rate <= 1:
        signals.append(
            "Loss-making transactions are relatively contained."
        )

    elif loss_rate <= 5:
        signals.append(
            "Loss-making transactions require targeted investigation."
        )

    else:
        signals.append(
            "Loss-making transactions represent a material business risk."
        )

    # ---------------------------------------------------------
    # TOP LOSS DRIVER
    # ---------------------------------------------------------

    drivers = loss_analysis.get("drivers", [])

    if drivers:

        top = drivers[0]

        dimension = top.get(
            "dimension",
            "Unknown dimension",
        )

        value = top.get(
            "value",
            "Unknown value",
        )

        loss = float(
            top.get("loss", 0)
        )

        loss_records = int(
            top.get("loss_records", 0)
        )

        loss_share = float(
            top.get("loss_share", 0)
        )

        signals.append(
            f"Largest observed loss concentration: "
            f"{dimension}={value}."
        )

        actions.append(
            {
                "priority": "HIGH",
                "type": "ROOT_CAUSE",
                "title": (
                    f"Investigate {dimension}={value}"
                ),
                "reason": (
                    f"This segment contains "
                    f"{loss_records} loss-making records "
                    f"with approximately {loss:.2f} "
                    f"aggregate loss."
                ),
                "loss_share": round(
                    loss_share,
                    2,
                ),
                "expected_effect": (
                    "Identify pricing, product, channel, "
                    "discount, customer or operational "
                    "conditions associated with the "
                    "observed losses."
                ),
            }
        )

        evidence.append(
            {
                "metric": "Top Loss Driver",
                "value": (
                    f"{dimension}={value} | "
                    f"Loss: {loss:.2f}"
                ),
                "loss_share": round(
                    loss_share,
                    2,
                ),
            }
        )

    # ---------------------------------------------------------
    # INTERACTION INTELLIGENCE
    # ---------------------------------------------------------

    interactions = loss_analysis.get(
        "interactions",
        [],
    )

    if interactions:

        top_interaction = interactions[0]

        dimensions = top_interaction.get(
            "dimensions",
            [],
        )

        values = top_interaction.get(
            "values",
            [],
        )

        interaction_loss = float(
            top_interaction.get(
                "loss",
                0,
            )
        )

        if len(dimensions) >= 2 and len(values) >= 2:

            signals.append(
                "A multi-dimensional loss concentration "
                "was detected."
            )

            actions.append(
                {
                    "priority": "HIGH",
                    "type": "INTERACTION_ANALYSIS",
                    "title": (
                        "Investigate combined loss pattern"
                    ),
                    "reason": (
                        f"{dimensions[0]}={values[0]} combined "
                        f"with {dimensions[1]}={values[1]} "
                        f"shows approximately "
                        f"{interaction_loss:.2f} loss."
                    ),
                    "expected_effect": (
                        "Determine whether the combination "
                        "of business conditions creates a "
                        "higher-risk segment."
                    ),
                }
            )

    # ---------------------------------------------------------
    # ANOMALY INTELLIGENCE
    # ---------------------------------------------------------

    anomaly_count = int(
        anomaly_analysis.get(
            "count",
            0,
        )
    )

    anomaly_rate = float(
        anomaly_analysis.get(
            "rate",
            0,
        )
    )

    if anomaly_count > 0:

        severity = (
            "HIGH"
            if anomaly_rate >= 10
            else "MEDIUM"
            if anomaly_rate >= 3
            else "LOW"
        )

        risks.append(
            {
                "type": "ANOMALY",
                "severity": severity,
                "message": (
                    f"{anomaly_rate:.2f}% of records "
                    "were flagged as potentially anomalous."
                ),
                "records": anomaly_count,
            }
        )

        actions.append(
            {
                "priority": "MEDIUM",
                "type": "ANOMALY_REVIEW",
                "title": "Investigate anomalous records",
                "reason": (
                    "Unusual observations may represent "
                    "data-quality problems, exceptional "
                    "transactions or genuine operational events."
                ),
                "expected_effect": (
                    "Separate normal business patterns "
                    "from exceptional observations."
                ),
            }
        )

    # ---------------------------------------------------------
    # DATA QUALITY INTELLIGENCE
    # ---------------------------------------------------------

    if quality_score < 60:

        risks.append(
            {
                "type": "DATA_QUALITY",
                "severity": "CRITICAL",
                "message": (
                    "Data quality is critically low. "
                    "Business decisions should be treated "
                    "with caution until the underlying data "
                    "is corrected."
                ),
            }
        )

        actions.insert(
            0,
            {
                "priority": "CRITICAL",
                "type": "DATA_QUALITY",
                "title": "Resolve data-quality issues",
                "reason": (
                    "The current data quality can materially "
                    "affect analytical reliability."
                ),
                "expected_effect": (
                    "Improve confidence in downstream decisions."
                ),
            },
        )

    elif quality_score < 80:

        risks.append(
            {
                "type": "DATA_QUALITY",
                "severity": "HIGH",
                "message": (
                    "Data quality is below the recommended "
                    "decision threshold."
                ),
            }
        )

        actions.insert(
            0,
            {
                "priority": "HIGH",
                "type": "DATA_QUALITY",
                "title": "Improve data quality",
                "reason": (
                    "Missing, duplicated or inconsistent "
                    "records may affect analysis."
                ),
                "expected_effect": (
                    "Increase analytical reliability."
                ),
            },
        )

    elif quality_score < 95:

        risks.append(
            {
                "type": "DATA_QUALITY",
                "severity": "MEDIUM",
                "message": (
                    "Minor data-quality issues were detected."
                ),
            }
        )

    # ---------------------------------------------------------
    # PROFITABILITY RISK
    # ---------------------------------------------------------

    if net_profit < 0:

        risks.append(
            {
                "type": "PROFITABILITY",
                "severity": "CRITICAL",
                "message": (
                    "Net profitability is negative."
                ),
            }
        )

        actions.insert(
            0,
            {
                "priority": "CRITICAL",
                "type": "PROFITABILITY",
                "title": "Investigate negative profitability",
                "reason": (
                    "Aggregate profit is below zero."
                ),
                "expected_effect": (
                    "Identify and eliminate major sources "
                    "of negative contribution."
                ),
            },
        )

    elif loss_rate >= 10:

        risks.append(
            {
                "type": "LOSS_RATE",
                "severity": "HIGH",
                "message": (
                    f"Loss-making transactions represent "
                    f"{loss_rate:.2f}% of the dataset."
                ),
            }
        )

    # ---------------------------------------------------------
    # DEFAULT GROWTH / MONITORING ACTION
    # ---------------------------------------------------------

    if (
        net_profit > 0
        and loss_rate < 5
        and quality_score >= 80
    ):

        actions.append(
            {
                "priority": "MEDIUM",
                "type": "GROWTH",
                "title": "Protect high-performing segments",
                "reason": (
                    "Overall profitability is positive "
                    "with relatively contained losses."
                ),
                "expected_effect": (
                    "Preserve profitable business patterns "
                    "while reducing localized losses."
                ),
            }
        )

    # ---------------------------------------------------------
    # FALLBACK
    # ---------------------------------------------------------

    if not actions:

        actions.append(
            {
                "priority": "LOW",
                "type": "MONITOR",
                "title": "Continue monitoring",
                "reason": (
                    "No material negative pattern was "
                    "detected by the current analytical layer."
                ),
                "expected_effect": (
                    "Maintain visibility over changing "
                    "business conditions."
                ),
            }
        )

    # ---------------------------------------------------------
    # DECISION SUMMARY
    # ---------------------------------------------------------

    if net_profit > 0 and loss_rate < 5:

        decision = (
            "The dataset indicates a generally healthy "
            "profitability position with targeted areas "
            "requiring investigation."
        )

    elif net_profit > 0:

        decision = (
            "The business remains profitable, but the "
            "observed loss pattern requires corrective "
            "investigation."
        )

    elif net_profit < 0:

        decision = (
            "The dataset indicates a negative profitability "
            "position requiring immediate investigation."
        )

    else:

        decision = (
            "The dataset does not show a meaningful "
            "aggregate profitability result."
        )

    # ---------------------------------------------------------
    # CONFIDENCE ENGINE
    # ---------------------------------------------------------

    confidence = 60.0

    if rows >= 1000:
        confidence += 10

    elif rows >= 100:
        confidence += 5

    if quality_score >= 95:
        confidence += 10

    elif quality_score >= 85:
        confidence += 5

    if loss_analysis.get("available"):
        confidence += 5

    if anomaly_analysis.get("available"):
        confidence += 5

    if confidence > 95:
        confidence = 95

    if confidence >= 80:
        confidence_level = "High"

    elif confidence >= 65:
        confidence_level = "Medium"

    else:
        confidence_level = "Low"

    # ---------------------------------------------------------
    # EVIDENCE
    # ---------------------------------------------------------

    evidence.extend(
        [
            {
                "metric": "Rows",
                "value": rows,
            },
            {
                "metric": "Net Profit",
                "value": round(
                    net_profit,
                    2,
                ),
            },
            {
                "metric": "Total Loss",
                "value": round(
                    total_loss,
                    2,
                ),
            },
            {
                "metric": "Loss Rate",
                "value": round(
                    loss_rate,
                    4,
                ),
            },
            {
                "metric": "Data Quality",
                "value": round(
                    quality_score,
                    2,
                ),
            },
            {
                "metric": "Anomaly Rate",
                "value": round(
                    anomaly_rate,
                    4,
                ),
            },
        ]
    )

    return {
        "decision": decision,
        "confidence": round(
            confidence,
            1,
        ),
        "confidence_level": confidence_level,
        "signals": signals,
        "actions": actions,
        "risks": risks,
        "evidence": evidence,
    }