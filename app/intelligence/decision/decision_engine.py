from __future__ import annotations

from typing import Any

import numpy as np


ENGINE_VERSION = "6.6.2"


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
# NORMALIZATION
# ============================================================

def clamp(value: float, low: float = 0.0, high: float = 1.0):
    return min(max(float(value), low), high)


def normalize_loss_rate(loss_rate: float) -> float:
    """
    Converts loss rate percentage into a bounded risk score.

    2% is treated as a strong observed loss-rate signal.
    """

    return clamp(loss_rate / 2.0)


def normalize_severity(average_loss: Any) -> float:
    """
    Converts average absolute loss into a bounded severity score.

    A loss magnitude of 100 or more saturates the score.
    """

    if average_loss is None:
        return 0.0

    try:
        value = abs(float(average_loss))
    except Exception:
        return 0.0

    return clamp(value / 100.0)


# ============================================================
# DECISION TYPE
# ============================================================

def classify_decision_type(
    loss_contribution: float,
    loss_rate: float,
    severity_score: float,
) -> str:

    if loss_contribution >= 0.50:
        return "LOSS_CONCENTRATION"

    if loss_rate >= 1.00:
        return "LOSS_RATE_RISK"

    if severity_score >= 0.50:
        return "LOSS_SEVERITY"

    return "INVESTIGATION"


# ============================================================
# COMPONENT SCORES
# ============================================================

def calculate_component_scores(
    loss_contribution: float,
    loss_rate: float,
    average_loss: Any,
    evidence_quality: float,
    sample_strength: float,
) -> dict[str, float]:

    concentration_score = clamp(
        loss_contribution
    )

    loss_rate_score = normalize_loss_rate(
        loss_rate
    )

    severity_score = normalize_severity(
        average_loss
    )

    evidence_score = clamp(
        evidence_quality
    )

    sample_score = clamp(
        sample_strength
    )

    return {
        "concentration_score": round(
            concentration_score,
            4,
        ),
        "loss_rate_score": round(
            loss_rate_score,
            4,
        ),
        "severity_score": round(
            severity_score,
            4,
        ),
        "evidence_score": round(
            evidence_score,
            4,
        ),
        "sample_strength": round(
            sample_score,
            4,
        ),
    }


# ============================================================
# PRIORITY
# ============================================================

def calculate_priority(
    decision_type: str,
    concentration_score: float,
    loss_rate_score: float,
    severity_score: float,
    evidence_score: float,
    sample_strength: float,
) -> float:

    # Different decision types emphasize different
    # business objectives.

    if decision_type == "LOSS_CONCENTRATION":

        score = (
            concentration_score * 0.55
            + loss_rate_score * 0.15
            + severity_score * 0.10
            + evidence_score * 0.10
            + sample_strength * 0.10
        )

    elif decision_type == "LOSS_RATE_RISK":

        score = (
            concentration_score * 0.20
            + loss_rate_score * 0.45
            + severity_score * 0.10
            + evidence_score * 0.15
            + sample_strength * 0.10
        )

    elif decision_type == "LOSS_SEVERITY":

        score = (
            concentration_score * 0.20
            + loss_rate_score * 0.15
            + severity_score * 0.40
            + evidence_score * 0.15
            + sample_strength * 0.10
        )

    else:

        score = (
            concentration_score * 0.30
            + loss_rate_score * 0.20
            + severity_score * 0.10
            + evidence_score * 0.25
            + sample_strength * 0.15
        )

    return round(
        clamp(score) * 100,
        2,
    )


def priority_label(score: float) -> str:

    if score >= 75:
        return "CRITICAL"

    if score >= 50:
        return "HIGH"

    if score >= 25:
        return "MEDIUM"

    return "LOW"


# ============================================================
# CONFIDENCE
# ============================================================

def calculate_confidence(
    evidence_quality: float,
    sample_strength: float,
    direct_evidence_strength: float,
) -> str:

    score = (
        evidence_quality * 0.30
        + sample_strength * 0.30
        + direct_evidence_strength * 0.40
    )

    if score >= 0.75:
        return "HIGH"

    if score >= 0.50:
        return "MEDIUM"

    return "LOW"


# ============================================================
# EVIDENCE
# ============================================================

def add_evidence(
    evidence: list[dict[str, Any]],
    evidence_type: str,
    signal: str,
    detail: str,
    strength: float,
    scope: str,
):

    evidence.append(
        {
            "type": evidence_type,
            "scope": scope,
            "signal": signal,
            "detail": detail,
            "strength": round(
                clamp(strength),
                4,
            ),
        }
    )


# ============================================================
# RCA EVIDENCE
# ============================================================

def build_rca_evidence(
    driver: dict[str, Any],
) -> list[dict[str, Any]]:

    evidence = []

    gross_loss = float(
        driver.get("gross_loss", 0)
        or 0
    )

    loss_rate = float(
        driver.get("loss_rate", 0)
        or 0
    )

    contribution = float(
        driver.get("loss_contribution", 0)
        or 0
    )

    dimension = driver.get(
        "dimension",
        "Unknown",
    )

    value = driver.get(
        "value",
        "Unknown",
    )

    if gross_loss <= 0:
        return evidence

    concentration_strength = clamp(
        contribution
    )

    rate_strength = normalize_loss_rate(
        loss_rate
    )

    strength = (
        concentration_strength * 0.60
        + rate_strength * 0.40
    )

    add_evidence(
        evidence=evidence,
        evidence_type="RCA",
        signal=f"{dimension}={value}",
        detail=(
            f"Observed gross loss "
            f"{safe_float(gross_loss)}; "
            f"loss rate "
            f"{safe_float(loss_rate)}%; "
            f"loss contribution "
            f"{safe_float(contribution * 100)}%."
        ),
        strength=strength,
        scope="DIRECT",
    )

    return evidence


# ============================================================
# GLOBAL CONTEXT
# ============================================================

def build_statistical_context(
    statistical_result: dict[str, Any] | None,
) -> list[dict[str, Any]]:

    evidence = []

    if not statistical_result:
        return evidence

    correlations = statistical_result.get(
        "target_correlations",
        [],
    )

    for item in correlations[:10]:

        feature = item.get("feature")

        if feature in {
            None,
            "Profit",
            "Profit_Margin",
            "Order_ID",
        }:
            continue

        correlation = item.get(
            "correlation"
        )

        if correlation is None:
            continue

        try:
            correlation = abs(
                float(correlation)
            )
        except Exception:
            continue

        if correlation < 0.20:
            continue

        add_evidence(
            evidence=evidence,
            evidence_type="STATISTICAL",
            signal=str(feature),
            detail=(
                f"Global association with "
                f"Profit has absolute "
                f"correlation "
                f"{safe_float(correlation)}."
            ),
            strength=clamp(
                correlation * 0.50
            ),
            scope="GLOBAL_CONTEXT",
        )

    return evidence


def build_predictive_context(
    predictive_result: dict[str, Any] | None,
) -> list[dict[str, Any]]:

    evidence = []

    if not predictive_result:
        return evidence

    features = predictive_result.get(
        "permutation_importance",
        [],
    )

    valid = []

    for item in features:

        feature = item.get("feature")

        importance = item.get(
            "importance",
            0,
        )

        if not feature:
            continue

        try:
            importance = float(
                importance or 0
            )
        except Exception:
            continue

        if importance > 0:
            valid.append(
                (
                    str(feature),
                    importance,
                )
            )

    if not valid:
        return evidence

    max_importance = max(
        value
        for _, value in valid
    )

    if max_importance <= 0:
        return evidence

    for feature, importance in valid[:10]:

        normalized = clamp(
            importance / max_importance
        )

        if normalized < 0.10:
            continue

        add_evidence(
            evidence=evidence,
            evidence_type="PREDICTIVE",
            signal=feature,
            detail=(
                f"Global predictive permutation "
                f"importance "
                f"{safe_float(importance)}."
            ),
            strength=normalized * 0.50,
            scope="GLOBAL_CONTEXT",
        )

    return evidence


def build_anomaly_context(
    anomaly_result: dict[str, Any] | None,
) -> list[dict[str, Any]]:

    evidence = []

    if not anomaly_result:
        return evidence

    anomalies = anomaly_result.get(
        "iqr",
        [],
    )

    for item in anomalies[:10]:

        feature = item.get("feature")

        percentage = item.get(
            "anomaly_percentage",
            0,
        )

        if not feature:
            continue

        try:
            percentage = float(
                percentage or 0
            )
        except Exception:
            continue

        if percentage < 5:
            continue

        strength = clamp(
            percentage / 20.0
        )

        add_evidence(
            evidence=evidence,
            evidence_type="ANOMALY",
            signal=str(feature),
            detail=(
                f"Global IQR anomaly rate "
                f"{safe_float(percentage)}%."
            ),
            strength=strength * 0.40,
            scope="GLOBAL_CONTEXT",
        )

    return evidence


# ============================================================
# EVIDENCE AGGREGATION
# ============================================================

def calculate_evidence_metrics(
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:

    if not evidence:

        return {
            "evidence_quality": 0.0,
            "direct_evidence_strength": 0.0,
            "direct_evidence_types": [],
            "contextual_evidence_types": [],
        }

    strengths = [
        float(
            item.get(
                "strength",
                0,
            )
        )
        for item in evidence
    ]

    direct = [
        item
        for item in evidence
        if item.get("scope") == "DIRECT"
    ]

    contextual = [
        item
        for item in evidence
        if item.get("scope")
        == "GLOBAL_CONTEXT"
    ]

    evidence_quality = (
        sum(strengths)
        / len(strengths)
    )

    direct_strength = (
        max(
            (
                float(
                    item.get(
                        "strength",
                        0,
                    )
                )
                for item in direct
            ),
            default=0.0,
        )
    )

    return {
        "evidence_quality": round(
            clamp(evidence_quality),
            4,
        ),

        "direct_evidence_strength": round(
            clamp(direct_strength),
            4,
        ),

        "direct_evidence_types": sorted(
            {
                item.get("type")
                for item in direct
                if item.get("type")
            }
        ),

        "contextual_evidence_types": sorted(
            {
                item.get("type")
                for item in contextual
                if item.get("type")
            }
        ),
    }


# ============================================================
# SAMPLE STRENGTH
# ============================================================

def calculate_sample_strength(
    driver: dict[str, Any],
) -> float:

    row_count = driver.get(
        "rows",
        driver.get(
            "count",
            0,
        ),
    )

    try:
        row_count = int(
            row_count or 0
        )
    except Exception:
        row_count = 0

    if row_count >= 1000:
        return 1.0

    if row_count >= 500:
        return 0.85

    if row_count >= 100:
        return 0.70

    if row_count >= 30:
        return 0.50

    if row_count >= 10:
        return 0.30

    return 0.15


# ============================================================
# ACTION
# ============================================================

def build_action(
    dimension: str,
    value: Any,
    decision_type: str,
) -> str:

    if decision_type == "LOSS_CONCENTRATION":

        return (
            f"Prioritize {dimension}={value} "
            f"as the main loss concentration. "
            f"Inspect the loss-making transactions "
            f"and identify controllable drivers "
            f"before changing business policy."
        )

    if decision_type == "LOSS_RATE_RISK":

        return (
            f"Investigate {dimension}={value} "
            f"as a high loss-rate segment. "
            f"Review pricing, discounting, product "
            f"mix, and transaction-level margin "
            f"patterns."
        )

    if decision_type == "LOSS_SEVERITY":

        return (
            f"Investigate {dimension}={value} "
            f"because individual loss events may "
            f"be relatively severe. Review the "
            f"largest negative-profit transactions."
        )

    return (
        f"Investigate {dimension}={value} "
        f"for recurring loss patterns, pricing, "
        f"discounting, product mix, and "
        f"transaction-level anomalies."
    )


# ============================================================
# DECISION GENERATION
# ============================================================

def generate_loss_decisions(
    rca_result: dict[str, Any],
    statistical_result: dict[str, Any] | None = None,
    predictive_result: dict[str, Any] | None = None,
    anomaly_result: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:

    decisions = []

    loss_drivers = rca_result.get(
        "loss_drivers",
        [],
    )

    statistical_context = (
        build_statistical_context(
            statistical_result
        )
    )

    predictive_context = (
        build_predictive_context(
            predictive_result
        )
    )

    anomaly_context = (
        build_anomaly_context(
            anomaly_result
        )
    )

    for driver in loss_drivers[:15]:

        dimension = driver.get(
            "dimension",
            "Unknown",
        )

        value = driver.get(
            "value",
            "Unknown",
        )

        gross_loss = float(
            driver.get(
                "gross_loss",
                0,
            )
            or 0
        )

        loss_rate = float(
            driver.get(
                "loss_rate",
                0,
            )
            or 0
        )

        contribution = float(
            driver.get(
                "loss_contribution",
                0,
            )
            or 0
        )

        average_loss = driver.get(
            "average_loss"
        )

        # ----------------------------------------------------
        # Decision type
        # ----------------------------------------------------

        severity_score = normalize_severity(
            average_loss
        )

        decision_type = classify_decision_type(
            contribution,
            loss_rate,
            severity_score,
        )

        # ----------------------------------------------------
        # Evidence
        # ----------------------------------------------------

        evidence = []

        evidence.extend(
            build_rca_evidence(
                driver
            )
        )

        evidence.extend(
            statistical_context
        )

        evidence.extend(
            predictive_context
        )

        evidence.extend(
            anomaly_context
        )

        evidence_metrics = (
            calculate_evidence_metrics(
                evidence
            )
        )

        evidence_quality = (
            evidence_metrics[
                "evidence_quality"
            ]
        )

        direct_evidence_strength = (
            evidence_metrics[
                "direct_evidence_strength"
            ]
        )

        sample_strength = (
            calculate_sample_strength(
                driver
            )
        )

        # ----------------------------------------------------
        # Component scores
        # ----------------------------------------------------

        component_scores = (
            calculate_component_scores(
                loss_contribution=contribution,
                loss_rate=loss_rate,
                average_loss=average_loss,
                evidence_quality=evidence_quality,
                sample_strength=sample_strength,
            )
        )

        # ----------------------------------------------------
        # Priority
        # ----------------------------------------------------

        priority = calculate_priority(
            decision_type=decision_type,
            concentration_score=component_scores[
                "concentration_score"
            ],
            loss_rate_score=component_scores[
                "loss_rate_score"
            ],
            severity_score=component_scores[
                "severity_score"
            ],
            evidence_score=component_scores[
                "evidence_score"
            ],
            sample_strength=component_scores[
                "sample_strength"
            ],
        )

        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        confidence = calculate_confidence(
            evidence_quality=evidence_quality,
            sample_strength=sample_strength,
            direct_evidence_strength=(
                direct_evidence_strength
            ),
        )

        # ----------------------------------------------------
        # Action
        # ----------------------------------------------------

        action = build_action(
            str(dimension),
            value,
            decision_type,
        )

        # ----------------------------------------------------
        # Decision object
        # ----------------------------------------------------

        decisions.append(
            {
                "decision_id": (
                    f"LOSS-{len(decisions) + 1:03d}"
                ),

                "type": decision_type,

                "decision_category": (
                    decision_type
                ),

                "priority_score": priority,

                "priority": priority_label(
                    priority
                ),

                "dimension": dimension,

                "value": value,

                "gross_loss": safe_float(
                    gross_loss
                ),

                "loss_rate": safe_float(
                    loss_rate
                ),

                "loss_contribution": safe_float(
                    contribution
                ),

                "average_loss": safe_float(
                    average_loss
                ),

                "concentration_score": safe_float(
                    component_scores[
                        "concentration_score"
                    ]
                ),

                "loss_rate_score": safe_float(
                    component_scores[
                        "loss_rate_score"
                    ]
                ),

                "severity_score": safe_float(
                    component_scores[
                        "severity_score"
                    ]
                ),

                "evidence_score": safe_float(
                    component_scores[
                        "evidence_score"
                    ]
                ),

                "sample_strength": safe_float(
                    component_scores[
                        "sample_strength"
                    ]
                ),

                "confidence": confidence,

                "evidence_count": len(
                    evidence
                ),

                "direct_evidence_types": (
                    evidence_metrics[
                        "direct_evidence_types"
                    ]
                ),

                "contextual_evidence_types": (
                    evidence_metrics[
                        "contextual_evidence_types"
                    ]
                ),

                "evidence": evidence,

                "recommended_action": action,

                "expected_objective": (
                    "Reduce avoidable loss while "
                    "preserving sales volume, "
                    "customer demand, and profitable "
                    "transactions."
                ),

                "risk": (
                    "This is an observed decision "
                    "priority, not proof of causality. "
                    "Validate proposed interventions "
                    "with causal analysis or controlled "
                    "experimentation before changing "
                    "business policy."
                ),
            }
        )

    decisions.sort(
        key=lambda item: item[
            "priority_score"
        ],
        reverse=True,
    )

    for index, decision in enumerate(
        decisions,
        start=1,
    ):
        decision["decision_id"] = (
            f"LOSS-{index:03d}"
        )

    return decisions


# ============================================================
# EXECUTIVE SUMMARY
# ============================================================

def generate_executive_summary(
    decisions: list[
        dict[str, Any]
    ],
    rca_result: dict[str, Any],
) -> dict[str, Any]:

    total_gross_loss = safe_float(
        rca_result.get(
            "total_gross_loss",
            0,
        )
    )

    if not decisions:

        return {
            "headline": (
                "No material loss-reduction "
                "decision was generated."
            ),

            "total_gross_loss": (
                total_gross_loss
            ),

            "top_priority": None,

            "recommended_focus": (
                "Continue monitoring the dataset "
                "for emerging loss patterns."
            ),

            "next_step": (
                "Collect additional evidence "
                "before making an operational "
                "decision."
            ),
        }

    top = decisions[0]

    headline = (
        f"Prioritize "
        f"{top['dimension']}="
        f"{top['value']} "
        f"({top['decision_category'].replace('_', ' ').lower()})."
    )

    contribution = float(
        top.get(
            "loss_contribution",
            0,
        )
        or 0
    )

    return {
        "headline": headline,

        "total_gross_loss": (
            total_gross_loss
        ),

        "top_priority": {
            "decision_id": top[
                "decision_id"
            ],

            "priority": top[
                "priority"
            ],

            "confidence": top[
                "confidence"
            ],

            "decision_category": top[
                "decision_category"
            ],

            "dimension": top[
                "dimension"
            ],

            "value": top[
                "value"
            ],

            "gross_loss": top[
                "gross_loss"
            ],

            "loss_rate": top[
                "loss_rate"
            ],

            "loss_contribution": top[
                "loss_contribution"
            ],
        },

        "recommended_focus": (
            f"This segment represents "
            f"{contribution * 100:.2f}% "
            f"of observed gross loss."
        ),

        "next_step": top[
            "recommended_action"
        ],
    }


# ============================================================
# PUBLIC API
# ============================================================

def run_decision_intelligence(
    rca_result: dict[str, Any],
    statistical_result: dict[str, Any] | None = None,
    predictive_result: dict[str, Any] | None = None,
    anomaly_result: dict[str, Any] | None = None,
) -> dict[str, Any]:

    if not rca_result.get(
        "available",
        False,
    ):

        return {
            "available": False,

            "engine_version": (
                ENGINE_VERSION
            ),

            "reason": (
                "RCA intelligence is unavailable."
            ),
        }

    decisions = (
        generate_loss_decisions(
            rca_result,
            statistical_result,
            predictive_result,
            anomaly_result,
        )
    )

    executive_summary = (
        generate_executive_summary(
            decisions,
            rca_result,
        )
    )

    return {
        "available": True,

        "engine_version": (
            ENGINE_VERSION
        ),

        "decision_count": len(
            decisions
        ),

        "decisions": decisions,

        "executive_summary": (
            executive_summary
        ),

        "decision_policy": {
            "priority": (
                "Prioritize decisions using "
                "loss concentration, loss rate, "
                "loss severity, evidence quality, "
                "and sample strength."
            ),

            "decision_types": (
                "LOSS_CONCENTRATION, "
                "LOSS_RATE_RISK, "
                "LOSS_SEVERITY, "
                "INVESTIGATION."
            ),

            "evidence": (
                "Direct evidence is segment-specific. "
                "Statistical, predictive, and anomaly "
                "signals are labeled GLOBAL_CONTEXT "
                "unless future engines establish "
                "segment-specific evidence."
            ),

            "confidence": (
                "Confidence reflects evidence quality, "
                "sample strength, and direct segment "
                "evidence. Global contextual signals "
                "do not automatically constitute "
                "independent segment confirmation."
            ),

            "causality": (
                "Associational evidence must not be "
                "interpreted as causal proof without "
                "causal analysis or controlled "
                "experimentation."
            ),
        },
    }