from __future__ import annotations

import math
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ENGINE_VERSION = "6.7.3"


# ============================================================
# NEXUS 6.7.3
# CAUSAL DAG + REFINED TIMING INTELLIGENCE
# ============================================================


PRE_TREATMENT_PATTERNS = {
    "region",
    "category",
    "product",
    "customer_segment",
    "segment",
    "customer_type",
    "sales_channel",
    "channel",
    "age",
    "gender",
    "location",
    "country",
    "state",
    "city",
    "tenure",
    "account_age",
}

POST_TREATMENT_PATTERNS = {
    "sales",
    "revenue",
    "units_sold",
    "conversion",
    "response",
    "profit",
    "cost",
    "discount_amount",
    "transaction_value",
}

TEMPORAL_PATTERNS = {
    "date",
    "order_date",
    "transaction_date",
    "purchase_date",
    "created_at",
    "timestamp",
    "time",
    "month",
    "year",
    "week",
    "quarter",
}

IDENTIFIER_PATTERNS = {
    "id",
    "identifier",
    "order_id",
    "customer_id",
    "transaction_id",
    "invoice_id",
    "product_id",
}

DERIVED_PATTERNS = {
    "margin",
    "profit_margin",
    "rate",
    "ratio",
    "percentage",
    "percent",
    "share",
}


# ------------------------------------------------------------
# BASIC UTILITIES
# ------------------------------------------------------------

def _normalize(value: Any) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if value is None:
            return default

        value = float(value)

        if not math.isfinite(value):
            return default

        return value
    except Exception:
        return default


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if math.isfinite(value) else None

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    return value


def _column_lookup(df: pd.DataFrame) -> Dict[str, str]:
    return {_normalize(c): c for c in df.columns}


def _exact_or_alias(
    df: pd.DataFrame,
    aliases: List[str],
) -> Optional[str]:
    lookup = _column_lookup(df)

    for alias in aliases:
        normalized = _normalize(alias)

        if normalized in lookup:
            return lookup[normalized]

    return None


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _is_categorical(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_categorical_dtype(series)
        or pd.api.types.is_bool_dtype(series)
    )


# ------------------------------------------------------------
# TOKEN-AWARE PATTERN MATCHING
# ------------------------------------------------------------

def _tokens(name: str) -> List[str]:
    normalized = _normalize(name)

    if not normalized:
        return []

    return normalized.split("_")


def _pattern_match(column: str, patterns: set[str]) -> Optional[str]:
    """
    Token-aware pattern matching.

    Exact field names are matched directly. Multi-token patterns may
    match their complete token sequence, but a single-token pattern
    must not match a compound field containing that token.

    Examples:
        Sales            -> matches "sales"
        Sales_Channel    -> does NOT match "sales"
        Transaction_Value -> matches "transaction_value"
    """
    normalized = _normalize(column)

    if not normalized:
        return None

    tokens = _tokens(normalized)

    # Exact normalized field match always has priority.
    if normalized in patterns:
        return normalized

    for pattern in patterns:
        pattern_normalized = _normalize(pattern)

        if not pattern_normalized:
            continue

        pattern_tokens = _tokens(pattern_normalized)

        # A single-token pattern must match the whole field,
        # not merely one token inside a compound field.
        if len(pattern_tokens) == 1:
            continue

        # Multi-token patterns must appear as a complete contiguous
        # token sequence.
        if len(pattern_tokens) <= len(tokens):
            for index in range(len(tokens) - len(pattern_tokens) + 1):
                if tokens[index:index + len(pattern_tokens)] == pattern_tokens:
                    return pattern

    return None


# ------------------------------------------------------------
# VARIABLE ROLE INTELLIGENCE
# ------------------------------------------------------------

def classify_variable(
    df: pd.DataFrame,
    column: str,
    treatment: Optional[str] = None,
    outcome: Optional[str] = None,
) -> Dict[str, Any]:

    normalized = _normalize(column)

    if treatment and column == treatment:
        return {
            "column": column,
            "role": "TREATMENT",
            "action": "USE_AS_TREATMENT",
            "timing": "treatment",
            "risk": "LOW",
            "reason": "Selected causal treatment.",
        }

    if outcome and column == outcome:
        return {
            "column": column,
            "role": "OUTCOME",
            "action": "USE_AS_OUTCOME",
            "timing": "outcome",
            "risk": "LOW",
            "reason": "Selected causal outcome.",
        }

    identifier_match = _pattern_match(column, IDENTIFIER_PATTERNS)

    if identifier_match:
        return {
            "column": column,
            "role": "IDENTIFIER",
            "action": "EXCLUDE",
            "timing": "identifier",
            "risk": "HIGH",
            "reason": f"Identifier-like variable matched '{identifier_match}'.",
        }

    derived_match = _pattern_match(column, DERIVED_PATTERNS)

    if derived_match:
        return {
            "column": column,
            "role": "DERIVED_LEAKAGE",
            "action": "EXCLUDE",
            "timing": "derived",
            "risk": "HIGH",
            "reason": f"Derived/rate-like variable matched '{derived_match}'.",
        }

    temporal_match = _pattern_match(column, TEMPORAL_PATTERNS)

    if temporal_match:
        return {
            "column": column,
            "role": "TIME_CONTEXT",
            "action": "REVIEW",
            "timing": "temporal_context",
            "risk": "LOW",
            "reason": (
                "Temporal variable. It may be useful for adjustment or "
                "stratification, but causal timing must be interpreted "
                "relative to the treatment event."
            ),
        }

    post_match = _pattern_match(column, POST_TREATMENT_PATTERNS)

    if post_match:
        return {
            "column": column,
            "role": "POTENTIAL_POST_TREATMENT",
            "action": "REVIEW_BEFORE_ADJUSTMENT",
            "timing": "potentially_downstream",
            "risk": "HIGH",
            "reason": (
                f"Variable matched downstream pattern '{post_match}'. "
                "Adjusting for it may introduce post-treatment bias."
            ),
        }

    pre_match = _pattern_match(column, PRE_TREATMENT_PATTERNS)

    if pre_match:
        return {
            "column": column,
            "role": "PRE_TREATMENT_CANDIDATE",
            "action": "CANDIDATE_CONFOUNDER",
            "timing": "pre_treatment_candidate",
            "risk": "LOW",
            "reason": (
                f"Variable matched plausible pre-treatment pattern "
                f"'{pre_match}'."
            ),
        }

    return {
        "column": column,
        "role": "UNKNOWN_TIMING",
        "action": "REVIEW",
        "timing": "unknown",
        "risk": "MEDIUM",
        "reason": (
            "Temporal ordering relative to treatment is unknown. "
            "Do not automatically use as a confounder."
        ),
    }


# ------------------------------------------------------------
# AUTOMATIC TARGET DETECTION
# ------------------------------------------------------------

def detect_treatment(
    df: pd.DataFrame,
    treatment: Optional[str] = None,
) -> Optional[str]:

    if treatment and treatment in df.columns:
        return treatment

    aliases = [
        "discount",
        "treatment",
        "price_change",
        "price",
        "intervention",
        "exposure",
    ]

    return _exact_or_alias(df, aliases)


def detect_outcome(
    df: pd.DataFrame,
    outcome: Optional[str] = None,
) -> Optional[str]:

    if outcome and outcome in df.columns:
        return outcome

    aliases = [
        "profit",
        "revenue",
        "sales",
        "outcome",
        "target",
        "response",
    ]

    return _exact_or_alias(df, aliases)


# ------------------------------------------------------------
# TREATMENT CHARACTERIZATION
# ------------------------------------------------------------

def characterize_treatment(
    series: pd.Series,
) -> Dict[str, Any]:

    clean = series.dropna()

    unique_count = int(clean.nunique())

    if _is_numeric(series):

        values = pd.to_numeric(clean, errors="coerce").dropna()

        minimum = _safe_float(values.min())
        maximum = _safe_float(values.max())

        q01 = _safe_float(values.quantile(0.01))
        q99 = _safe_float(values.quantile(0.99))

        return {
            "type": "continuous",
            "unique_values": unique_count,
            "minimum": minimum,
            "maximum": maximum,
            "q01": q01,
            "q99": q99,
            "mean": _safe_float(values.mean()),
            "std": _safe_float(values.std()),
        }

    counts = clean.astype(str).value_counts()

    return {
        "type": "categorical",
        "unique_values": unique_count,
        "levels": [str(x) for x in counts.index[:30]],
        "top_level": str(counts.index[0]) if len(counts) else None,
        "top_count": int(counts.iloc[0]) if len(counts) else 0,
    }


# ------------------------------------------------------------
# ASSOCIATION
# ------------------------------------------------------------

def calculate_association(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
) -> Dict[str, Any]:

    if not _is_numeric(df[treatment]) or not _is_numeric(df[outcome]):
        return {
            "available": False,
            "reason": "Pearson association requires numeric treatment and outcome.",
        }

    pair = df[[treatment, outcome]].copy()
    pair = pair.apply(pd.to_numeric, errors="coerce").dropna()

    if len(pair) < 3:
        return {
            "available": False,
            "reason": "Insufficient paired observations.",
        }

    correlation = pair[treatment].corr(pair[outcome])

    return {
        "available": True,
        "method": "Pearson",
        "correlation": _safe_float(correlation),
        "sample_size": int(len(pair)),
        "interpretation": (
            "negative"
            if correlation < -0.1
            else "positive"
            if correlation > 0.1
            else "weak_or_near_zero"
        ),
        "evidence_level": "ASSOCIATIONAL",
        "causal_warning": (
            "Association does not establish causation."
        ),
    }


# ------------------------------------------------------------
# POSITIVITY / OVERLAP
# ------------------------------------------------------------

def assess_positivity(
    series: pd.Series,
) -> Dict[str, Any]:

    clean = pd.to_numeric(series, errors="coerce").dropna()

    if len(clean) < 10:
        return {
            "status": "WEAK",
            "score": 25.0,
            "sample_size": int(len(clean)),
            "reason": "Too few observations for reliable overlap assessment.",
        }

    unique = int(clean.nunique())

    if unique < 2:
        return {
            "status": "POOR",
            "score": 0.0,
            "sample_size": int(len(clean)),
            "unique_values": unique,
            "reason": "Treatment has insufficient variation.",
        }

    q01 = float(clean.quantile(0.01))
    q99 = float(clean.quantile(0.99))

    interior = ((clean >= q01) & (clean <= q99)).mean()

    score = min(
        100.0,
        max(
            0.0,
            70.0 * float(interior)
            + min(30.0, unique * 3.0),
        ),
    )

    if score >= 75:
        status = "GOOD"
    elif score >= 50:
        status = "MODERATE"
    else:
        status = "POOR"

    return {
        "status": status,
        "score": round(score, 2),
        "sample_size": int(len(clean)),
        "unique_values": unique,
        "q01": q01,
        "q99": q99,
        "minimum": float(clean.min()),
        "maximum": float(clean.max()),
        "reason": (
            "Treatment variation and empirical overlap appear adequate."
            if status == "GOOD"
            else "Treatment overlap should be reviewed."
        ),
    }


# ------------------------------------------------------------
# DAG CONSTRUCTION
# ------------------------------------------------------------

def build_causal_dag(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    variable_roles: Dict[str, Dict[str, Any]],
    confounders: List[str],
) -> Dict[str, Any]:

    nodes = []

    for column in df.columns:
        role = variable_roles.get(column, {}).get("role", "UNKNOWN_TIMING")

        nodes.append(
            {
                "name": column,
                "role": role,
            }
        )

    edges: List[Dict[str, str]] = []

    # Plausible pre-treatment causes -> treatment
    for confounder in confounders:
        if confounder in df.columns:
            edges.append(
                {
                    "from": confounder,
                    "to": treatment,
                    "relationship": "pre_treatment_to_treatment",
                }
            )

    # Treatment -> outcome
    edges.append(
        {
            "from": treatment,
            "to": outcome,
            "relationship": "treatment_to_outcome",
        }
    )

    # Treatment -> potential downstream variables
    for column, role_info in variable_roles.items():

        if column in {treatment, outcome}:
            continue

        if role_info.get("role") == "POTENTIAL_POST_TREATMENT":
            edges.append(
                {
                    "from": treatment,
                    "to": column,
                    "relationship": "potential_downstream",
                }
            )

            if _normalize(column) in {
                "sales",
                "revenue",
                "transaction_value",
            }:
                edges.append(
                    {
                        "from": column,
                        "to": outcome,
                        "relationship": "downstream_to_outcome",
                    }
                )

    return {
        "nodes": nodes,
        "edges": edges,
        "adjustment_set": list(confounders),
        "dag_type": "heuristic_causal_dag",
        "causal_warning": (
            "This DAG is an automatically generated hypothesis. "
            "It must be reviewed against real business process knowledge."
        ),
    }


# ------------------------------------------------------------
# CONFOUNDER SELECTION
# ------------------------------------------------------------

def select_confounders(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:

    roles: Dict[str, Dict[str, Any]] = {}

    for column in df.columns:
        # Internal NEXUS ingestion metadata is provenance only.
        # Do not classify it as a causal variable, confounder,
        # timing variable, or DAG node.
        if str(column).startswith("__nexus_"):
            continue

        roles[column] = classify_variable(
            df,
            column,
            treatment=treatment,
            outcome=outcome,
        )

    candidates = []

    for column, info in roles.items():

        if column in {treatment, outcome}:
            continue

        if info["role"] == "PRE_TREATMENT_CANDIDATE":
            candidates.append(column)

    # If no explicit business-pattern candidate exists,
    # do not blindly adjust for every feature.
    if not candidates:
        numeric_candidates = []

        for column in df.columns:

            if column in {treatment, outcome}:
                continue

            info = roles[column]

            if (
                _is_numeric(df[column])
                and info["role"] == "UNKNOWN_TIMING"
            ):
                numeric_candidates.append(column)

        # Unknown timing variables are intentionally NOT
        # automatically added to the causal adjustment set.
        candidates = []

    return candidates, roles


# ------------------------------------------------------------
# CONFOUNDER DIAGNOSTICS
# ------------------------------------------------------------

def confounder_diagnostics(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
) -> Dict[str, Any]:

    diagnostics = []

    for column in confounders:

        missing_rate = float(df[column].isna().mean())

        unique = int(df[column].nunique(dropna=True))

        if missing_rate <= 0.05 and unique >= 2:
            quality = "GOOD"
        elif missing_rate <= 0.20 and unique >= 2:
            quality = "MODERATE"
        else:
            quality = "WEAK"

        diagnostics.append(
            {
                "variable": column,
                "missing_rate": round(missing_rate, 4),
                "unique_values": unique,
                "quality": quality,
            }
        )

    if not diagnostics:
        return {
            "status": "NONE_SELECTED",
            "score": 40.0,
            "variables": [],
            "coverage": 0.0,
        }

    good = sum(
        1 for x in diagnostics
        if x["quality"] == "GOOD"
    )

    score = 100.0 * good / len(diagnostics)

    if score >= 80:
        status = "GOOD"
    elif score >= 50:
        status = "MODERATE"
    else:
        status = "WEAK"

    return {
        "status": status,
        "score": round(score, 2),
        "variables": diagnostics,
        "coverage": round(score, 2),
    }


# ------------------------------------------------------------
# DOWHY
# ------------------------------------------------------------

def run_dowhy(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
) -> Dict[str, Any]:

    try:
        from dowhy import CausalModel

        columns = [treatment, outcome] + confounders

        data = df[columns].copy()

        # Encode categorical variables.
        for column in data.columns:
            if not _is_numeric(data[column]):
                data[column] = (
                    data[column]
                    .astype("category")
                    .cat.codes
                )

        data = data.replace([np.inf, -np.inf], np.nan).dropna()

        if len(data) < 30:
            return {
                "available": False,
                "supported": False,
                "error": "Insufficient complete observations.",
            }

        model = CausalModel(
            data=data,
            treatment=treatment,
            outcome=outcome,
            common_causes=confounders if confounders else None,
        )

        identified_estimand = model.identify_effect(
            proceed_when_unidentifiable=True
        )

        estimate = model.estimate_effect(
            identified_estimand,
            method_name="backdoor.linear_regression",
            confidence_intervals=True,
        )

        value = _safe_float(
            getattr(estimate, "value", None)
        )

        confidence_interval = None

        try:
            ci = estimate.get_confidence_intervals()

            if ci is not None:
                arr = np.asarray(ci).reshape(-1)

                if len(arr) >= 2:
                    confidence_interval = [
                        _safe_float(arr[0]),
                        _safe_float(arr[1]),
                    ]
        except Exception:
            pass

        return {
            "available": True,
            "supported": value is not None,
            "method": "DoWhy backdoor linear regression",
            "estimate": value,
            "confidence_interval": confidence_interval,
            "sample_size": int(len(data)),
            "identified": True,
            "evidence_level": "ESTIMATED_CAUSAL_EFFECT",
        }

    except Exception as exc:

        return {
            "available": False,
            "supported": False,
            "error": str(exc),
        }


# ------------------------------------------------------------
# REFUTATION
# ------------------------------------------------------------

def _relative_change(
    original: Optional[float],
    new: Optional[float],
) -> Optional[float]:

    if original is None or new is None:
        return None

    denominator = max(abs(original), 1e-12)

    return abs(new - original) / denominator


def run_refutations(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
    dowhy_result: Dict[str, Any],
) -> Dict[str, Any]:

    if not dowhy_result.get("available"):
        return {
            "available": False,
            "overall": "UNDETERMINED",
            "score": 0.0,
            "tests": [],
        }

    try:
        from dowhy import CausalModel

        columns = [treatment, outcome] + confounders

        data = df[columns].copy()

        for column in data.columns:
            if not _is_numeric(data[column]):
                data[column] = (
                    data[column]
                    .astype("category")
                    .cat.codes
                )

        data = data.replace([np.inf, -np.inf], np.nan).dropna()

        if len(data) < 50:
            return {
                "available": False,
                "overall": "UNDETERMINED",
                "score": 0.0,
                "tests": [],
                "reason": "Insufficient data for refutation.",
            }

        model = CausalModel(
            data=data,
            treatment=treatment,
            outcome=outcome,
            common_causes=confounders if confounders else None,
        )

        estimand = model.identify_effect(
            proceed_when_unidentifiable=True
        )

        estimate = model.estimate_effect(
            estimand,
            method_name="backdoor.linear_regression",
        )

        original = _safe_float(
            getattr(estimate, "value", None)
        )

        tests = []

        # ----------------------------------------------------
        # RANDOM COMMON CAUSE
        # ----------------------------------------------------
        try:
            result = model.refute_estimate(
                estimand,
                estimate,
                method_name="random_common_cause",
            )

            new_effect = _safe_float(
                getattr(result, "new_effect", None)
            )

            change = _relative_change(original, new_effect)

            passed = (
                change is not None
                and change <= 0.10
            )

            tests.append(
                {
                    "name": "random_common_cause",
                    "status": "PASS" if passed else "FAIL",
                    "original_effect": original,
                    "new_effect": new_effect,
                    "relative_change": change,
                }
            )

        except Exception as exc:

            tests.append(
                {
                    "name": "random_common_cause",
                    "status": "UNDETERMINED",
                    "error": str(exc),
                }
            )

        # ----------------------------------------------------
        # PLACEBO TREATMENT
        # ----------------------------------------------------
        try:
            result = model.refute_estimate(
                estimand,
                estimate,
                method_name="placebo_treatment_refuter",
            )

            new_effect = _safe_float(
                getattr(result, "new_effect", None)
            )

            change = _relative_change(original, new_effect)

            # A placebo effect should be close to zero.
            placebo_pass = (
                new_effect is not None
                and abs(new_effect)
                <= max(
                    abs(original) * 0.10,
                    1e-6,
                )
            )

            tests.append(
                {
                    "name": "placebo_treatment",
                    "status": "PASS" if placebo_pass else "FAIL",
                    "original_effect": original,
                    "new_effect": new_effect,
                    "relative_change": change,
                }
            )

        except Exception as exc:

            tests.append(
                {
                    "name": "placebo_treatment",
                    "status": "UNDETERMINED",
                    "error": str(exc),
                }
            )

        # ----------------------------------------------------
        # DATA SUBSET
        # ----------------------------------------------------
        try:
            result = model.refute_estimate(
                estimand,
                estimate,
                method_name="data_subset_refuter",
            )

            new_effect = _safe_float(
                getattr(result, "new_effect", None)
            )

            change = _relative_change(original, new_effect)

            passed = (
                change is not None
                and change <= 0.15
            )

            tests.append(
                {
                    "name": "data_subset",
                    "status": "PASS" if passed else "FAIL",
                    "original_effect": original,
                    "new_effect": new_effect,
                    "relative_change": change,
                }
            )

        except Exception as exc:

            tests.append(
                {
                    "name": "data_subset",
                    "status": "UNDETERMINED",
                    "error": str(exc),
                }
            )

        passed_count = sum(
            1 for x in tests
            if x["status"] == "PASS"
        )

        failed_count = sum(
            1 for x in tests
            if x["status"] == "FAIL"
        )

        determined_count = passed_count + failed_count

        if determined_count == 0:
            overall = "UNDETERMINED"
            score = 0.0
        else:
            score = (
                100.0
                * passed_count
                / determined_count
            )

            if failed_count == 0:
                overall = "PASS"
            elif passed_count > 0:
                overall = "PARTIAL"
            else:
                overall = "FAIL"

        return {
            "available": True,
            "overall": overall,
            "score": round(score, 2),
            "passed": passed_count,
            "failed": failed_count,
            "undetermined": len(tests) - determined_count,
            "tests": tests,
        }

    except Exception as exc:

        return {
            "available": False,
            "overall": "UNDETERMINED",
            "score": 0.0,
            "tests": [],
            "error": str(exc),
        }


# ------------------------------------------------------------
# ECONML
# ------------------------------------------------------------

def run_econml(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    confounders: List[str],
) -> Dict[str, Any]:

    try:
        from econml.dml import CausalForestDML
        from sklearn.preprocessing import OrdinalEncoder

        columns = [treatment, outcome] + confounders

        data = df[columns].copy()

        y = pd.to_numeric(
            data[outcome],
            errors="coerce",
        )

        t = pd.to_numeric(
            data[treatment],
            errors="coerce",
        )

        x_columns = []

        for column in confounders:

            if column not in data.columns:
                continue

            x_columns.append(column)

        x = data[x_columns].copy()

        for column in x.columns:

            if not _is_numeric(x[column]):

                x[column] = (
                    x[column]
                    .astype("category")
                    .cat.codes
                )

            else:

                x[column] = pd.to_numeric(
                    x[column],
                    errors="coerce",
                )

        clean = pd.concat(
            [
                y.rename("__y"),
                t.rename("__t"),
                x,
            ],
            axis=1,
        )

        clean = clean.replace(
            [np.inf, -np.inf],
            np.nan,
        ).dropna()

        if len(clean) < 100:
            return {
                "available": False,
                "supported": False,
                "reason": "Insufficient observations.",
            }

        y_clean = clean["__y"].to_numpy()
        t_clean = clean["__t"].to_numpy()

        x_clean = clean[
            [c for c in clean.columns if c not in {"__y", "__t"}]
        ].to_numpy()

        if x_clean.shape[1] == 0:
            x_clean = np.zeros(
                (len(clean), 1)
            )

        model = CausalForestDML(
            n_estimators=100,
            min_samples_leaf=20,
            max_depth=8,
            random_state=42,
            discrete_treatment=False,
        )

        model.fit(
            y_clean,
            t_clean,
            X=x_clean,
        )

        effects = np.asarray(
            model.effect(x_clean)
        ).reshape(-1)

        effects = effects[
            np.isfinite(effects)
        ]

        if len(effects) == 0:
            return {
                "available": False,
                "supported": False,
                "reason": "No finite treatment effects produced.",
            }

        return {
            "available": True,
            "supported": True,
            "method": "EconML CausalForestDML",
            "mean_effect": _safe_float(np.mean(effects)),
            "median_effect": _safe_float(np.median(effects)),
            "std_effect": _safe_float(np.std(effects)),
            "positive_fraction": _safe_float(
                np.mean(effects > 0)
            ),
            "negative_fraction": _safe_float(
                np.mean(effects < 0)
            ),
            "sample_size": int(len(effects)),
            "evidence_level": "HETEROGENEOUS_EFFECT_ESTIMATE",
        }

    except Exception as exc:

        return {
            "available": False,
            "supported": False,
            "error": str(exc),
        }


# ------------------------------------------------------------
# TIMING REVIEW
# ------------------------------------------------------------

def build_timing_review(
    variable_roles: Dict[str, Dict[str, Any]],
    treatment: str,
    outcome: str,
) -> Dict[str, Any]:

    review = []

    for column, info in variable_roles.items():

        if column in {treatment, outcome}:
            continue

        role = info.get("role")

        if role in {
            "POTENTIAL_POST_TREATMENT",
            "UNKNOWN_TIMING",
        }:
            review.append(
                {
                    "variable": column,
                    "role": role,
                    "action": info.get("action"),
                    "risk": info.get("risk"),
                    "reason": info.get("reason"),
                }
            )

        elif role == "TIME_CONTEXT":
            review.append(
                {
                    "variable": column,
                    "role": role,
                    "action": "REVIEW",
                    "risk": "LOW",
                    "reason": info.get("reason"),
                }
            )

    high_risk = sum(
        1 for item in review
        if item["risk"] == "HIGH"
    )

    medium_risk = sum(
        1 for item in review
        if item["risk"] == "MEDIUM"
    )

    return {
        "required": len(review) > 0,
        "review_count": len(review),
        "high_risk_count": high_risk,
        "medium_risk_count": medium_risk,
        "variables": review,
        "status": (
            "REVIEW_REQUIRED"
            if review
            else "CLEAR"
        ),
    }


# ------------------------------------------------------------
# RELIABILITY
# ------------------------------------------------------------

def calculate_reliability(
    sample_strength: float,
    positivity_score: float,
    refutation_score: float,
    dowhy_available: bool,
    econml_available: bool,
    confounder_score: float,
    timing_review_count: int,
    timing_high_risk_count: int,
) -> Dict[str, Any]:

    timing_penalty = (
        min(20.0, timing_review_count * 3.0)
        + min(15.0, timing_high_risk_count * 7.5)
    )

    components = {
        "sample": sample_strength,
        "positivity": positivity_score,
        "refutation": refutation_score,
        "dowhy": 100.0 if dowhy_available else 0.0,
        "econml": 100.0 if econml_available else 0.0,
        "confounder_coverage": confounder_score,
    }

    base = float(np.mean(list(components.values())))

    score = max(
        0.0,
        min(
            100.0,
            base - timing_penalty,
        ),
    )

    if score >= 85:
        level = "HIGH"
    elif score >= 65:
        level = "MEDIUM"
    else:
        level = "LOW"

    return {
        "score": round(score, 2),
        "level": level,
        "components": {
            k: round(float(v), 2)
            for k, v in components.items()
        },
        "timing_penalty": round(
            timing_penalty,
            2,
        ),
    }


# ------------------------------------------------------------
# MAIN ENGINE
# ------------------------------------------------------------

def run_causal_intelligence(
    df: pd.DataFrame,
    treatment: Optional[str] = None,
    outcome: Optional[str] = None,
) -> Dict[str, Any]:

    if df is None or df.empty:
        return {
            "engine": "causal_intelligence",
            "engine_version": ENGINE_VERSION,
            "supported": False,
            "error": "Dataset is empty.",
        }

    treatment = detect_treatment(
        df,
        treatment,
    )

    outcome = detect_outcome(
        df,
        outcome,
    )

    if treatment is None:
        return {
            "engine": "causal_intelligence",
            "engine_version": ENGINE_VERSION,
            "supported": False,
            "error": "Could not automatically detect treatment.",
        }

    if outcome is None:
        return {
            "engine": "causal_intelligence",
            "engine_version": ENGINE_VERSION,
            "supported": False,
            "error": "Could not automatically detect outcome.",
        }

    if treatment == outcome:
        return {
            "engine": "causal_intelligence",
            "engine_version": ENGINE_VERSION,
            "supported": False,
            "error": "Treatment and outcome cannot be identical.",
        }

    confounders, variable_roles = select_confounders(
        df,
        treatment,
        outcome,
    )

    treatment_info = characterize_treatment(
        df[treatment]
    )

    association = calculate_association(
        df,
        treatment,
        outcome,
    )

    positivity = assess_positivity(
        df[treatment]
    )

    confounder_info = confounder_diagnostics(
        df,
        treatment,
        outcome,
        confounders,
    )

    dag = build_causal_dag(
        df,
        treatment,
        outcome,
        variable_roles,
        confounders,
    )

    timing_review = build_timing_review(
        variable_roles,
        treatment,
        outcome,
    )

    sample_size = len(df)

    if sample_size >= 5000:
        sample_strength = 100.0
    elif sample_size >= 1000:
        sample_strength = 85.0
    elif sample_size >= 500:
        sample_strength = 70.0
    elif sample_size >= 100:
        sample_strength = 55.0
    else:
        sample_strength = 30.0

    dowhy_result = run_dowhy(
        df,
        treatment,
        outcome,
        confounders,
    )

    refutation = run_refutations(
        df,
        treatment,
        outcome,
        confounders,
        dowhy_result,
    )

    econml_result = run_econml(
        df,
        treatment,
        outcome,
        confounders,
    )

    reliability = calculate_reliability(
        sample_strength=sample_strength,
        positivity_score=float(
            positivity.get("score", 0.0)
        ),
        refutation_score=float(
            refutation.get("score", 0.0)
        ),
        dowhy_available=bool(
            dowhy_result.get("supported")
        ),
        econml_available=bool(
            econml_result.get("supported")
        ),
        confounder_score=float(
            confounder_info.get("score", 0.0)
        ),
        timing_review_count=int(
            timing_review.get("review_count", 0)
        ),
        timing_high_risk_count=int(
            timing_review.get("high_risk_count", 0)
        ),
    )

    # --------------------------------------------------------
    # STRICT CAUSAL SUPPORT
    # --------------------------------------------------------

    refutation_passed = (
        refutation.get("overall") == "PASS"
    )

    timing_clear = (
        timing_review.get("high_risk_count", 0) == 0
        and timing_review.get("status") == "CLEAR"
    )

    positivity_good = (
        positivity.get("status")
        in {"GOOD", "MODERATE"}
    )

    causal_supported = bool(
        dowhy_result.get("supported")
        and reliability["score"] >= 70
        and refutation_passed
        and positivity_good
        and timing_clear
        and confounder_info.get("status")
        in {"GOOD", "MODERATE"}
    )

    # --------------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------------

    if causal_supported and reliability["score"] >= 85:
        confidence = "HIGH"
    elif reliability["score"] >= 65:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    # --------------------------------------------------------
    # WARNINGS
    # --------------------------------------------------------

    warnings_list = []

    if refutation.get("overall") in {
        "FAIL",
        "PARTIAL",
    }:
        warnings_list.append(
            "One or more causal refutation tests did not fully pass."
        )

    if timing_review.get("required"):
        warnings_list.append(
            "Causal timing review is required before interpreting the DAG as a confirmed causal structure."
        )

    if timing_review.get("high_risk_count", 0) > 0:
        warnings_list.append(
            "Potential post-treatment variables must not automatically be used as adjustment variables."
        )

    if not causal_supported:
        warnings_list.append(
            "Validated causal support has not been established."
        )

    warnings_list.append(
        "Automatically generated DAGs are hypotheses and require business/process validation."
    )

    # --------------------------------------------------------
    # EVIDENCE
    # --------------------------------------------------------

    evidence = {
        "association": {
            "level": "ASSOCIATIONAL",
            "supported": bool(
                association.get("available")
            ),
        },
        "estimated_effect": {
            "level": "ESTIMATED_CAUSAL_EFFECT",
            "supported": bool(
                dowhy_result.get("supported")
            ),
        },
        "validated_causal_evidence": {
            "level": (
                "SUPPORTED"
                if causal_supported
                else "NOT_SUPPORTED"
            ),
            "supported": causal_supported,
        },
    }

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    result = {
        "engine": "causal_intelligence",
        "engine_version": ENGINE_VERSION,
        "supported": True,

        "treatment": treatment,
        "outcome": outcome,

        "sample": {
            "rows": int(len(df)),
            "strength_score": round(
                sample_strength,
                2,
            ),
            "strength": (
                "STRONG"
                if sample_strength >= 85
                else "MODERATE"
                if sample_strength >= 55
                else "WEAK"
            ),
        },

        "treatment_characterization": treatment_info,

        "variable_roles": variable_roles,

        "confounders": {
            "selected": confounders,
            "diagnostics": confounder_info,
        },

        "timing_review": timing_review,

        "causal_dag": dag,

        "positivity": positivity,

        "association": association,

        "dowhy": dowhy_result,

        "refutation": refutation,

        "econml": econml_result,

        "causal_reliability": reliability,

        "causal_supported": causal_supported,

        "confidence": confidence,

        "evidence": evidence,

        "interpretation": {
            "association": (
                "The treatment and outcome may be statistically associated, "
                "but association alone is not causal evidence."
            ),
            "estimated_effect": (
                "DoWhy provides an estimated effect under the specified "
                "causal assumptions and adjustment set."
            ),
            "validated_effect": (
                "The effect is treated as validated causal evidence only "
                "when strict DAG, positivity, refutation, timing, and "
                "estimation requirements are satisfied."
            ),
        },

        "warnings": warnings_list,

        "safety_note": (
            "NEXUS does not equate correlation with causation. "
            "Automatically selected causal structures are hypotheses, "
            "not proof of real-world causal mechanisms."
        ),
    }

    return _json_safe(result)


# ------------------------------------------------------------
# COMPATIBILITY ALIAS
# ------------------------------------------------------------

def run_causal_analysis(
    df: pd.DataFrame,
    treatment: Optional[str] = None,
    outcome: Optional[str] = None,
) -> Dict[str, Any]:

    return run_causal_intelligence(
        df,
        treatment=treatment,
        outcome=outcome,
    )


__all__ = [
    "ENGINE_VERSION",
    "run_causal_intelligence",
    "run_causal_analysis",
]