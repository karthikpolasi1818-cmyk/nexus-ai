"""
NEXUS AI — Predictive Intelligence Engine
Version: 6.9.2

Optimized predictive analytics engine.

Goals:
- Fast execution on large datasets
- Leakage-aware target detection
- Regression and classification
- Ridge + RandomForest + ExtraTrees + optional XGBoost
- Reduced cross-validation cost
- Limited permutation importance
- Sampled SHAP explainability
- JSON-safe results
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import (
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

logger = logging.getLogger(__name__)

ENGINE_NAME = "predictive_intelligence"
ENGINE_VERSION = "6.9.2"


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

MAX_TRAIN_ROWS = 12000
MAX_CV_ROWS = 6000

CV_FOLDS = 3

RF_TREES = 100
ET_TREES = 100
XGB_TREES = 150

PERMUTATION_REPEATS = 3
PERMUTATION_SAMPLE_ROWS = 1500

SHAP_SAMPLE_SIZE = 200

MAX_CATEGORICAL_LEVELS = 50
MAX_FEATURES_FOR_MODELING = 60


# ============================================================
# BASIC HELPERS
# ============================================================

def _safe_float(value: Any) -> float | None:
    try:
        value = float(value)

        if not np.isfinite(value):
            return None

        return value

    except Exception:
        return None


def _json_safe(value: Any) -> Any:

    if value is None:
        return None

    if isinstance(value, dict):
        return {
            str(k): _json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _json_safe(v)
            for v in value
        ]

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, float):
        return (
            value
            if np.isfinite(value)
            else None
        )

    return value


def _is_identifier(column: str) -> bool:

    name = str(column).strip().lower()

    identifier_tokens = [
        "id",
        "identifier",
        "uuid",
        "guid",
        "order_id",
        "customer_id",
        "transaction_id",
        "invoice_id",
        "employee_id",
        "product_id",
    ]

    if name in identifier_tokens:
        return True

    if name.endswith("_id"):
        return True

    return False


def _is_derived_metric(column: str) -> bool:

    name = str(column).strip().lower()

    patterns = [
        "margin",
        "ratio",
        "percentage",
        "percent",
        "pct",
        "rate",
        "share",
        "growth",
        "change",
    ]

    return any(
        token in name
        for token in patterns
    )


def _is_date_column(series: pd.Series) -> bool:

    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    if not (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):
        return False

    sample = series.dropna().head(100)

    if sample.empty:
        return False

    try:
        parsed = pd.to_datetime(
            sample,
            format="mixed",
            errors="coerce",
        )

        ratio = parsed.notna().mean()

        return ratio >= 0.8

    except Exception:
        return False


# ============================================================
# TARGET DETECTION
# ============================================================

def _target_score(
    df: pd.DataFrame,
    column: str,
) -> float:

    if column not in df.columns:
        return -999

    # Internal ingestion metadata must never become a prediction target.
    if str(column).startswith("__nexus_"):
        return -999

    if _is_identifier(column):
        return -999

    # Derived metrics such as Profit_Margin should not be primary targets.
    if _is_derived_metric(column):
        return -50

    series = df[column]

    if series.dropna().nunique() <= 1:
        return -999

    name = str(column).strip().lower()

    # Business-aware target priority.
    # Profit is the primary decision target for NEXUS.
    priority_scores = {
        "profit": 100.0,
        "net_profit": 100.0,
        "gross_profit": 98.0,
        "operating_profit": 98.0,
        "revenue": 85.0,
        "sales": 80.0,
        "income": 70.0,
        "amount": 60.0,
        "cost": 50.0,
        "price": 45.0,
        "target": 40.0,
        "outcome": 40.0,
    }

    score = 0.0

    # Exact business-field matches receive the strongest score.
    if name in priority_scores:
        score += priority_scores[name]
    else:
        # Token-aware matching avoids accidental matches such as
        # "Sales_Channel" being treated as a Sales target.
        tokens = set(
            name.replace("-", "_").split("_")
        )

        for keyword, keyword_score in priority_scores.items():
            if keyword in tokens:
                score += keyword_score * 0.5

    if pd.api.types.is_numeric_dtype(series):
        score += 5

    if series.dropna().nunique() > 2:
        score += 2

    return score


def detect_target(
    df: pd.DataFrame,
    target: str | None = None,
) -> str | None:

    if target:

        if target in df.columns:
            return target

        return None

    candidates = []

    for column in df.columns:

        score = _target_score(
            df,
            column,
        )

        if score > -100:
            candidates.append(
                (
                    score,
                    column,
                )
            )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    return candidates[0][1]


# ============================================================
# FEATURE PREPARATION
# ============================================================

def _prepare_features(
    df: pd.DataFrame,
    target: str,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:

    work = df.copy()

    y = work[target].copy()

    X = work.drop(
        columns=[target]
    )

    # Remove internal NEXUS ingestion metadata.
    # These fields are useful for provenance but must never be used
    # as predictive business features.
    metadata_columns = [
        column
        for column in X.columns
        if str(column).startswith("__nexus_")
    ]

    if metadata_columns:
        X = X.drop(
            columns=metadata_columns
        )

    # Remove obvious identifiers.
    identifier_columns = [
        column
        for column in X.columns
        if _is_identifier(column)
    ]

    if identifier_columns:
        X = X.drop(
            columns=identifier_columns
        )

    # Remove derived metrics to reduce leakage.
    derived_columns = [
        column
        for column in X.columns
        if _is_derived_metric(column)
    ]

    # Do not remove a genuinely useful business measure just
    # because the name contains "rate" unless it is clearly derived.
    if derived_columns:
        X = X.drop(
            columns=derived_columns
        )

    # Remove datetime columns.
    date_columns = [
        column
        for column in X.columns
        if _is_date_column(X[column])
    ]

    if date_columns:
        X = X.drop(
            columns=date_columns
        )

    # Remove columns with extremely high cardinality text.
    high_cardinality = []

    for column in X.columns:

        series = X[column]

        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):

            unique_count = (
                series.dropna()
                .nunique()
            )

            if unique_count > MAX_CATEGORICAL_LEVELS:
                high_cardinality.append(
                    column
                )

    if high_cardinality:
        X = X.drop(
            columns=high_cardinality
        )

    # Keep only useful columns.
    if len(X.columns) > MAX_FEATURES_FOR_MODELING:

        numeric_columns = [
            column
            for column in X.columns
            if pd.api.types.is_numeric_dtype(
                X[column]
            )
        ]

        categorical_columns = [
            column
            for column in X.columns
            if column not in numeric_columns
        ]

        selected = (
            numeric_columns
            + categorical_columns
        )[:MAX_FEATURES_FOR_MODELING]

        X = X[selected]

    # Convert target.
    if not pd.api.types.is_numeric_dtype(y):

        y = y.astype(str)

    # Remove rows where target is missing.
    valid_mask = y.notna()

    X = X.loc[
        valid_mask
    ].reset_index(drop=True)

    y = y.loc[
        valid_mask
    ].reset_index(drop=True)

    return (
        X,
        y,
        list(X.columns),
    )


# ============================================================
# PROBLEM TYPE
# ============================================================

def detect_problem_type(
    y: pd.Series,
) -> str:

    if not pd.api.types.is_numeric_dtype(y):
        return "classification"

    unique_count = y.nunique()

    if unique_count <= 10:
        return "classification"

    return "regression"


# ============================================================
# PREPROCESSOR
# ============================================================

def _build_preprocessor(
    X: pd.DataFrame,
) -> ColumnTransformer:

    numeric_columns = [
        column
        for column in X.columns
        if pd.api.types.is_numeric_dtype(
            X[column]
        )
    ]

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ),
        ],
        remainder="drop",
    )


# ============================================================
# MODEL FACTORY
# ============================================================

def _build_models(
    problem_type: str,
) -> dict[str, Any]:

    if problem_type == "regression":

        models: dict[str, Any] = {

            "Ridge": Ridge(
                alpha=1.0
            ),

            "RandomForest": RandomForestRegressor(
                n_estimators=RF_TREES,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                max_depth=None,
                min_samples_leaf=2,
            ),

            "ExtraTrees": ExtraTreesRegressor(
                n_estimators=ET_TREES,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                max_depth=None,
                min_samples_leaf=2,
            ),
        }

        try:

            from xgboost import XGBRegressor

            models["XGBoost"] = XGBRegressor(
                n_estimators=XGB_TREES,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                tree_method="hist",
            )

        except Exception as exc:

            logger.warning(
                "XGBoost unavailable: %s",
                exc,
            )

        return models

    # Classification.
    models = {

        "LogisticRegression": LogisticRegression(
            max_iter=500,
            random_state=RANDOM_STATE,
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=RF_TREES,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            min_samples_leaf=2,
        ),

        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=ET_TREES,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            min_samples_leaf=2,
        ),
    }

    try:

        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=XGB_TREES,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
            eval_metric="logloss",
        )

    except Exception as exc:

        logger.warning(
            "XGBoost classifier unavailable: %s",
            exc,
        )

    return models


# ============================================================
# TRAIN / TEST
# ============================================================

def _split_data(
    X: pd.DataFrame,
    y: pd.Series,
    problem_type: str,
):

    stratify = None

    if problem_type == "classification":

        counts = y.value_counts()

        if (
            len(counts) > 1
            and counts.min() >= 2
        ):
            stratify = y

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )


# ============================================================
# CROSS VALIDATION
# ============================================================

def _run_cross_validation(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    problem_type: str,
) -> dict[str, Any]:

    try:

        if len(X) > MAX_CV_ROWS:

            rng = np.random.RandomState(
                RANDOM_STATE
            )

            indices = rng.choice(
                len(X),
                size=MAX_CV_ROWS,
                replace=False,
            )

            X_cv = X.iloc[
                indices
            ]

            y_cv = y.iloc[
                indices
            ]

        else:

            X_cv = X
            y_cv = y

        if problem_type == "classification":

            counts = y_cv.value_counts()

            if len(counts) < 2:
                return {
                    "folds": 0,
                    "accuracy_mean": None,
                    "accuracy_std": None,
                }

            minimum_class = int(
                counts.min()
            )

            folds = min(
                CV_FOLDS,
                minimum_class,
            )

            if folds < 2:
                return {
                    "folds": 0,
                    "accuracy_mean": None,
                    "accuracy_std": None,
                }

            cv = StratifiedKFold(
                n_splits=folds,
                shuffle=True,
                random_state=RANDOM_STATE,
            )

            scores = cross_val_score(
                pipeline,
                X_cv,
                y_cv,
                cv=cv,
                scoring="accuracy",
                n_jobs=1,
            )

            return {
                "folds": folds,
                "accuracy_mean": round(
                    float(scores.mean()),
                    4,
                ),
                "accuracy_std": round(
                    float(scores.std()),
                    4,
                ),
            }

        folds = min(
            CV_FOLDS,
            len(X_cv),
        )

        if folds < 2:
            return {
                "folds": 0,
                "r2_mean": None,
                "r2_std": None,
            }

        cv = KFold(
            n_splits=folds,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        scores = cross_val_score(
            pipeline,
            X_cv,
            y_cv,
            cv=cv,
            scoring="r2",
            n_jobs=1,
        )

        return {
            "folds": folds,
            "r2_mean": round(
                float(scores.mean()),
                4,
            ),
            "r2_std": round(
                float(scores.std()),
                4,
            ),
        }

    except Exception as exc:

        logger.warning(
            "Cross-validation failed: %s",
            exc,
        )

        return {
            "folds": 0,
            "error": str(exc),
        }


# ============================================================
# PERMUTATION IMPORTANCE
# ============================================================

def _run_permutation_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    problem_type: str,
    feature_names: list[str],
) -> list[dict[str, Any]]:

    try:

        if X_test.empty:
            return []

        if len(X_test) > PERMUTATION_SAMPLE_ROWS:

            sample = X_test.sample(
                n=PERMUTATION_SAMPLE_ROWS,
                random_state=RANDOM_STATE,
            )

            target = y_test.loc[
                sample.index
            ]

        else:

            sample = X_test
            target = y_test

        scoring = (
            "accuracy"
            if problem_type == "classification"
            else "r2"
        )

        importance = permutation_importance(
            pipeline,
            sample,
            target,
            scoring=scoring,
            n_repeats=PERMUTATION_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        values = []

        for feature, value in zip(
            feature_names,
            importance.importances_mean,
        ):

            numeric_value = _safe_float(
                value
            )

            if numeric_value is None:
                numeric_value = 0.0

            values.append(
                {
                    "feature": str(feature),
                    "importance": round(
                        numeric_value,
                        6,
                    ),
                }
            )

        values.sort(
            key=lambda item: item["importance"],
            reverse=True,
        )

        return values[:20]

    except Exception as exc:

        logger.warning(
            "Permutation importance failed: %s",
            exc,
        )

        return []


# ============================================================
# NATIVE FEATURE IMPORTANCE
# ============================================================

def _run_native_importance(
    fitted_pipeline: Pipeline,
    feature_names: list[str],
) -> list[dict[str, Any]]:

    try:

        model = fitted_pipeline.named_steps[
            "model"
        ]

        if not hasattr(
            model,
            "feature_importances_",
        ):
            return []

        preprocessor = (
            fitted_pipeline
            .named_steps["preprocessor"]
        )

        transformed_names = (
            preprocessor
            .get_feature_names_out()
        )

        importances = (
            model.feature_importances_
        )

        aggregated: dict[str, float] = {}

        for name, value in zip(
            transformed_names,
            importances,
        ):

            raw_name = str(name)

            if "__" in raw_name:
                raw_name = raw_name.split(
                    "__",
                    1,
                )[1]

            raw_name = raw_name.split(
                "_",
                1,
            )[0] if raw_name.startswith(
                "x"
            ) else raw_name

            aggregated[raw_name] = (
                aggregated.get(
                    raw_name,
                    0.0,
                )
                + float(value)
            )

        values = [
            {
                "feature": str(feature),
                "importance": round(
                    float(value),
                    6,
                ),
            }
            for feature, value
            in aggregated.items()
        ]

        values.sort(
            key=lambda item: item["importance"],
            reverse=True,
        )

        return values[:20]

    except Exception as exc:

        logger.warning(
            "Native feature importance failed: %s",
            exc,
        )

        return []


# ============================================================
# SHAP
# ============================================================

def run_shap_explainability(
    X: pd.DataFrame,
    y: pd.Series,
    fitted_pipeline: Pipeline,
    problem_type: str,
) -> dict[str, Any]:

    try:

        import shap

    except Exception:

        return {
            "available": False,
            "reason": "SHAP is not installed.",
        }

    if problem_type != "regression":

        return {
            "available": False,
            "reason": (
                "TreeSHAP currently enabled "
                "for regression models."
            ),
        }

    try:

        model = fitted_pipeline.named_steps[
            "model"
        ]

        if not hasattr(
            model,
            "feature_importances_",
        ):

            return {
                "available": False,
                "reason": (
                    "Best model does not support TreeSHAP."
                ),
            }

        preprocessor = (
            fitted_pipeline
            .named_steps["preprocessor"]
        )

        if len(X) > SHAP_SAMPLE_SIZE:

            sample = X.sample(
                n=SHAP_SAMPLE_SIZE,
                random_state=RANDOM_STATE,
            )

        else:

            sample = X.copy()

        transformed = (
            preprocessor.transform(
                sample
            )
        )

        if hasattr(
            transformed,
            "toarray",
        ):

            transformed = transformed.toarray()

        feature_names = (
            preprocessor
            .get_feature_names_out()
        )

        explainer = shap.TreeExplainer(
            model
        )

        shap_values = (
            explainer.shap_values(
                transformed
            )
        )

        if isinstance(
            shap_values,
            list,
        ):
            shap_values = shap_values[0]

        shap_values = np.asarray(
            shap_values
        )

        mean_abs = np.abs(
            shap_values
        ).mean(axis=0)

        values = []

        for feature, value in zip(
            feature_names,
            mean_abs,
        ):

            numeric_value = _safe_float(
                value
            )

            if numeric_value is None:
                continue

            values.append(
                {
                    "feature": str(feature),
                    "mean_abs_shap": round(
                        numeric_value,
                        6,
                    ),
                }
            )

        values.sort(
            key=lambda item: item[
                "mean_abs_shap"
            ],
            reverse=True,
        )

        return {
            "available": True,
            "method": "TreeSHAP",
            "sample_size": len(sample),
            "features": values[:20],
        }

    except Exception as exc:

        logger.warning(
            "SHAP failed: %s",
            exc,
        )

        return {
            "available": False,
            "reason": str(exc),
        }


# ============================================================
# RELIABILITY
# ============================================================

def _calculate_reliability(
    best_score: float | None,
    cv_result: dict[str, Any],
    sample_size: int,
) -> dict[str, Any]:

    if best_score is None:

        return {
            "level": "LOW",
            "score": 0,
            "reason": "Model score unavailable.",
        }

    score_component = max(
        0.0,
        min(
            1.0,
            best_score,
        ),
    )

    sample_component = min(
        1.0,
        sample_size / 5000,
    )

    if "r2_mean" in cv_result:

        cv_component = max(
            0.0,
            min(
                1.0,
                float(
                    cv_result.get(
                        "r2_mean",
                        0,
                    )
                    or 0
                ),
            ),
        )

    else:

        cv_component = max(
            0.0,
            min(
                1.0,
                float(
                    cv_result.get(
                        "accuracy_mean",
                        0,
                    )
                    or 0
                ),
            ),
        )

    final_score = (
        score_component * 0.5
        + cv_component * 0.35
        + sample_component * 0.15
    )

    score_100 = round(
        final_score * 100,
        2,
    )

    if score_100 >= 80:
        level = "HIGH"
    elif score_100 >= 60:
        level = "MEDIUM"
    else:
        level = "LOW"

    return {
        "level": level,
        "score": score_100,
    }


# ============================================================
# MAIN ENGINE
# ============================================================

def run_predictive_intelligence(
    df: pd.DataFrame,
    target: str | None = None,
) -> dict[str, Any]:

    if not isinstance(
        df,
        pd.DataFrame,
    ):

        return {
            "available": False,
            "reason": (
                "Input must be a pandas DataFrame."
            ),
        }

    if df.empty:

        return {
            "available": False,
            "reason": "Dataset is empty.",
        }

    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    detected_target = detect_target(
        df,
        target,
    )

    if detected_target is None:

        return {
            "available": False,
            "reason": (
                "No suitable predictive target "
                "could be detected."
            ),
        }

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    X, y, feature_names = (
        _prepare_features(
            df,
            detected_target,
        )
    )

    if X.empty:

        return {
            "available": False,
            "reason": (
                "No usable predictive features."
            ),
            "target": detected_target,
        }

    if len(X) < 20:

        return {
            "available": False,
            "reason": (
                "Not enough rows for predictive modeling."
            ),
            "target": detected_target,
        }

    problem_type = detect_problem_type(
        y
    )

    # --------------------------------------------------------
    # Limit extremely large datasets
    # --------------------------------------------------------

    if len(X) > MAX_TRAIN_ROWS:

        rng = np.random.RandomState(
            RANDOM_STATE
        )

        indices = rng.choice(
            len(X),
            size=MAX_TRAIN_ROWS,
            replace=False,
        )

        X = X.iloc[
            indices
        ].reset_index(drop=True)

        y = y.iloc[
            indices
        ].reset_index(drop=True)

    # --------------------------------------------------------
    # Split
    # --------------------------------------------------------

    try:

        (
            X_train,
            X_test,
            y_train,
            y_test,
        ) = _split_data(
            X,
            y,
            problem_type,
        )

    except Exception as exc:

        return {
            "available": False,
            "reason": (
                f"Train/test split failed: {exc}"
            ),
            "target": detected_target,
        }

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    models = _build_models(
        problem_type
    )

    results: dict[str, Any] = {}

    fitted_pipelines: dict[str, Pipeline] = {}

    # --------------------------------------------------------
    # Train models
    # --------------------------------------------------------

    for name, model in models.items():

        try:

            pipeline = Pipeline(
                steps=[
                    (
                        "preprocessor",
                        _build_preprocessor(
                            X_train
                        ),
                    ),
                    (
                        "model",
                        model,
                    ),
                ]
            )

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "ignore"
                )

                pipeline.fit(
                    X_train,
                    y_train,
                )

            predictions = (
                pipeline.predict(
                    X_test
                )
            )

            if problem_type == "regression":

                r2 = _safe_float(
                    r2_score(
                        y_test,
                        predictions,
                    )
                )

                rmse = _safe_float(
                    mean_squared_error(
                        y_test,
                        predictions,
                    )
                    ** 0.5
                )

                mae = _safe_float(
                    mean_absolute_error(
                        y_test,
                        predictions,
                    )
                )

                results[name] = {
                    "r2": (
                        round(r2, 4)
                        if r2 is not None
                        else None
                    ),
                    "rmse": (
                        round(rmse, 4)
                        if rmse is not None
                        else None
                    ),
                    "mae": (
                        round(mae, 4)
                        if mae is not None
                        else None
                    ),
                }

            else:

                accuracy = _safe_float(
                    accuracy_score(
                        y_test,
                        predictions,
                    )
                )

                results[name] = {
                    "accuracy": (
                        round(
                            accuracy,
                            4,
                        )
                        if accuracy is not None
                        else None
                    ),
                }

            fitted_pipelines[name] = pipeline

        except Exception as exc:

            logger.warning(
                "Model %s failed: %s",
                name,
                exc,
            )

            results[name] = {
                "error": str(exc)
            }

    if not fitted_pipelines:

        return {
            "available": False,
            "reason": "All predictive models failed.",
            "target": detected_target,
        }

    # --------------------------------------------------------
    # Best model
    # --------------------------------------------------------

    if problem_type == "regression":

        valid_models = [
            (
                name,
                result.get("r2"),
            )
            for name, result
            in results.items()
            if isinstance(result, dict)
            and result.get("r2") is not None
        ]

    else:

        valid_models = [
            (
                name,
                result.get("accuracy"),
            )
            for name, result
            in results.items()
            if isinstance(result, dict)
            and result.get("accuracy") is not None
        ]

    if not valid_models:

        return {
            "available": False,
            "reason": "No valid predictive scores.",
            "target": detected_target,
        }

    valid_models.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    best_name = valid_models[0][0]
    best_score = float(
        valid_models[0][1]
    )

    best_pipeline = fitted_pipelines[
        best_name
    ]

    # --------------------------------------------------------
    # Cross validation
    # --------------------------------------------------------

    cv_result = _run_cross_validation(
        best_pipeline,
        X,
        y,
        problem_type,
    )

    # --------------------------------------------------------
    # Permutation importance
    # --------------------------------------------------------

    permutation_features = (
        _run_permutation_importance(
            best_pipeline,
            X_test,
            y_test,
            problem_type,
            feature_names,
        )
    )

    # --------------------------------------------------------
    # Native feature importance
    # --------------------------------------------------------

    native_features = (
        _run_native_importance(
            best_pipeline,
            feature_names,
        )
    )

    # --------------------------------------------------------
    # SHAP
    # --------------------------------------------------------

    shap_result = (
        run_shap_explainability(
            X_test,
            y_test,
            best_pipeline,
            problem_type,
        )
    )

    # --------------------------------------------------------
    # Reliability
    # --------------------------------------------------------

    reliability = _calculate_reliability(
        best_score,
        cv_result,
        len(X),
    )

    # --------------------------------------------------------
    # Warnings
    # --------------------------------------------------------

    warnings_list = []

    derived_target_columns = [
        column
        for column in df.columns
        if _is_derived_metric(column)
    ]

    if derived_target_columns:

        warnings_list.append(
            {
                "type": "derived_metric",
                "message": (
                    "Derived metrics were excluded "
                    "from predictive features to reduce "
                    "target leakage."
                ),
                "columns": derived_target_columns,
            }
        )

    if len(X) > MAX_TRAIN_ROWS:

        warnings_list.append(
            {
                "type": "sampling",
                "message": (
                    "Dataset exceeded the predictive "
                    "training limit; a representative "
                    "sample was used."
                ),
                "original_rows": len(df),
                "training_rows": len(X),
            }
        )

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    result = {
        "available": True,
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "target": detected_target,
        "problem_type": problem_type,
        "best_model": best_name,
        "models": results,
        "cross_validation": cv_result,
        "reliability": reliability,
        "permutation_importance": (
            permutation_features
        ),
        "native_feature_importance": (
            native_features
        ),
        "shap_explainability": (
            shap_result
        ),
        "train_rows": int(
            len(X_train)
        ),
        "test_rows": int(
            len(X_test)
        ),
        "feature_count": int(
            len(feature_names)
        ),
        "features": [
            str(feature)
            for feature in feature_names
        ],
        "warnings": warnings_list,
        "optimization": {
            "max_train_rows": MAX_TRAIN_ROWS,
            "cv_folds": CV_FOLDS,
            "rf_trees": RF_TREES,
            "extra_trees": ET_TREES,
            "xgboost_trees": XGB_TREES,
            "permutation_repeats": (
                PERMUTATION_REPEATS
            ),
            "shap_sample_size": (
                SHAP_SAMPLE_SIZE
            ),
        },
    }

    return _json_safe(
        result
    )


# ============================================================
# COMPATIBILITY ALIASES
# ============================================================

run_predictive_analysis = (
    run_predictive_intelligence
)

predictive_analysis = (
    run_predictive_intelligence
)


__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "detect_target",
    "detect_problem_type",
    "run_predictive_intelligence",
    "run_predictive_analysis",
    "predictive_analysis",
    "run_shap_explainability",
]