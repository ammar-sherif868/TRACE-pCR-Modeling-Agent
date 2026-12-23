"""Phase 2: Leakage-Safe Cross-Cohort ML Modeling Pipeline.

Every preprocessing step (imputation, scaling) lives inside a scikit-learn
`Pipeline` and is fit strictly on `train_cohorts`, then applied unchanged to
the held-out `test_cohorts`.

Supports:
- Classical CPU models: logistic_regression, random_forest, gradient_boosting
- Optional GPU-ready model: xgboost (auto-uses CUDA in Colab Pro when available)
- Rich scientific readings (EvaluationMetrics + PipelineArtifacts for charts)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .data_loader import CohortDataLoader
from .schemas import ConfusionMatrixCounts, EvaluationMetrics, ExperimentManifest


@dataclass
class PipelineArtifacts:
    """Extra plot-ready outputs used by the Phase 5 UI and Colab notebooks."""

    roc_fpr: list[float]
    roc_tpr: list[float]
    feature_importances: dict[str, float]


def _load_and_map_cohorts(
    cohort_ids: list[str],
    manifest: ExperimentManifest,
    data_loader: CohortDataLoader,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load cohorts, validate features & outcome mappings, and return (X, y)."""
    x_parts: list[pd.DataFrame] = []
    y_parts: list[pd.Series] = []

    for cohort_id in cohort_ids:
        df = data_loader.load_cohort(cohort_id)

        missing_cols = [c for c in manifest.feature_columns if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Cohort '{cohort_id}' is missing required features: {missing_cols}"
            )

        if manifest.outcome_column not in df.columns:
            raise ValueError(
                f"Cohort '{cohort_id}' is missing outcome column "
                f"'{manifest.outcome_column}'."
            )

        if cohort_id not in manifest.outcome_mapping:
            raise ValueError(
                f"Manifest is missing outcome_mapping for cohort '{cohort_id}'."
            )

        mapping = manifest.outcome_mapping[cohort_id]
        raw_labels = df[manifest.outcome_column].astype(str)
        mapped = raw_labels.map(mapping)

        if mapped.isna().any():
            unmapped = sorted(set(raw_labels[mapped.isna()]))
            raise ValueError(
                f"Cohort '{cohort_id}' has unmapped outcome labels: {unmapped}"
            )

        x_parts.append(df[manifest.feature_columns].copy())
        y_parts.append(mapped.astype(int))

    X = pd.concat(x_parts, axis=0, ignore_index=True)
    y = pd.concat(y_parts, axis=0, ignore_index=True)
    return X, y


def _build_classifier(manifest: ExperimentManifest, use_gpu: bool = False) -> object:
    """Instantiate the requested classifier from the manifest.

    Uses `class_weight="balanced"` for linear/forest models to handle the ~25%
    breast cancer pCR class imbalance without leaking any held-out test data.
    """
    if manifest.model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=manifest.random_state,
        )

    if manifest.model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=manifest.random_state,
        )

    if manifest.model_name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=manifest.random_state)

    if manifest.model_name == "xgboost":
        try:
            from xgboost import XGBClassifier  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "model_name='xgboost' requires the 'xgboost' package. "
                "Install it with: pip install xgboost"
            ) from exc

        return XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            tree_method="hist",
            device="cuda" if use_gpu else "cpu",
            eval_metric="logloss",
            random_state=manifest.random_state,
        )

    raise ValueError(f"Unsupported model_name: {manifest.model_name}")


def _build_sklearn_pipeline(
    manifest: ExperimentManifest,
    use_gpu: bool = False,
) -> Pipeline:
    """Build an ordered sklearn Pipeline (preprocessing + classifier)."""
    steps: list[tuple[str, object]] = []

    for idx, step_name in enumerate(manifest.preprocessing):
        if step_name == "median_impute":
            steps.append((f"step_{idx}_median_impute", SimpleImputer(strategy="median")))
        elif step_name == "mean_impute":
            steps.append((f"step_{idx}_mean_impute", SimpleImputer(strategy="mean")))
        elif step_name == "standard_scale":
            steps.append((f"step_{idx}_standard_scale", StandardScaler()))
        elif step_name == "minmax_scale":
            steps.append((f"step_{idx}_minmax_scale", MinMaxScaler()))
        else:
            raise ValueError(f"Unsupported preprocessing step: {step_name}")

    steps.append(("classifier", _build_classifier(manifest, use_gpu=use_gpu)))
    return Pipeline(steps)


def _extract_feature_importances(
    pipeline: Pipeline,
    feature_columns: list[str],
) -> dict[str, float]:
    """Extract readable feature weights/importances for UI explanations."""
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "coef_"):
        weights = np.abs(np.asarray(clf.coef_).ravel())
    elif hasattr(clf, "feature_importances_"):
        weights = np.asarray(clf.feature_importances_).ravel()
    else:
        return {}

    return {
        col: round(float(val), 4)
        for col, val in sorted(
            zip(feature_columns, weights),
            key=lambda item: item[1],
            reverse=True,
        )
    }


def execute_modeling_pipeline(
    manifest: ExperimentManifest,
    data_loader: CohortDataLoader,
    *,
    use_gpu: bool = False,
) -> tuple[EvaluationMetrics, PipelineArtifacts]:
    """Train strictly on `train_cohorts` and evaluate on `test_cohorts`."""
    X_train, y_train = _load_and_map_cohorts(
        manifest.train_cohorts, manifest, data_loader
    )
    X_test, y_test = _load_and_map_cohorts(
        manifest.test_cohorts, manifest, data_loader
    )

    pipeline = _build_sklearn_pipeline(manifest, use_gpu=use_gpu)
    # Leakage-safe: fit ONLY on training cohorts, never on test cohorts.
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    roc_auc: float | None = None
    pr_auc: float | None = None
    roc_fpr: list[float] = []
    roc_tpr: list[float] = []

    if len(np.unique(y_test)) > 1:
        roc_auc = round(float(roc_auc_score(y_test, y_prob)), 4)
        pr_auc = round(float(average_precision_score(y_test, y_prob)), 4)
        fpr_arr, tpr_arr, _ = roc_curve(y_test, y_prob)
        roc_fpr = [round(float(v), 4) for v in fpr_arr]
        roc_tpr = [round(float(v), 4) for v in tpr_arr]

    metrics = EvaluationMetrics(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        accuracy=round(float(accuracy_score(y_test, y_pred)), 4),
        f1=round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        sensitivity=round(sensitivity, 4),
        specificity=round(specificity, 4),
        n_train=int(len(y_train)),
        n_test=int(len(y_test)),
        train_pcr_rate=round(float(np.mean(y_train)), 4),
        test_pcr_rate=round(float(np.mean(y_test)), 4),
        confusion_matrix=ConfusionMatrixCounts(
            tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)
        ),
    )

    artifacts = PipelineArtifacts(
        roc_fpr=roc_fpr,
        roc_tpr=roc_tpr,
        feature_importances=_extract_feature_importances(
            pipeline, manifest.feature_columns
        ),
    )
    return metrics, artifacts
