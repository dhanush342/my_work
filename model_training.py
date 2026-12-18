import hashlib
import json
import logging
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from charts import CHART_FILES, generate_all_charts


logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_COLUMNS = FEATURE_COLUMNS[1:]
TARGET_COLUMN = "Machine failure"

BASE_LAYER_MODELS = [
    ("xgboost", "XGBoost"),
    ("logistic_regression", "Logistic Regression"),
    ("gradient_boosting", "Gradient Boosting"),
    ("adaboost", "AdaBoost"),
    ("isolation_forest", "Isolation Forest"),
]

MODEL_NAMES = {
    "stack_ensemble": "Stacked Decision Layer Ensemble",
}


def _make_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
            ("sensors", StandardScaler(), NUMERIC_COLUMNS),
        ]
    )


def _make_base_learners(negative_count, positive_count):
    return {
        "xgboost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=negative_count / positive_count,
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=4,
            tree_method="hist",
        ),
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
        "adaboost": AdaBoostClassifier(random_state=42),
        "isolation_forest": IsolationForest(
            contamination="auto",
            n_estimators=300,
            random_state=42,
            n_jobs=4,
        ),
    }


def _fit_base_bundle(x_data, y_data):
    """Fit preprocessor and all five Layer-1 base learners on a single training fold."""
    preprocessor = _make_preprocessor()
    x_transformed = preprocessor.fit_transform(x_data)
    y_series = pd.Series(y_data).reset_index(drop=True).astype(int)
    counts = y_series.value_counts()
    sample_weights = y_series.map(
        {
            0: len(y_series) / (2 * int(counts[0])),
            1: len(y_series) / (2 * int(counts[1])),
        }
    ).to_numpy()

    learners = _make_base_learners(int(counts[0]), int(counts[1]))
    fitted = {}
    for model_id, learner in learners.items():
        if model_id == "isolation_forest":
            learner.fit(x_transformed[y_series.to_numpy() == 0])
        elif model_id in {"gradient_boosting", "adaboost"}:
            learner.fit(x_transformed, y_series, sample_weight=sample_weights)
        else:
            learner.fit(x_transformed, y_series)
        fitted[model_id] = learner
    return preprocessor, fitted


def _meta_features_from_bundle(preprocessor, learners, x_data):
    """Transform raw telemetry into the 5-column Layer-1 prediction matrix."""
    x_transformed = preprocessor.transform(x_data)
    meta_columns = []
    for model_id, _label in BASE_LAYER_MODELS:
        learner = learners[model_id]
        if model_id == "isolation_forest":
            # Map signed anomaly margin to (0, 1) failure-risk signal.
            scores = np.clip(-learner.decision_function(x_transformed), -20.0, 20.0)
            meta_columns.append(1.0 / (1.0 + np.exp(-scores)))
        else:
            meta_columns.append(learner.predict_proba(x_transformed)[:, 1])
    return np.column_stack(meta_columns)


class BaseStackLayer:
    """Layer-1 stack producing out-of-fold meta-features and full-train base inference."""

    def __init__(self, n_splits=5):
        self.n_splits = n_splits
        self.preprocessor = None
        self.learners = None

    def fit_transform_oof(self, x_train, y_train):
        y_series = pd.Series(y_train).reset_index(drop=True).astype(int)
        x_reset = x_train.reset_index(drop=True)
        min_class_count = int(y_series.value_counts().min())
        splits = max(2, min(self.n_splits, min_class_count))

        skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
        oof_meta = np.zeros((len(x_reset), len(BASE_LAYER_MODELS)), dtype=float)
        for train_idx, val_idx in skf.split(x_reset, y_series):
            fold_pre, fold_learners = _fit_base_bundle(
                x_reset.iloc[train_idx],
                y_series.iloc[train_idx],
            )
            oof_meta[val_idx] = _meta_features_from_bundle(
                fold_pre,
                fold_learners,
                x_reset.iloc[val_idx],
            )

        self.preprocessor, self.learners = _fit_base_bundle(x_reset, y_series)
        return oof_meta

    def transform(self, x_data):
        return _meta_features_from_bundle(self.preprocessor, self.learners, x_data)


class DecisionLayerConsensus(BaseEstimator, ClassifierMixin):
    """Final Decision Layer combining Decision Tree, Random Forest, and Extra Trees."""

    def __init__(self, estimators):
        self.estimators = estimators
        self.classes_ = np.array([0, 1])

    def predict_proba(self, meta_features):
        probabilities = [estimator.predict_proba(meta_features) for estimator in self.estimators]
        return np.mean(probabilities, axis=0)

    def predict(self, meta_features):
        return (self.predict_proba(meta_features)[:, 1] >= 0.5).astype(int)


class StackedDecisionModel(BaseEstimator, ClassifierMixin):
    """End-to-end 2-layer stacked predictor: Layer-1 base stack -> Final Decision Layer."""

    def __init__(self, base_layer, decision_estimator):
        self.base_layer = base_layer
        self.decision_estimator = decision_estimator
        self.classes_ = np.array([0, 1])

    def predict_proba(self, x_data):
        meta_features = self.base_layer.transform(x_data)
        return self.decision_estimator.predict_proba(meta_features)

    def predict(self, x_data):
        meta_features = self.base_layer.transform(x_data)
        return self.decision_estimator.predict(meta_features)


def _make_decision_layer_heads():
    return {
        "stack_decision_tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "stack_random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            random_state=42,
            n_jobs=4,
        ),
        "stack_extra_trees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=6,
            random_state=42,
            n_jobs=4,
        ),
    }


def load_dataset(dataset_path):
    """Load and validate an AI4I telemetry CSV dataset without target-leakage columns."""
    path = Path(dataset_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError("The configured dataset must be a CSV file.")

    try:
        frame = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise ValueError(f"Unable to parse dataset CSV: {error}") from error

    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("Dataset contains no rows.")

    frame = frame[required].copy()
    if frame[required].isnull().any().any():
        raise ValueError("Dataset has missing values in the required training columns.")
    if not set(frame["Type"].astype(str).str.upper().unique()).issubset({"L", "M", "H"}):
        raise ValueError("Type values must be L, M, or H.")
    frame["Type"] = frame["Type"].astype(str).str.upper()
    for column in NUMERIC_COLUMNS + [TARGET_COLUMN]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Column {column} contains non-finite values.")
    if not set(frame[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Machine failure must contain only 0 and 1.")
    if frame[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Training requires both failure classes.")
    return frame


def _atomic_json_write(destination, payload):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            delete=False,
            suffix=".tmp",
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()


def _prune_old_artifacts(artifact_directory, active_version, keep_previous=1):
    """Remove superseded artifact version folders to prevent unbounded disk growth."""
    version_dirs = sorted(
        (
            entry
            for entry in artifact_directory.iterdir()
            if entry.is_dir() and entry.name not in {active_version, "charts"}
        ),
        key=lambda entry: entry.name,
        reverse=True,
    )
    for stale_dir in version_dirs[keep_previous:]:
        shutil.rmtree(stale_dir, ignore_errors=True)


def generate_charts_from_artifacts(dataset_path, artifacts_dir):
    """Render all matplotlib PNG charts from saved stacked benchmark results and models."""
    artifact_directory = Path(artifacts_dir)
    results_path = artifact_directory / "benchmark_results.json"
    if not results_path.is_file():
        raise FileNotFoundError("Train the stacked models before generating charts.")
    results_payload = json.loads(results_path.read_text(encoding="utf-8"))
    version_directory = artifact_directory / results_payload["artifactVersion"]

    frame = load_dataset(dataset_path)
    features = frame[FEATURE_COLUMNS]
    target = frame[TARGET_COLUMN].astype(int)
    _, x_test, _, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    model_scores = {}
    for item in results_payload["models"]:
        model_id = item["id"]
        model = joblib.load(version_directory / f"{model_id}.joblib")
        model_scores[model_id] = model.predict_proba(x_test)[:, 1]

    chart_paths = generate_all_charts(
        frame=frame,
        numeric_columns=NUMERIC_COLUMNS,
        target_column=TARGET_COLUMN,
        models_summary=results_payload["models"],
        y_test=y_test.to_numpy(),
        model_scores=model_scores,
        charts_dir=artifact_directory / "charts",
    )
    results_payload["charts"] = {key: f"/charts/{filename}" for key, filename in CHART_FILES.items()}
    results_payload["chartFiles"] = chart_paths
    _atomic_json_write(results_path, results_payload)
    return results_payload


def _evaluate_model(model_id, model, x_test, y_test, fit_seconds):
    predictions = model.predict(x_test).astype(int)
    scores = model.predict_proba(x_test)[:, 1]
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        output_dict=True,
        zero_division=0,
    )
    return (
        {
            "id": model_id,
            "name": MODEL_NAMES[model_id],
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "rocAuc": float(roc_auc_score(y_test, scores)),
            "prAuc": float(average_precision_score(y_test, scores)),
            "confusion": [int(value) for value in matrix.ravel()],
            "report": report,
            "fitSeconds": round(fit_seconds, 3),
        },
        scores,
    )


def train_models(dataset_path, artifacts_dir):
    """Train the 2-layer stacked ensemble (Layer-1 base models -> Layer-2 Decision Layer)."""
    dataset_path = Path(dataset_path).expanduser().resolve()
    initial_digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    frame = load_dataset(dataset_path)
    features = frame[FEATURE_COLUMNS]
    target = frame[TARGET_COLUMN].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    artifact_directory = Path(artifacts_dir)
    artifact_directory.mkdir(parents=True, exist_ok=True)
    artifact_version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    version_directory = artifact_directory / artifact_version
    version_directory.mkdir()

    try:
        base_started = perf_counter()
        base_layer = BaseStackLayer(n_splits=5)
        oof_meta = base_layer.fit_transform_oof(x_train, y_train)
        base_fit_seconds = perf_counter() - base_started

        fitted_heads = {}
        head_timings = {}
        for head_id, head_estimator in _make_decision_layer_heads().items():
            head_started = perf_counter()
            fitted_heads[head_id] = clone(head_estimator).fit(oof_meta, y_train)
            head_timings[head_id] = perf_counter() - head_started

        consensus_head = DecisionLayerConsensus(
            estimators=[
                fitted_heads["stack_decision_tree"],
                fitted_heads["stack_random_forest"],
                fitted_heads["stack_extra_trees"],
            ]
        )

        stacked_model = StackedDecisionModel(base_layer, consensus_head)
        total_seconds = base_fit_seconds + sum(head_timings.values())
        summary, scores = _evaluate_model("stack_ensemble", stacked_model, x_test, y_test, total_seconds)
        results = [summary]
        model_scores = {"stack_ensemble": scores}
        joblib.dump(stacked_model, version_directory / "stack_ensemble.joblib")

        dataset_metadata = {
            "path": str(dataset_path),
            "rows": int(len(frame)),
            "failures": int(target.sum()),
            "failureRate": float(target.mean()),
            "sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        }
        if dataset_metadata["sha256"] != initial_digest:
            raise ValueError("Dataset changed during training; run training again.")

        chart_paths = generate_all_charts(
            frame=frame,
            numeric_columns=NUMERIC_COLUMNS,
            target_column=TARGET_COLUMN,
            models_summary=results,
            y_test=y_test.to_numpy(),
            model_scores=model_scores,
            charts_dir=artifact_directory / "charts",
        )
        results_payload = {
            "trained": True,
            "trainedAt": datetime.now(timezone.utc).isoformat(),
            "artifactVersion": artifact_version,
            "architecture": {
                "type": "two_layer_stack",
                "cvFolds": 5,
                "baseLayer": [label for _id, label in BASE_LAYER_MODELS],
                "decisionLayer": ["Decision Tree", "Random Forest", "Extra Trees"],
                "consensus": "Soft-vote ensemble of Decision Tree, Random Forest, and Extra Trees",
            },
            "dataset": dataset_metadata,
            "split": {
                "testSize": 0.2,
                "randomState": 42,
                "trainRows": int(len(x_train)),
                "testRows": int(len(x_test)),
                "trainFailureRows": int(y_train.sum()),
                "testFailureRows": int(y_test.sum()),
                "inputs": FEATURE_COLUMNS,
                "target": TARGET_COLUMN,
            },
            "charts": {key: f"/charts/{filename}" for key, filename in CHART_FILES.items()},
            "chartFiles": chart_paths,
            "models": results,
        }
        _atomic_json_write(artifact_directory / "benchmark_results.json", results_payload)
        _prune_old_artifacts(artifact_directory, artifact_version)
        logger.info(
            "Trained 2-layer stacked ensemble (version=%s, rows=%d)",
            artifact_version,
            len(frame),
        )
        return results_payload
    except Exception:
        shutil.rmtree(version_directory, ignore_errors=True)
        raise
