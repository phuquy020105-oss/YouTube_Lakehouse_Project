"""Evaluate engagement-tier models on channels unseen during training."""

from __future__ import annotations

import sys

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.ml.data.load_data import fetch_gold_data
from src.ml.data.preprocessing import (
    CLASS_NAMES,
    RANDOM_STATE,
    RAW_FEATURES,
    get_tier_thresholds,
    make_tiers,
    prepare_data,
)
from src.ml.evaluation.cross_validation import run_cross_validation
from src.ml.evaluation.metrics import evaluate_model
from src.ml.tracking.mlflow_tracking import configure_mlflow, log_model_run
from src.ml.train_model import ALL_MODEL_FACTORIES, CV_SPLITS, MODEL_PARAMS
from src.ml.models.stacking import build_stacking


TEST_SIZE = 0.20
GROUP_COLUMN = "channel_id"
GROUP_EXPERIMENT = "YouTube_Engagement_Tier_Group_Validation"


def prepare_group_train_test():
    print("\n========== LOAD GOLD DATA FOR GROUP VALIDATION ==========")

    raw_data = fetch_gold_data()

    if GROUP_COLUMN not in raw_data.columns:
        raise ValueError(
            "channel_id was not returned by fetch_gold_data()."
        )

    data = prepare_data(raw_data)

    required_columns = set(RAW_FEATURES) | {
        GROUP_COLUMN,
        "engagement_rate",
    }
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns after prepare_data(): {missing_columns}"
        )

    data = data.dropna(
        subset=[GROUP_COLUMN, "engagement_rate"]
    ).copy()
    data[GROUP_COLUMN] = data[GROUP_COLUMN].astype(str)

    if len(data) < 100:
        raise ValueError(
            f"Only {len(data)} usable rows. At least 100 rows are required."
        )

    # These full-data terciles are used only to balance the group split.
    # Final target thresholds are recalculated from the training set below.
    split_low, split_high = get_tier_thresholds(
        data["engagement_rate"]
    )
    split_labels = make_tiers(
        data["engagement_rate"],
        split_low,
        split_high,
    )

    outer_cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    outer_splits = list(
        outer_cv.split(
            data[RAW_FEATURES],
            split_labels,
            groups=data[GROUP_COLUMN],
        )
    )

    # One fold is reserved as the untouched 20% group holdout.
    train_idx, test_idx = outer_splits[0]
    train_df = data.iloc[train_idx].copy()
    test_df = data.iloc[test_idx].copy()

    train_channels = set(train_df[GROUP_COLUMN])
    test_channels = set(test_df[GROUP_COLUMN])
    overlap = train_channels.intersection(test_channels)

    if overlap:
        raise ValueError(
            f"Outer holdout contains {len(overlap)} overlapping channels."
        )

    # The actual classification thresholds are learned from training only.
    low_threshold, high_threshold = get_tier_thresholds(
        train_df["engagement_rate"]
    )

    y_train = make_tiers(
        train_df["engagement_rate"],
        low_threshold,
        high_threshold,
    ).reset_index(drop=True)

    y_test = make_tiers(
        test_df["engagement_rate"],
        low_threshold,
        high_threshold,
    ).reset_index(drop=True)

    # channel_id is intentionally excluded from model features.
    X_train = train_df[RAW_FEATURES].reset_index(drop=True)
    X_test = test_df[RAW_FEATURES].reset_index(drop=True)
    groups_train = train_df[GROUP_COLUMN].reset_index(drop=True)

    print("\n========== GROUP HOLDOUT SUMMARY ==========")
    print(f"Total rows: {len(data):,}")
    print(f"Total channels: {data[GROUP_COLUMN].nunique():,}")
    print(f"Train rows: {len(train_df):,}")
    print(f"Test rows: {len(test_df):,}")
    print(f"Train channels: {len(train_channels):,}")
    print(f"Test channels: {len(test_channels):,}")
    print(f"Channel overlap: {len(overlap)}")
    print(
        "Split-only tercile thresholds: "
        f"{split_low:.6f}, {split_high:.6f}"
    )
    print(
        "Training-only target thresholds: "
        f"{low_threshold:.6f}, {high_threshold:.6f}"
    )

    print("\nTraining class distribution:")
    print(
        y_train.value_counts(normalize=True)
        .reindex(CLASS_NAMES)
        .round(4)
        .to_string()
    )

    print("\nTest class distribution:")
    print(
        y_test.value_counts(normalize=True)
        .reindex(CLASS_NAMES)
        .round(4)
        .to_string()
    )

    thresholds = {
        "low": low_threshold,
        "high": high_threshold,
    }

    row_counts = {
        "rows_total": int(len(data)),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "channels_total": int(data[GROUP_COLUMN].nunique()),
        "channels_train": int(len(train_channels)),
        "channels_test": int(len(test_channels)),
    }

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        thresholds,
        row_counts,
    )


def evaluate_group_aware_stacking_cv(X_train, y_train, groups_train, n_splits=5):
    """Evaluate Stacking with group-aware outer and inner OOF folds."""
    print()
    print("Cross Validation: Stacking (group-aware outer + inner CV)")

    outer_cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    score_lists = {
        "accuracy": [],
        "balanced_accuracy": [],
        "f1_macro": [],
        "f1_weighted": [],
    }

    for fold, (train_idx, valid_idx) in enumerate(
        outer_cv.split(X_train, y_train, groups_train), start=1
    ):
        X_fold_train = X_train.iloc[train_idx].reset_index(drop=True)
        X_fold_valid = X_train.iloc[valid_idx].reset_index(drop=True)
        y_fold_train = y_train.iloc[train_idx].reset_index(drop=True)
        y_fold_valid = y_train.iloc[valid_idx].reset_index(drop=True)
        groups_fold_train = groups_train.iloc[train_idx].reset_index(drop=True)

        train_groups = set(groups_fold_train)
        valid_groups = set(groups_train.iloc[valid_idx])
        overlap = train_groups.intersection(valid_groups)
        if overlap:
            raise ValueError(
                f"Outer Stacking fold {fold} has {len(overlap)} "
                "overlapping channels."
            )

        model = build_stacking(
            y_train=y_fold_train,
            groups=groups_fold_train,
            n_splits=n_splits,
        )
        model.fit(X_fold_train, y_fold_train)
        predictions = model.predict(X_fold_valid)

        score_lists["accuracy"].append(
            accuracy_score(y_fold_valid, predictions)
        )
        score_lists["balanced_accuracy"].append(
            balanced_accuracy_score(y_fold_valid, predictions)
        )
        score_lists["f1_macro"].append(
            f1_score(
                y_fold_valid,
                predictions,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0,
            )
        )
        score_lists["f1_weighted"].append(
            f1_score(
                y_fold_valid,
                predictions,
                labels=CLASS_NAMES,
                average="weighted",
                zero_division=0,
            )
        )

        print(
            f"Stacking fold {fold}: train rows={len(train_idx):,}, "
            f"validation rows={len(valid_idx):,}, channel overlap=0"
        )

    results = {}
    for metric, fold_scores in score_lists.items():
        results[metric] = {
            "mean": float(np.mean(fold_scores)),
            "std": float(np.std(fold_scores, ddof=1)),
            "fold_scores": [float(value) for value in fold_scores],
        }
        print(
            f"{metric}: {results[metric]['mean']:.4f} "
            f"+/- {results[metric]['std']:.4f}"
        )

    return results


def evaluate_all_models_group_cv(X_train, y_train, groups_train):
    print()
    print("========== STRATIFIED GROUP 5-FOLD CV - ALL MODELS ==========")

    # Standard models can use cross_validate directly with groups.
    cv_models = {
        name: factory()
        for name, factory in ALL_MODEL_FACTORIES.items()
        if name != "Stacking"
    }

    results = run_cross_validation(
        models=cv_models,
        X_train=X_train,
        y_train=y_train,
        groups=groups_train,
        n_splits=CV_SPLITS,
    )

    # Stacking needs explicit group-aware OOF splits within each outer fold.
    results["Stacking"] = evaluate_group_aware_stacking_cv(
        X_train=X_train,
        y_train=y_train,
        groups_train=groups_train,
        n_splits=CV_SPLITS,
    )

    return results



def log_group_holdout_diagnostics(
    model_name,
    model,
    X_test,
    y_test,
    run_id,
):
    """Print and attach holdout confusion matrix/report to the model's MLflow run."""
    labels = list(CLASS_NAMES)
    predictions = model.predict(X_test)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )
    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in labels],
        columns=[f"Predicted {label}" for label in labels],
    )

    report_text = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=labels,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    print(f"\n========== GROUP HOLDOUT CONFUSION MATRIX: {model_name} ==========")
    print(matrix_df.to_string())
    print(f"\n========== GROUP HOLDOUT CLASSIFICATION REPORT: {model_name} ==========")
    print(report_text)

    model_slug = model_name.lower().replace(" ", "_")
    artifact_dir = f"evaluation/diagnostics/{model_slug}"

    def log_artifacts():
        mlflow.set_tags({
            "diagnostics": "group_holdout",
            "diagnostics_split": "unseen_channel_holdout",
        })
        mlflow.log_text(
            matrix_df.to_csv(index=True),
            f"{artifact_dir}/confusion_matrix.csv",
        )
        mlflow.log_dict(
            {
                "labels": labels,
                "matrix": matrix.tolist(),
                "rows": "actual",
                "columns": "predicted",
            },
            f"{artifact_dir}/confusion_matrix.json",
        )
        mlflow.log_text(
            report_text,
            f"{artifact_dir}/classification_report.txt",
        )
        mlflow.log_dict(
            report_dict,
            f"{artifact_dir}/classification_report.json",
        )

    if run_id:
        # Resume the model's existing run so diagnostics stay beside its model.
        with mlflow.start_run(run_id=run_id):
            log_artifacts()
    else:
        # Diagnostics-only mode calls this helper inside an active MLflow run.
        log_artifacts()

    print(f"MLflow diagnostics: {artifact_dir}")


def train_and_log_group_models(
    X_train,
    X_test,
    y_train,
    y_test,
    groups_train,
    thresholds,
    row_counts,
    cv_results,
):
    results = []

    for name, factory in ALL_MODEL_FACTORIES.items():
        print()
        print("=" * 60)
        print(f"GROUP VALIDATION - TRAINING MODEL: {name}")
        print("=" * 60)

        if name == "Stacking":
            model = build_stacking(
                y_train=y_train,
                groups=groups_train,
                n_splits=CV_SPLITS,
            )
        else:
            model = factory()

        model.fit(X_train, y_train)

        evaluation = evaluate_model(
            model=model,
            X_test=X_test,
            y_test=y_test,
        )

        model_cv = cv_results[name]

        params = {
            **MODEL_PARAMS[name],
            "evaluation_protocol": "stratified_group_holdout_80_20",
            "group_column": GROUP_COLUMN,
            "evaluation_cv": "StratifiedGroupKFold",
            "stacking_internal_cv": (
                "StratifiedGroupKFold (group-aware OOF)"
                if name == "Stacking"
                else "Not applicable"
            ),
            "feature_policy": "metadata_only_no_views_likes_comments",
            "target_definition": "train_set_terciles",
        }

        logged = log_model_run(
            run_name=f"Group_{name.replace(' ', '')}_Engagement_Tier",
            model_name=name,
            model=model,
            X_train=X_train,
            X_test=X_test,
            evaluation=evaluation,
            params=params,
            thresholds=thresholds,
            row_counts=row_counts,
            cv_results=model_cv,
            experiment_name=GROUP_EXPERIMENT,
        )

        # Detailed class-level diagnostics for the two leading candidates.
        if name in {"Random Forest", "Stacking"}:
            log_group_holdout_diagnostics(
                model_name=name,
                model=model,
                X_test=X_test,
                y_test=y_test,
                run_id=logged["run_id"],
            )

        metrics = evaluation["metrics"]
        results.append({
            "model": name,
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "f1_weighted": metrics["f1_weighted"],
            "cv_f1_macro_mean": model_cv["f1_macro"]["mean"],
            "cv_f1_macro_std": model_cv["f1_macro"]["std"],
            "run_id": logged["run_id"],
            "model_uri": logged["model_uri"],
        })

    return results


def log_group_comparison(results):
    leaderboard = pd.DataFrame(results).sort_values(
        by=["f1_macro", "balanced_accuracy"],
        ascending=False,
    ).reset_index(drop=True)

    display_columns = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
        "f1_weighted",
        "cv_f1_macro_mean",
        "cv_f1_macro_std",
    ]

    print("\n========== GROUP VALIDATION MODEL COMPARISON ==========")
    print(
        leaderboard[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    mlflow.set_experiment(GROUP_EXPERIMENT)

    with mlflow.start_run(run_name="Group_Validation_Model_Comparison"):
        mlflow.set_tags({
            "task": "engagement_tier_model_comparison",
            "evaluation": "unseen_channel_group_holdout",
            "group_column": GROUP_COLUMN,
        })
        mlflow.log_text(
            leaderboard.to_csv(index=False),
            "evaluation/group_model_comparison.csv",
        )
        mlflow.log_dict(
            {"models": results},
            "evaluation/group_model_comparison.json",
        )

    best = leaderboard.iloc[0]
    print("\n========== TOP GROUP HOLDOUT CANDIDATE ==========")
    print(f"Model: {best['model']}")
    print(f"Macro F1: {best['f1_macro']:.4f}")
    print(f"Balanced Accuracy: {best['balanced_accuracy']:.4f}")
    print(f"MLflow URI: {best['model_uri']}")
    print("No model is automatically promoted to Prediction API.")

    return leaderboard



def run_group_holdout_diagnostics_only():
    """Train only RF and Stacking on the existing group split; skip all CV."""
    print("\nYOUTUBE ENGAGEMENT GROUP HOLDOUT DIAGNOSTICS ONLY")
    configure_mlflow(experiment_name=GROUP_EXPERIMENT)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        thresholds,
        row_counts,
    ) = prepare_group_train_test()

    for name in ("Random Forest", "Stacking"):
        print("\n" + "=" * 60)
        print(f"GROUP HOLDOUT DIAGNOSTICS ONLY: {name}")
        print("=" * 60)

        if name == "Stacking":
            model = build_stacking(
                y_train=y_train,
                groups=groups_train,
                n_splits=CV_SPLITS,
            )
        else:
            model = ALL_MODEL_FACTORIES[name]()

        model.fit(X_train, y_train)
        evaluation = evaluate_model(
            model=model,
            X_test=X_test,
            y_test=y_test,
        )

        run_name = f"Group_{name.replace(' ', '')}_Holdout_Diagnostics_Only"
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tags({
                "task": "engagement_tier_diagnostics",
                "evaluation": "unseen_channel_group_holdout",
                "group_column": GROUP_COLUMN,
                "diagnostics_only": "true",
            })
            mlflow.log_params({
                "model_name": name,
                "evaluation_protocol": "stratified_group_holdout_80_20",
                "target_definition": "train_set_terciles",
                "low_threshold": float(thresholds["low"]),
                "high_threshold": float(thresholds["high"]),
                "rows_train": row_counts["rows_train"],
                "rows_test": row_counts["rows_test"],
            })
            metrics = evaluation["metrics"]
            mlflow.log_metrics({
                key: float(value)
                for key, value in metrics.items()
                if np.isscalar(value)
            })
            log_group_holdout_diagnostics(
                model_name=name,
                model=model,
                X_test=X_test,
                y_test=y_test,
                run_id=None,
            )

    print("\nGROUP HOLDOUT DIAGNOSTICS ONLY: SUCCESS")


def main():
    if "--diagnostics-only" in sys.argv[1:]:
        run_group_holdout_diagnostics_only()
        return

    print("\nYOUTUBE ENGAGEMENT GROUP VALIDATION PIPELINE")

    configure_mlflow(experiment_name=GROUP_EXPERIMENT)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        thresholds,
        row_counts,
    ) = prepare_group_train_test()

    cv_results = evaluate_all_models_group_cv(
        X_train,
        y_train,
        groups_train,
    )

    results = train_and_log_group_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        groups_train=groups_train,
        thresholds=thresholds,
        row_counts=row_counts,
        cv_results=cv_results,
    )

    log_group_comparison(results)
    print("\nGROUP VALIDATION PIPELINE: SUCCESS")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"\nGROUP VALIDATION PIPELINE: FAILED - {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
