"""Evaluate category-level errors across Group 5-Fold CV.

Uses the existing outer Group Holdout protocol: category CV runs only on the
outer training partition, leaving the reserved group holdout untouched.
The model and preprocessing are the existing Random Forest + full_v2 pipeline.
"""

from __future__ import annotations

import json

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.ml.data.preprocessing import CLASS_NAMES, RANDOM_STATE
from src.ml.evaluate_group_validation import prepare_group_train_test
from src.ml.models.random_forest import build_random_forest
from src.ml.tracking.mlflow_tracking import configure_mlflow
from src.ml.train_model import CV_SPLITS

EXPERIMENT_NAME = "YouTube_Engagement_Category_Stratified_Group_CV"
GROUP_COLUMN = "channel_id"
CATEGORY_COLUMN = "category_name"


def _score_subset(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Calculate fixed-label metrics for one category/fold subset."""
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)

    return {
        "rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0,
            )
        ),
        "low_recall": float(report["Low"]["recall"]),
        "medium_recall": float(report["Medium"]["recall"]),
        "high_recall": float(report["High"]["recall"]),
        "medium_support": int(report["Medium"]["support"]),
        "medium_to_low": int(matrix[1, 0]),
        "medium_to_high": int(matrix[1, 2]),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }


def main() -> None:
    print("\nYOUTUBE ENGAGEMENT CATEGORY-LEVEL GROUP CV")
    print("Model: Random Forest | Feature profile: full_v2")
    print("Validation: StratifiedGroupKFold stratified by Category x Tier")

    configure_mlflow(experiment_name=EXPERIMENT_NAME)
    print(f"MLflow URI: {mlflow.get_tracking_uri()}")
    print(f"MLflow experiment: {EXPERIMENT_NAME}")

    (
        X_train,
        _X_test,
        y_train,
        _y_test,
        groups_train,
        thresholds,
        row_counts,
    ) = prepare_group_train_test()

    categories = sorted(X_train[CATEGORY_COLUMN].fillna("Unknown").astype(str).unique())
    # Stratify on the joint Category x global-tier label so each fold
    # tries to preserve both dimensions while keeping channels disjoint.
    category_strata = (
        X_train[CATEGORY_COLUMN].fillna("Unknown").astype(str)
        + "::"
        + y_train.astype(str)
    )
    print("\nCategory-tier strata counts:")
    print(category_strata.value_counts().sort_index().to_string())

    splitter = StratifiedGroupKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_records: list[dict] = []
    pooled_records: list[dict] = []
    all_reports: dict = {}
    all_matrices: dict = {}

    with mlflow.start_run(run_name="RF_Category_Group_CV") as parent_run:
        mlflow.set_tags({
            "task": "category_level_error_analysis",
            "model": "RandomForestClassifier",
            "feature_profile": "full_v2",
            "validation": "StratifiedGroupKFold_Category_x_Tier",
            "group_column": GROUP_COLUMN,
            "scope": "outer_training_partition_only",
        })
        mlflow.log_params({
            "cv_splits": CV_SPLITS,
            "random_state": RANDOM_STATE,
            "train_rows": len(X_train),
            "train_channels": groups_train.nunique(),
            "outer_holdout_rows": row_counts["rows_test"],
            "low_threshold": thresholds["low"],
            "high_threshold": thresholds["high"],
            "feature_profile": "full_v2",
            "stratification_label": "category_name + global_engagement_tier",
        })

        print("\n========== CATEGORY GROUP CV FOLDS ==========")
        for fold, (train_idx, valid_idx) in enumerate(
            splitter.split(X_train, category_strata, groups=groups_train), start=1
        ):
            fold_train_groups = set(groups_train.iloc[train_idx])
            fold_valid_groups = set(groups_train.iloc[valid_idx])
            overlap = fold_train_groups.intersection(fold_valid_groups)
            if overlap:
                raise RuntimeError(
                    f"Fold {fold} has {len(overlap)} overlapping channels."
                )

            X_fold_train = X_train.iloc[train_idx].reset_index(drop=True)
            X_fold_valid = X_train.iloc[valid_idx].reset_index(drop=True)
            y_fold_train = y_train.iloc[train_idx].reset_index(drop=True)
            y_fold_valid = y_train.iloc[valid_idx].reset_index(drop=True)

            model = build_random_forest()
            model.fit(X_fold_train, y_fold_train)
            predictions = model.predict(X_fold_valid)

            valid_categories = (
                X_fold_valid[CATEGORY_COLUMN].fillna("Unknown").astype(str)
            )
            print(
                f"Fold {fold}: train={len(train_idx):,}, "
                f"validation={len(valid_idx):,}, "
                f"train_channels={len(fold_train_groups):,}, "
                f"validation_channels={len(fold_valid_groups):,}, "
                "channel_overlap=0"
            )
            fold_tier_counts = pd.crosstab(
                valid_categories, y_fold_valid, dropna=False
            ).reindex(columns=CLASS_NAMES, fill_value=0)
            print(f"Fold {fold} validation Category x Tier counts:")
            print(fold_tier_counts.to_string())

            fold_frame = pd.DataFrame({
                "category": valid_categories.to_numpy(),
                "y_true": y_fold_valid.to_numpy(),
                "y_pred": predictions,
                "fold": fold,
            })
            pooled_records.append(fold_frame)

            for category in categories:
                mask = valid_categories.eq(category).to_numpy()
                if not mask.any():
                    continue
                scored = _score_subset(
                    y_fold_valid.loc[mask].reset_index(drop=True),
                    predictions[mask],
                )
                fold_records.append({
                    "fold": fold,
                    "category": category,
                    **{
                        key: value
                        for key, value in scored.items()
                        if key not in {
                            "classification_report",
                            "confusion_matrix",
                        }
                    },
                })

        oof = pd.concat(pooled_records, ignore_index=True)
        fold_scores = pd.DataFrame(fold_records)
        summary_rows = []

        print("\n========== CATEGORY-LEVEL OOF RESULTS ==========")
        for category in categories:
            subset = oof[oof["category"] == category]
            if subset.empty:
                continue
            scored = _score_subset(subset["y_true"], subset["y_pred"].to_numpy())

            category_fold_scores = fold_scores[
                fold_scores["category"] == category
            ]
            summary_rows.append({
                "category": category,
                "rows": scored["rows"],
                "accuracy_oof": scored["accuracy"],
                "balanced_accuracy_oof": scored["balanced_accuracy"],
                "f1_macro_oof": scored["f1_macro"],
                "fold_f1_macro_mean": float(
                    category_fold_scores["f1_macro"].mean()
                ),
                "fold_f1_macro_std": float(
                    category_fold_scores["f1_macro"].std(ddof=1)
                ),
                "low_recall_oof": scored["low_recall"],
                "medium_recall_oof": scored["medium_recall"],
                "high_recall_oof": scored["high_recall"],
                "medium_support": scored["medium_support"],
                "medium_to_low": scored["medium_to_low"],
                "medium_to_high": scored["medium_to_high"],
            })

            all_reports[category] = scored["classification_report"]
            all_matrices[category] = {
                "labels": CLASS_NAMES,
                "matrix": scored["confusion_matrix"],
            }

            print("\n" + "=" * 68)
            print(f"CATEGORY: {category} | OOF rows={scored['rows']:,}")
            print(
                f"Accuracy: {scored['accuracy']:.4f} | "
                f"Balanced accuracy: {scored['balanced_accuracy']:.4f} | "
                f"Macro-F1: {scored['f1_macro']:.4f}"
            )
            print(
                "Fold Macro-F1: "
                f"{category_fold_scores['f1_macro'].mean():.4f} +/- "
                f"{category_fold_scores['f1_macro'].std(ddof=1):.4f}"
            )
            print(
                f"Medium recall: {scored['medium_recall']:.4f} | "
                f"Medium -> Low: {scored['medium_to_low']} | "
                f"Medium -> High: {scored['medium_to_high']}"
            )
            print("Classification report:")
            print(pd.DataFrame(scored["classification_report"]).T.round(4))
            print("Confusion matrix (actual rows, predicted columns):")
            print(pd.DataFrame(
                scored["confusion_matrix"],
                index=[f"Actual {label}" for label in CLASS_NAMES],
                columns=[f"Predicted {label}" for label in CLASS_NAMES],
            ))

        summary = pd.DataFrame(summary_rows).sort_values(
            "f1_macro_oof", ascending=False
        )

        print("\n========== CATEGORY GROUP CV SUMMARY ==========")
        print(summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        ))

        print("\n========== PER-FOLD CATEGORY MACRO-F1 ==========")
        print(fold_scores[["fold", "category", "rows", "f1_macro", "medium_recall"]]
              .sort_values(["category", "fold"])
              .to_string(index=False, float_format=lambda value: f"{value:.4f}"))

        mlflow.log_text(
            summary.to_csv(index=False),
            "evaluation/category_group_cv_summary.csv",
        )
        mlflow.log_text(
            fold_scores.to_csv(index=False),
            "evaluation/category_group_cv_fold_scores.csv",
        )
        mlflow.log_dict(
            all_reports,
            "evaluation/category_group_cv_classification_reports.json",
        )
        mlflow.log_dict(
            all_matrices,
            "evaluation/category_group_cv_confusion_matrices.json",
        )

        metric_payload = {}
        for _, row in summary.iterrows():
            safe_category = str(row["category"]).lower().replace(" ", "_")
            metric_payload[f"{safe_category}_f1_macro_oof"] = float(row["f1_macro_oof"])
            metric_payload[f"{safe_category}_medium_recall_oof"] = float(row["medium_recall_oof"])
        mlflow.log_metrics(metric_payload)

    print("\nCATEGORY-STRATIFIED GROUP CV: SUCCESS")
    print(f"MLflow parent run: {parent_run.info.run_id}")
    print(f"MLflow experiment: {EXPERIMENT_NAME}")


if __name__ == "__main__":
    main()
