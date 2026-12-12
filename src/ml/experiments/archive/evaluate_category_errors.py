"""Analyze Random Forest V2 errors by YouTube category on group holdout."""

from __future__ import annotations

import json

import mlflow
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.ml.data.preprocessing import CLASS_NAMES
from src.ml.evaluate_group_validation import prepare_group_train_test
from src.ml.models.random_forest import build_random_forest
from src.ml.tracking.mlflow_tracking import configure_mlflow

EXPERIMENT_NAME = "YouTube_Engagement_Category_Error_Analysis"
CATEGORY_COLUMN = "category_name"


def _evaluate_subset(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Return consistent metrics, including all three target classes."""
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)

    medium_mask = y_true.astype(str).eq("Medium")
    medium_total = int(medium_mask.sum())
    medium_pred = y_pred.loc[medium_mask].astype(str)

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
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "medium_support": medium_total,
        "medium_recall": (
            float(medium_pred.eq("Medium").sum() / medium_total)
            if medium_total
            else 0.0
        ),
        "medium_to_low": int(medium_pred.eq("Low").sum()),
        "medium_to_high": int(medium_pred.eq("High").sum()),
    }


def main() -> None:
    print("\nYOUTUBE ENGAGEMENT CATEGORY-LEVEL ERROR ANALYSIS")
    print("Model: Random Forest | Feature profile: full_v2")
    print("Validation: same StratifiedGroupKFold holdout as Group Validation")

    configure_mlflow(experiment_name=EXPERIMENT_NAME)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        thresholds,
        row_counts,
    ) = prepare_group_train_test()

    if CATEGORY_COLUMN not in X_test.columns:
        raise ValueError(
            f"{CATEGORY_COLUMN!r} is missing from X_test. "
            "Check RAW_FEATURES and fetch_gold_data()."
        )

    # Category is retained as an input feature, but metrics are grouped by
    # its observed value only after predictions have been generated.
    model = build_random_forest()
    model.fit(X_train, y_train)
    predictions = pd.Series(
        model.predict(X_test), index=X_test.index, name="prediction"
    )
    categories = X_test[CATEGORY_COLUMN].fillna("Unknown").astype(str)

    overall = _evaluate_subset(y_test, predictions)
    print("\n========== OVERALL GROUP HOLDOUT ==========")
    print(
        f"Rows: {overall['rows']:,} | "
        f"Accuracy: {overall['accuracy']:.4f} | "
        f"Macro-F1: {overall['f1_macro']:.4f}"
    )
    print(
        "Medium recall: "
        f"{overall['medium_recall']:.4f} "
        f"({overall['medium_support']:,} actual Medium rows)"
    )

    rows: list[dict] = []
    full_results: dict[str, dict] = {}

    with mlflow.start_run(run_name="RF_Category_Error_Analysis") as run:
        mlflow.set_tags({
            "task": "youtube_engagement_category_error_analysis",
            "model": "RandomForestClassifier",
            "feature_profile": "full_v2",
            "validation": "stratified_group_holdout_80_20",
            "group_column": "channel_id",
        })
        mlflow.log_params({
            "train_rows": len(X_train),
            "holdout_rows": len(X_test),
            "train_channels": groups_train.nunique(),
            "low_threshold": thresholds["low"],
            "high_threshold": thresholds["high"],
        })
        mlflow.log_metrics({
            "overall_accuracy": overall["accuracy"],
            "overall_balanced_accuracy": overall["balanced_accuracy"],
            "overall_f1_macro": overall["f1_macro"],
            "overall_medium_recall": overall["medium_recall"],
        })

        for category in sorted(categories.unique()):
            mask = categories.eq(category)
            y_category = y_test.loc[mask]
            pred_category = predictions.loc[mask]
            result = _evaluate_subset(y_category, pred_category)
            full_results[category] = result

            report = pd.DataFrame(result["classification_report"]).T
            matrix = pd.DataFrame(
                result["confusion_matrix"],
                index=[f"Actual {name}" for name in CLASS_NAMES],
                columns=[f"Predicted {name}" for name in CLASS_NAMES],
            )

            print("\n" + "=" * 68)
            print(f"CATEGORY: {category} | rows={result['rows']:,}")
            print("=" * 68)
            print(
                f"Accuracy: {result['accuracy']:.4f} | "
                f"Balanced accuracy: {result['balanced_accuracy']:.4f} | "
                f"Macro-F1: {result['f1_macro']:.4f}"
            )
            print(
                f"Medium recall: {result['medium_recall']:.4f} | "
                f"Medium -> Low: {result['medium_to_low']:,} | "
                f"Medium -> High: {result['medium_to_high']:,}"
            )
            print("Classification report:")
            print(report.round(4).to_string())
            print("Confusion matrix (actual rows, predicted columns):")
            print(matrix.to_string())

            rows.append({
                "category": category,
                "rows": result["rows"],
                "accuracy": result["accuracy"],
                "balanced_accuracy": result["balanced_accuracy"],
                "f1_macro": result["f1_macro"],
                "low_recall": result["classification_report"]["Low"]["recall"],
                "medium_recall": result["medium_recall"],
                "high_recall": result["classification_report"]["High"]["recall"],
                "medium_support": result["medium_support"],
                "medium_to_low": result["medium_to_low"],
                "medium_to_high": result["medium_to_high"],
            })

            mlflow.log_text(
                report.to_csv(),
                f"evaluation/by_category/{category}/classification_report.csv",
            )
            mlflow.log_text(
                matrix.to_csv(),
                f"evaluation/by_category/{category}/confusion_matrix.csv",
            )

        summary = pd.DataFrame(rows).sort_values("category")
        print("\n========== CATEGORY ERROR SUMMARY ==========")
        print(summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        ))

        mlflow.log_text(
            summary.to_csv(index=False),
            "evaluation/category_error_summary.csv",
        )
        mlflow.log_text(
            json.dumps({
                "overall": overall,
                "by_category": full_results,
                "row_counts": row_counts,
                "class_names": CLASS_NAMES,
            }, indent=2),
            "evaluation/category_error_full_results.json",
        )

        print(f"\nMLflow run ID: {run.info.run_id}")

    print("\nCATEGORY ERROR ANALYSIS: SUCCESS")


if __name__ == "__main__":
    main()
