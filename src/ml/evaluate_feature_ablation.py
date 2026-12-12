"""Run controlled Group 5-Fold feature ablation for Random Forest."""

from __future__ import annotations

import json

import mlflow
import pandas as pd

from src.ml.data.preprocessing import (
    FEATURE_PROFILES,
    build_preprocessor,
)
from src.ml.evaluate_group_validation import prepare_group_train_test
from src.ml.evaluation.cross_validation import run_cross_validation
from src.ml.evaluation.metrics import evaluate_model
from src.ml.models.random_forest import build_random_forest
from src.ml.tracking.mlflow_tracking import configure_mlflow
from src.ml.train_model import CV_SPLITS

EXPERIMENT_NAME = "YouTube_Engagement_Tier_Feature_Ablation"


def _new_model(feature_profile: str):
    """Create the same Random Forest with only preprocessing profile changed."""
    model = build_random_forest()
    model.set_params(
        preprocessor=build_preprocessor(feature_profile=feature_profile)
    )
    return model


def main():
    print("\nYOUTUBE ENGAGEMENT FEATURE ABLATION")
    print("Model: Random Forest")
    print("Validation: StratifiedGroupKFold")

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

    results = []

    with mlflow.start_run(run_name="RF_Feature_Ablation_Comparison") as parent:
        mlflow.set_tags({
            "task": "youtube_engagement_feature_ablation",
            "model": "RandomForestClassifier",
            "validation": "StratifiedGroupKFold_5",
            "group_column": "channel_id",
        })
        mlflow.log_params({
            "cv_splits": CV_SPLITS,
            "train_rows": len(X_train),
            "holdout_rows": len(X_test),
            "train_channels": groups_train.nunique(),
            "target_low_threshold": thresholds["low"],
            "target_high_threshold": thresholds["high"],
        })

        for profile, description in FEATURE_PROFILES.items():
            print("\n" + "=" * 68)
            print(f"FEATURE PROFILE: {profile}")
            print(description)
            print("=" * 68)

            cv_model = _new_model(profile)
            cv_result = run_cross_validation(
                models={"Random Forest": cv_model},
                X_train=X_train,
                y_train=y_train,
                groups=groups_train,
                n_splits=CV_SPLITS,
            )["Random Forest"]

            holdout_model = _new_model(profile)
            holdout_model.fit(X_train, y_train)
            holdout = evaluate_model(holdout_model, X_test, y_test)

            record = {
                "feature_profile": profile,
                "cv_f1_macro_mean": cv_result["f1_macro"]["mean"],
                "cv_f1_macro_std": cv_result["f1_macro"]["std"],
                "cv_balanced_accuracy_mean": cv_result["balanced_accuracy"]["mean"],
                "holdout_f1_macro": holdout["metrics"]["f1_macro"],
                "holdout_balanced_accuracy": holdout["metrics"]["balanced_accuracy"],
                "holdout_accuracy": holdout["metrics"]["accuracy"],
                "holdout_report": holdout["classification_report"],
                "holdout_confusion_matrix": holdout["confusion_matrix"],
            }
            results.append(record)

            print(
                "Group CV Macro-F1: "
                f"{record['cv_f1_macro_mean']:.4f} "
                f"+/- {record['cv_f1_macro_std']:.4f}"
            )
            print(
                "Group Holdout Macro-F1: "
                f"{record['holdout_f1_macro']:.4f}"
            )
            print("Holdout classification report:")
            print(pd.DataFrame(holdout["classification_report"]).T.round(4))
            print("Holdout confusion matrix (actual rows, predicted columns):")
            print(pd.DataFrame(
                holdout["confusion_matrix"],
                index=[f"Actual {name}" for name in ["Low", "Medium", "High"]],
                columns=[f"Predicted {name}" for name in ["Low", "Medium", "High"]],
            ))

            with mlflow.start_run(
                run_name=f"RF_{profile}", nested=True
            ):
                mlflow.set_tag("feature_profile", profile)
                mlflow.log_param("feature_description", description)
                mlflow.log_metrics({
                    "cv_f1_macro_mean": record["cv_f1_macro_mean"],
                    "cv_f1_macro_std": record["cv_f1_macro_std"],
                    "cv_balanced_accuracy_mean": record["cv_balanced_accuracy_mean"],
                    "holdout_f1_macro": record["holdout_f1_macro"],
                    "holdout_balanced_accuracy": record["holdout_balanced_accuracy"],
                    "holdout_accuracy": record["holdout_accuracy"],
                })
                mlflow.log_text(
                    pd.DataFrame(holdout["classification_report"]).T.to_csv(),
                    "evaluation/classification_report.csv",
                )
                mlflow.log_text(
                    json.dumps({
                        "class_names": holdout["class_names"],
                        "confusion_matrix": holdout["confusion_matrix"],
                    }, indent=2),
                    "evaluation/confusion_matrix.json",
                )

        summary = pd.DataFrame([
            {key: value for key, value in item.items()
             if key not in {"holdout_report", "holdout_confusion_matrix"}}
            for item in results
        ]).sort_values("cv_f1_macro_mean", ascending=False)

        print("\n========== FEATURE ABLATION SUMMARY ==========")
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        mlflow.log_text(
            summary.to_csv(index=False),
            "evaluation/feature_ablation_summary.csv",
        )
        mlflow.log_dict(
            {"results": results},
            "evaluation/feature_ablation_full_results.json",
        )

    print("\nFEATURE ABLATION: SUCCESS")
    print(f"MLflow parent run: {parent.info.run_id}")


if __name__ == "__main__":
    main()
