"""Train and compare YouTube engagement-tier classification models."""

from __future__ import annotations

import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from src.ml.data.load_data import fetch_gold_data
from src.ml.data.preprocessing import (
    CLASS_NAMES,
    RANDOM_STATE,
    RAW_FEATURES,
    get_tier_thresholds,
    make_tiers,
    prepare_data,
)

from src.ml.models.random_forest import build_random_forest
from src.ml.models.logistic_regression import build_logistic_regression
from src.ml.models.extra_trees import build_extra_trees
from src.ml.models.stacking import build_stacking

from src.ml.evaluation.metrics import evaluate_model
from src.ml.evaluation.cross_validation import run_cross_validation
from src.ml.tracking.mlflow_tracking import (
    configure_mlflow,
    log_model_run,
)


TEST_SIZE = 0.20
CV_SPLITS = 5


# ============================================================
# 1. MODEL CONFIGURATIONS
# ============================================================

BASE_MODEL_FACTORIES = {
    "Random Forest": build_random_forest,
    "Logistic Regression": build_logistic_regression,
    "Extra Trees": build_extra_trees,
}

ALL_MODEL_FACTORIES = {
    **BASE_MODEL_FACTORIES,
    "Stacking": build_stacking,
}


MODEL_PARAMS = {
    "Random Forest": {
        "model": "RandomForestClassifier",
        "n_estimators": 120,
        "max_depth": 16,
        "min_samples_leaf": 3,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
        "random_state": RANDOM_STATE,
        "n_jobs": 2,
    },
    "Logistic Regression": {
        "model": "LogisticRegression",
        "C": 1.0,
        "max_iter": 5000,
        "tol": 0.001,
        "class_weight": "balanced",
        "solver": "saga",
    },
    "Extra Trees": {
        "model": "ExtraTreesClassifier",
        "n_estimators": 120,
        "max_depth": 16,
        "min_samples_leaf": 3,
        "max_features": "sqrt",
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_jobs": 2,
    },
    "Stacking": {
        "model": "StackingClassifier",
        "base_estimators": "Random Forest, Logistic Regression, Extra Trees",
        "base_logistic_solver": "saga",
        "base_logistic_tol": 0.001,
        "final_estimator": "LogisticRegression",
        "final_estimator_solver": "lbfgs",
        "cv": CV_SPLITS,
        "stack_method": "predict_proba",
        "passthrough": False,
    },
}


# ============================================================
# 2. DATA PREPARATION
# ============================================================

def prepare_train_test():
    print("\n========== LOAD GOLD DATA ==========", flush=True)

    data = prepare_data(fetch_gold_data())

    if len(data) < 100:
        raise ValueError(
            f"Only {len(data)} usable rows. "
            "At least 100 rows are required."
        )

    # Preserve the original 80/20 random split.
    train_df, test_df = train_test_split(
        data,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    # Learn tier boundaries from training data only.
    low_threshold, high_threshold = get_tier_thresholds(
        train_df["engagement_rate"]
    )

    y_train = make_tiers(
        train_df["engagement_rate"],
        low_threshold,
        high_threshold,
    )

    y_test = make_tiers(
        test_df["engagement_rate"],
        low_threshold,
        high_threshold,
    )

    X_train = train_df[RAW_FEATURES].copy()
    X_test = test_df[RAW_FEATURES].copy()

    print("\n========== TARGET THRESHOLDS ==========", flush=True)
    print(f"Low:    <= {low_threshold:.6f}", flush=True)
    print(
        f"Medium: {low_threshold:.6f} < rate <= "
        f"{high_threshold:.6f}",
        flush=True,
    )
    print(f"High:   > {high_threshold:.6f}", flush=True)

    print("\nTraining class distribution:", flush=True)
    print(
        y_train.value_counts().reindex(CLASS_NAMES).to_string(),
        flush=True,
    )

    print("\nTest class distribution:", flush=True)
    print(
        y_test.value_counts().reindex(CLASS_NAMES).to_string(),
        flush=True,
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        {
            "low": low_threshold,
            "high": high_threshold,
        },
        {
            "rows_total": len(data),
            "rows_train": len(train_df),
            "rows_test": len(test_df),
        },
    )


# ============================================================
# 3. BASE MODEL CROSS VALIDATION
# ============================================================

def evaluate_all_models_cv(X_train, y_train):
    print("\n========== STRATIFIED 5-FOLD CV - ALL 4 MODELS ==========", flush=True)

    cv_models = {
        name: factory()
        for name, factory in ALL_MODEL_FACTORIES.items()
    }

    return run_cross_validation(
        models=cv_models,
        X_train=X_train,
        y_train=y_train,
        n_splits=CV_SPLITS,
    )


# ============================================================
# 4. TRAIN, EVALUATE AND LOG ALL MODELS
# ============================================================

def train_and_evaluate_models(
    X_train,
    X_test,
    y_train,
    y_test,
    thresholds,
    row_counts,
    cv_results,
):
    all_results = []

    for name, factory in ALL_MODEL_FACTORIES.items():
        print("\n" + "=" * 60, flush=True)
        print(f"TRAINING MODEL: {name}", flush=True)
        print("=" * 60, flush=True)

        model = factory()

        # Fit using training data only.
        model.fit(X_train, y_train)

        # Evaluate on the same untouched holdout set.
        evaluation = evaluate_model(
            model=model,
            X_test=X_test,
            y_test=y_test,
        )

        # Log CV metrics for all four models.
        model_cv = cv_results.get(name)

        logged = log_model_run(
            run_name=f"{name.replace(' ', '')}_Engagement_Tier",
            model_name=name,
            model=model,
            X_train=X_train,
            X_test=X_test,
            evaluation=evaluation,
            params={
                **MODEL_PARAMS[name],
                "test_size": TEST_SIZE,
                "feature_policy": (
                    "metadata_only_no_views_likes_comments"
                ),
                "target_definition": "train_set_terciles",
            },
            thresholds=thresholds,
            row_counts=row_counts,
            cv_results=model_cv,
        )

        record = {
            "model": name,
            "accuracy": evaluation["metrics"]["accuracy"],
            "balanced_accuracy": (
                evaluation["metrics"]["balanced_accuracy"]
            ),
            "precision_macro": (
                evaluation["metrics"]["precision_macro"]
            ),
            "recall_macro": (
                evaluation["metrics"]["recall_macro"]
            ),
            "f1_macro": evaluation["metrics"]["f1_macro"],
            "f1_weighted": evaluation["metrics"]["f1_weighted"],
            "cv_f1_macro_mean": (
                model_cv["f1_macro"]["mean"]
                if model_cv else None
            ),
            "cv_f1_macro_std": (
                model_cv["f1_macro"]["std"]
                if model_cv else None
            ),
            "run_id": logged["run_id"],
            "model_uri": logged["model_uri"],
        }

        all_results.append(record)

    return all_results


# ============================================================
# 5. MODEL COMPARISON
# ============================================================

def log_comparison(results):
    import mlflow

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(
        by=["f1_macro", "balanced_accuracy"],
        ascending=False,
    ).reset_index(drop=True)

    print("\n========== MODEL COMPARISON ==========", flush=True)

    display_columns = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
        "f1_weighted",
        "cv_f1_macro_mean",
        "cv_f1_macro_std",
    ]

    print(
        leaderboard[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        ),
        flush=True,
    )

    # Save comparison as an MLflow artifact.
    with mlflow.start_run(
        run_name="Model_Comparison_Summary"
    ):
        mlflow.set_tags({
            "task": "engagement_tier_model_comparison",
            "evaluation": "same_holdout_test_set",
        })

        mlflow.log_text(
            leaderboard.to_csv(index=False),
            "evaluation/model_comparison.csv",
        )

        mlflow.log_dict(
            {"models": results},
            "evaluation/model_comparison.json",
        )

    best = leaderboard.iloc[0]

    print("\n========== TOP HOLDOUT CANDIDATE ==========", flush=True)
    print(f"Model: {best['model']}", flush=True)
    print(f"Macro F1: {best['f1_macro']:.4f}", flush=True)
    print(
        f"Balanced Accuracy: {best['balanced_accuracy']:.4f}",
        flush=True,
    )
    print(f"MLflow URI: {best['model_uri']}", flush=True)

    print(
        "\nNOTE: No model is automatically promoted to Prediction API.",
        flush=True,
    )

    return leaderboard


# ============================================================
# 6. MAIN PIPELINE
# ============================================================

def main():
    print("\nYOUTUBE ENGAGEMENT ML PIPELINE", flush=True)

    # Check MLflow and MinIO configuration first.
    configure_mlflow()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        thresholds,
        row_counts,
    ) = prepare_train_test()

    # CV is performed on all four models.
    cv_results = evaluate_all_models_cv(
        X_train,
        y_train,
    )

    # Stacking performs its own internal OOF Stratified K-Fold.
    results = train_and_evaluate_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        thresholds=thresholds,
        row_counts=row_counts,
        cv_results=cv_results,
    )

    log_comparison(results)

    print(
        "\nYOUTUBE ENGAGEMENT ML PIPELINE: SUCCESS",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"\nYOUTUBE ENGAGEMENT ML PIPELINE: FAILED - {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
