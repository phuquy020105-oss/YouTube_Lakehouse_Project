"""Train the final Random Forest Full V2 model on all eligible Gold rows."""
from __future__ import annotations

import json
from pathlib import Path

from mlflow.models import infer_signature

from src.ml.data.load_data import fetch_gold_data
from src.ml.data.preprocessing import (
    CLASS_NAMES,
    RAW_FEATURES,
    get_tier_thresholds,
    make_tiers,
    prepare_data,
)
from src.ml.models.random_forest import build_random_forest
from src.ml.tracking.mlflow_tracking import configure_mlflow

FINAL_EXPERIMENT = "YouTube_Engagement_Tier_Final"


def main() -> None:
    mlflow = configure_mlflow(experiment_name=FINAL_EXPERIMENT)

    print("\n========== LOAD ALL GOLD DATA ==========")
    raw = fetch_gold_data()
    data = prepare_data(raw)

    low_threshold, high_threshold = get_tier_thresholds(
        data["engagement_rate"]
    )
    y = make_tiers(
        data["engagement_rate"], low_threshold, high_threshold
    ).reset_index(drop=True)
    X = data.loc[:, RAW_FEATURES].reset_index(drop=True)

    print(f"Training rows: {len(X):,}")
    print(f"Unique channels: {data['channel_id'].nunique():,}")
    print(f"Features: {len(RAW_FEATURES)}")
    print(f"Global Low threshold: {low_threshold:.6f}")
    print(f"Global High threshold: {high_threshold:.6f}")
    print("Class distribution:")
    print(y.value_counts().reindex(CLASS_NAMES).to_string())

    model = build_random_forest()
    print("\nFitting Random Forest Full V2 on all eligible Gold rows...")
    model.fit(X, y)

    # Signature contains the V2 RAW_FEATURES columns expected by the API.
    input_example = X.head(5).copy()
    output_example = model.predict(input_example)
    signature = infer_signature(input_example, output_example)

    params = {
        "model": "RandomForestClassifier",
        "n_estimators": 120,
        "max_depth": 16,
        "min_samples_leaf": 3,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
        "random_state": 42,
        "feature_profile": "full_v2",
        "feature_count": len(RAW_FEATURES),
        "evaluation_reference": "Group Holdout + StratifiedGroupKFold 5-fold",
        "fit_scope": "all_eligible_gold_rows_after_model_selection",
        "target_definition": "global_train_terciles",
    }

    metadata = {
        "model_name": "YouTube Engagement Tier Random Forest Full V2",
        "feature_profile": "full_v2",
        "feature_columns": RAW_FEATURES,
        "classes": CLASS_NAMES,
        "target": "engagement_rate",
        "target_definition": "global_train_terciles",
        "thresholds": {
            "low_max_inclusive": low_threshold,
            "medium_max_inclusive": high_threshold,
            "high_min_exclusive": high_threshold,
        },
        "training_rows": int(len(X)),
        "unique_channels": int(data["channel_id"].nunique()),
        "data_source": "Trino Delta Lake Gold",
        "leakage_policy": "views, likes, comments and engagement_rate excluded from input features",
        "note": "No holdout metrics are reported for this final all-data fit. Model quality is documented by the separate group validation experiments.",
    }

    with mlflow.start_run(run_name="RandomForest_FullV2_Final") as run:
        mlflow.set_tags({
            "task": "engagement_tier_classification",
            "model_name": "Random Forest",
            "model_stage": "final_training_candidate",
            "feature_profile": "full_v2",
            "data_source": "Trino Delta Lake Gold",
            "validation_protocol": "group_holdout_and_stratified_group_5_fold",
            "leakage_policy": "views_likes_comments_engagement_rate_excluded_from_features",
        })
        mlflow.log_params(params)
        mlflow.log_params({
            "low_tier_threshold": low_threshold,
            "high_tier_threshold": high_threshold,
            "training_rows": len(X),
            "unique_channels": int(data["channel_id"].nunique()),
        })
        mlflow.log_dict(metadata, "model_metadata.json")
        mlflow.log_dict(
            {
                "class_counts": {
                    str(k): int(v)
                    for k, v in y.value_counts().reindex(CLASS_NAMES).items()
                },
                "class_proportions": {
                    str(k): float(v)
                    for k, v in y.value_counts(normalize=True).reindex(CLASS_NAMES).items()
                },
            },
            "training_data/class_distribution.json",
        )

        # Record the exact single shared preprocessing source for reproducibility.
        preprocessing_path = Path("src/ml/data/preprocessing.py")
        if preprocessing_path.exists():
            mlflow.log_artifact(str(preprocessing_path), artifact_path="code")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="youtube_engagement_tier_model",
            signature=signature,
            input_example=input_example,
            serialization_format="cloudpickle",
        )

        model_uri = getattr(model_info, "model_uri", None)
        print("\n========== FINAL MODEL LOGGED ==========")
        print(f"MLflow run ID: {run.info.run_id}")
        print(f"MLflow model URI: {model_uri}")
        print("No in-sample accuracy is presented as validation performance.")

    print("\nFINAL MODEL TRAINING: SUCCESS")
    print("Copy the exact MLflow model URI into compose.prediction.yml only after verifying it can be loaded.")


if __name__ == "__main__":
    main()
