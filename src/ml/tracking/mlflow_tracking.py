import os


MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://mlflow:5000",
)

MLFLOW_EXPERIMENT = os.getenv(
    "MLFLOW_EXPERIMENT",
    "YouTube_Engagement_Tier_Classification",
)


def configure_mlflow(experiment_name=None):
    """Configure MLflow tracking and MinIO artifact storage."""

    import mlflow

    minio_user = os.getenv("MINIO_ROOT_USER")
    minio_password = os.getenv("MINIO_ROOT_PASSWORD")

    if not minio_user or not minio_password:
        raise EnvironmentError(
            "Missing MINIO_ROOT_USER or MINIO_ROOT_PASSWORD."
        )

    os.environ["AWS_ACCESS_KEY_ID"] = minio_user
    os.environ["AWS_SECRET_ACCESS_KEY"] = minio_password
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
    os.environ.setdefault(
        "MLFLOW_S3_ENDPOINT_URL",
        "http://minio:9000",
    )
    os.environ.setdefault("MLFLOW_S3_IGNORE_TLS", "true")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    selected_experiment = experiment_name or MLFLOW_EXPERIMENT
    mlflow.set_experiment(selected_experiment)

    print(f"MLflow URI: {MLFLOW_TRACKING_URI}", flush=True)
    print(f"MLflow experiment: {selected_experiment}", flush=True)

    return mlflow


def log_model_run(
    run_name,
    model_name,
    model,
    X_train,
    X_test,
    evaluation,
    params,
    thresholds,
    row_counts,
    cv_results=None,
    experiment_name=None,
):
    """Log model, metrics and evaluation artifacts to MLflow."""

    import json

    from mlflow.models import infer_signature

    mlflow = configure_mlflow(experiment_name=experiment_name)

    metrics = dict(evaluation["metrics"])

    metrics.update({
        key: float(value)
        for key, value in row_counts.items()
    })

    cv_metrics = {}

    if cv_results:
        for metric, values in cv_results.items():
            cv_metrics[f"cv_{metric}_mean"] = values["mean"]
            cv_metrics[f"cv_{metric}_std"] = values["std"]

    metrics.update(cv_metrics)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({
            "model_name": model_name,
            "data_source": "Trino Delta Lake Gold",
            "task": "engagement_tier_classification",
            "target": "engagement_rate",
            "feature_policy": "metadata_only",
            "leakage_policy": (
                "views_likes_comments_excluded_from_features"
            ),
        })

        mlflow.log_params({
            key: str(value)
            for key, value in params.items()
        })

        mlflow.log_params({
            "low_tier_threshold": thresholds["low"],
            "high_tier_threshold": thresholds["high"],
        })

        mlflow.log_metrics(metrics)

        report_json = json.dumps(
            evaluation["classification_report"],
            ensure_ascii=False,
            indent=2,
        )

        mlflow.log_text(
            report_json,
            "evaluation/classification_report.json",
        )

        mlflow.log_dict(
            {
                "labels": evaluation["class_names"],
                "confusion_matrix": evaluation["confusion_matrix"],
                "target_thresholds": thresholds,
            },
            "evaluation/evaluation_details.json",
        )

        if cv_results:
            mlflow.log_dict(
                cv_results,
                "evaluation/cross_validation.json",
            )

        X_example = X_train.head(3)
        X_signature = X_test.head(10)
        predictions = model.predict(X_signature)

        signature = infer_signature(
            X_signature,
            predictions,
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="youtube_engagement_tier_model",
            signature=signature,
            input_example=X_example,
            serialization_format="cloudpickle",
        )

        model_uri = getattr(model_info, "model_uri", None)

        print(f"\nModel: {model_name}", flush=True)
        for key, value in evaluation["metrics"].items():
            print(f"{key}: {value:.4f}", flush=True)

        print(f"MLflow run ID: {run.info.run_id}", flush=True)
        print(f"MLflow model URI: {model_uri}", flush=True)

        return {
            "run_id": run.info.run_id,
            "model_uri": model_uri,
            "metrics": evaluation["metrics"],
        }
