"""Train a leakage-aware YouTube engagement-tier classifier from Gold.

The model predicts relative engagement tiers from metadata available in Gold:
video title, channel title, category, and publication-time features.
Views, likes, and comments are intentionally NOT model inputs because they
participate in the calculation of engagement_rate.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from trino.dbapi import connect


# ============================================================
# 1. CONFIGURATION
# ============================================================

TRINO_HOST = os.getenv("TRINO_HOST", "trino")
TRINO_PORT = int(os.getenv("TRINO_PORT", "8080"))
TRINO_USER = os.getenv("TRINO_USER", "youtube-ml")
TRINO_CATALOG = os.getenv("TRINO_CATALOG", "delta")
TRINO_SCHEMA = os.getenv("TRINO_SCHEMA", "gold")

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", "http://mlflow:5000"
)
MLFLOW_EXPERIMENT = os.getenv(
    "MLFLOW_EXPERIMENT", "YouTube_Engagement_Tier_Classification"
)

MINIO_ROOT_USER = os.getenv("MINIO_ROOT_USER")
MINIO_ROOT_PASSWORD = os.getenv("MINIO_ROOT_PASSWORD")

if not MINIO_ROOT_USER or not MINIO_ROOT_PASSWORD:
    raise EnvironmentError(
        "Missing MINIO_ROOT_USER or MINIO_ROOT_PASSWORD. "
        "Pass them through the Airflow DockerOperator environment."
    )

# MLflow's S3 artifact client uses the standard AWS environment variables.
os.environ["AWS_ACCESS_KEY_ID"] = MINIO_ROOT_USER
os.environ["AWS_SECRET_ACCESS_KEY"] = MINIO_ROOT_PASSWORD
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", "http://minio:9000")
os.environ.setdefault("MLFLOW_S3_IGNORE_TLS", "true")

RANDOM_STATE = 42
TEST_SIZE = 0.20
CLASS_NAMES = ["Low", "Medium", "High"]

NUMERIC_FEATURES = [
    "published_year",
    "published_month",
    "published_dayofweek",
    "published_hour",
    "title_char_count",
    "title_word_count",
    "channel_title_char_count",
]
RAW_FEATURES = [
    "title",
    "channel_title",
    "category_name",
    *NUMERIC_FEATURES,
]


# ============================================================
# 2. READ REAL DATA FROM TRINO / GOLD
# ============================================================

GOLD_QUERY = """
SELECT
    COALESCE(v.title, '') AS title,
    COALESCE(ch.channel_title, '') AS channel_title,
    COALESCE(cat.category_name, 'Unknown') AS category_name,
    v.published_at AS published_at,
    f.engagement_rate AS engagement_rate
FROM delta.gold.fact_video_daily AS f
INNER JOIN delta.gold.dim_video AS v
    ON f.video_id = v.video_id
INNER JOIN delta.gold.dim_channel AS ch
    ON f.channel_id = ch.channel_id
INNER JOIN delta.gold.dim_category AS cat
    ON f.category_id = cat.category_id
WHERE f.engagement_rate IS NOT NULL
  AND v.published_at IS NOT NULL
"""


def fetch_gold_data() -> pd.DataFrame:
    """Fetch Gold rows from Trino. Never replace failures with mock data."""
    print("Connecting to Trino Gold...", flush=True)
    print(
        f"Trino endpoint: {TRINO_HOST}:{TRINO_PORT} | "
        f"catalog={TRINO_CATALOG} | schema={TRINO_SCHEMA}",
        flush=True,
    )

    connection = None
    cursor = None
    try:
        connection = connect(
            host=TRINO_HOST,
            port=TRINO_PORT,
            user=TRINO_USER,
            catalog=TRINO_CATALOG,
            schema=TRINO_SCHEMA,
            http_scheme="http",
        )
        cursor = connection.cursor()
        cursor.execute(GOLD_QUERY)

        rows = cursor.fetchall()
        columns = [column[0] for column in cursor.description]
        result = pd.DataFrame(rows, columns=columns)

        if result.empty:
            raise ValueError("Trino query returned zero rows from Gold.")

        print(f"Rows fetched from Gold: {len(result):,}", flush=True)
        return result
    except Exception as exc:
        raise RuntimeError(
            "Could not retrieve training data from Trino Gold. "
            "Training stopped; no mock data will be generated."
        ) from exc
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            connection.close()


# ============================================================
# 3. CLEAN DATA AND CREATE METADATA FEATURES
# ============================================================


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    required_columns = {
        "title",
        "channel_title",
        "category_name",
        "published_at",
        "engagement_rate",
    }
    missing = required_columns.difference(raw.columns)
    if missing:
        raise ValueError(f"Gold query is missing columns: {sorted(missing)}")

    data = raw.copy()
    data["engagement_rate"] = pd.to_numeric(
        data["engagement_rate"], errors="coerce"
    )
    data["published_at"] = pd.to_datetime(
        data["published_at"], errors="coerce", utc=True
    )

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["engagement_rate", "published_at"])

    if data.empty:
        raise ValueError(
            "No usable Gold rows remain after validating engagement_rate "
            "and published_at."
        )

    for column in ["title", "channel_title", "category_name"]:
        data[column] = data[column].fillna("Unknown").astype(str)

    published = data["published_at"]
    data["published_year"] = published.dt.year.astype("int16")
    data["published_month"] = published.dt.month.astype("int8")
    data["published_dayofweek"] = published.dt.dayofweek.astype("int8")
    data["published_hour"] = published.dt.hour.astype("int8")

    data["title_char_count"] = data["title"].str.len().astype("int32")
    data["title_word_count"] = (
        data["title"].str.split().str.len().fillna(0).astype("int32")
    )
    data["channel_title_char_count"] = (
        data["channel_title"].str.len().astype("int32")
    )

    data = data.reset_index(drop=True)
    print(f"Usable Gold rows: {len(data):,}", flush=True)
    return data


# ============================================================
# 4. BUILD A LEAKAGE-AWARE RANDOM FOREST PIPELINE
# ============================================================


def build_model() -> Pipeline:
    """Preprocess metadata and train a Random Forest classifier."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "title_tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=2500,
                    sublinear_tf=True,
                ),
                "title",
            ),
            (
                "channel_tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=1000,
                    sublinear_tf=True,
                ),
                "channel_title",
            ),
            (
                "category_onehot",
                OneHotEncoder(handle_unknown="ignore"),
                ["category_name"],
            ),
            ("metadata_numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    classifier = RandomForestClassifier(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=2,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


# ============================================================
# 5. TRAIN, EVALUATE, AND TRACK WITH MLFLOW
# ============================================================


def main() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    print(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}", flush=True)
    print(f"MLflow experiment: {MLFLOW_EXPERIMENT}", flush=True)

    data = prepare_data(fetch_gold_data())
    if len(data) < 100:
        raise ValueError(
            f"Only {len(data)} usable rows. At least 100 are required "
            "for this train/test experiment."
        )

    # Split first. Engagement-tier cutoffs are learned only from the train set.
    train_df, test_df = train_test_split(
        data,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    train_rates = train_df["engagement_rate"].astype(float)
    low_threshold = float(train_rates.quantile(1 / 3))
    high_threshold = float(train_rates.quantile(2 / 3))

    if not low_threshold < high_threshold:
        raise ValueError(
            "Could not form three distinct engagement tiers from the "
            "training data. Inspect the engagement_rate distribution."
        )

    def make_tiers(values: pd.Series) -> pd.Series:
        tiers = pd.cut(
            values.astype(float),
            bins=[-np.inf, low_threshold, high_threshold, np.inf],
            labels=CLASS_NAMES,
            include_lowest=True,
            right=True,
        )
        if tiers.isna().any():
            raise ValueError("Some engagement_rate values could not be assigned a tier.")
        return tiers.astype(str)

    y_train = make_tiers(train_df["engagement_rate"])
    y_test = make_tiers(test_df["engagement_rate"])
    X_train = train_df[RAW_FEATURES].copy()
    X_test = test_df[RAW_FEATURES].copy()

    print("\n===== TARGET DEFINITION =====", flush=True)
    print(f"Low tier: engagement_rate <= {low_threshold:.6f}", flush=True)
    print(
        "Medium tier: "
        f"{low_threshold:.6f} < engagement_rate <= {high_threshold:.6f}",
        flush=True,
    )
    print(f"High tier: engagement_rate > {high_threshold:.6f}", flush=True)
    print("\nTraining class distribution:", flush=True)
    print(y_train.value_counts().reindex(CLASS_NAMES).to_string(), flush=True)
    print("\nTest class distribution:", flush=True)
    print(y_test.value_counts().reindex(CLASS_NAMES).to_string(), flush=True)

    model = build_model()
    hyperparameters: dict[str, Any] = {
        "model": "RandomForestClassifier",
        "n_estimators": 120,
        "max_depth": 16,
        "min_samples_leaf": 3,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
        "random_state": RANDOM_STATE,
        "n_jobs": 2,
        "test_size": TEST_SIZE,
        "feature_policy": "metadata_only_no_views_likes_comments",
        "target_definition": "train_set_terciles",
    }

    with mlflow.start_run(run_name="RandomForest_Engagement_Tier") as run:
        mlflow.set_tags(
            {
                "data_source": "Trino Delta Lake Gold",
                "task": "engagement_tier_classification",
                "target": "engagement_rate",
                "leakage_policy": "views_likes_comments_excluded_from_features",
            }
        )
        mlflow.log_params(hyperparameters)
        mlflow.log_param("low_tier_threshold", low_threshold)
        mlflow.log_param("high_tier_threshold", high_threshold)
        mlflow.log_metric("rows_total", len(data))
        mlflow.log_metric("rows_train", len(train_df))
        mlflow.log_metric("rows_test", len(test_df))

        print("\nTraining Random Forest classifier...", flush=True)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_test, predictions)
            ),
            "precision_macro": float(
                precision_score(y_test, predictions, average="macro", zero_division=0)
            ),
            "recall_macro": float(
                recall_score(y_test, predictions, average="macro", zero_division=0)
            ),
            "f1_macro": float(
                f1_score(y_test, predictions, average="macro", zero_division=0)
            ),
            "f1_weighted": float(
                f1_score(y_test, predictions, average="weighted", zero_division=0)
            ),
        }
        mlflow.log_metrics(metrics)

        report = classification_report(
            y_test,
            predictions,
            labels=CLASS_NAMES,
            target_names=CLASS_NAMES,
            zero_division=0,
        )
        matrix = confusion_matrix(y_test, predictions, labels=CLASS_NAMES)

        mlflow.log_text(report, "evaluation/classification_report.txt")
        mlflow.log_dict(
            {
                "labels": CLASS_NAMES,
                "confusion_matrix": matrix.tolist(),
                "target_thresholds": {
                    "low_max": low_threshold,
                    "medium_max": high_threshold,
                },
            },
            "evaluation/evaluation_details.json",
        )

        signature = infer_signature(X_test.head(10), model.predict(X_test.head(10)))
        mlflow.sklearn.log_model(
            sk_model=model,
            name="youtube_engagement_tier_model",
            signature=signature,
            input_example=X_train.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        print("\n===== TEST METRICS =====", flush=True)
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}", flush=True)

        print("\n===== CLASSIFICATION REPORT =====", flush=True)
        print(report, flush=True)
        print(f"MLflow run ID: {run.info.run_id}", flush=True)
        print("Model and evaluation artifacts logged to MLflow.", flush=True)

    print("\nYOUTUBE ENGAGEMENT ML PIPELINE: SUCCESS", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"YOUTUBE ENGAGEMENT ML PIPELINE: FAILED - {exc}", file=sys.stderr)
        raise
