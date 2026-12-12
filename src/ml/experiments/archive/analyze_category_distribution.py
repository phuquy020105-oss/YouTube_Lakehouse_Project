"""Analyze engagement-rate and target-tier distributions by YouTube category.

Uses the same group holdout protocol and training-only tier thresholds as
src.ml.evaluate_group_validation. This script does not train a model and does
not modify Gold data or preprocessing.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.ml.data.load_data import fetch_gold_data
from src.ml.data.preprocessing import (
    CLASS_NAMES,
    RANDOM_STATE,
    get_tier_thresholds,
    make_tiers,
    prepare_data,
)
from src.ml.tracking.mlflow_tracking import configure_mlflow


GROUP_COLUMN = "channel_id"
CATEGORY_COLUMN = "category_name"
EXPERIMENT_NAME = "YouTube_Engagement_Category_Distribution"
OUTPUT_DIR = Path("artifacts/category_distribution_analysis")


def load_same_group_holdout():
    """Recreate the exact first StratifiedGroupKFold holdout."""
    print("\n========== LOAD GOLD DATA ==========")
    data = prepare_data(fetch_gold_data())

    required = {GROUP_COLUMN, CATEGORY_COLUMN, "engagement_rate"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = data.dropna(subset=[GROUP_COLUMN, CATEGORY_COLUMN, "engagement_rate"]).copy()
    data[GROUP_COLUMN] = data[GROUP_COLUMN].astype(str)
    data[CATEGORY_COLUMN] = data[CATEGORY_COLUMN].fillna("Unknown").astype(str)

    # Match evaluate_group_validation.py: full-data terciles are used only
    # to stratify group folds; final Low/Medium/High thresholds are train-only.
    split_low, split_high = get_tier_thresholds(data["engagement_rate"])
    split_labels = make_tiers(data["engagement_rate"], split_low, split_high)

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    splits = list(
        splitter.split(
            np.zeros(len(data)),
            split_labels,
            groups=data[GROUP_COLUMN],
        )
    )
    train_idx, test_idx = splits[0]
    train = data.iloc[train_idx].copy()
    test = data.iloc[test_idx].copy()

    overlap = set(train[GROUP_COLUMN]).intersection(set(test[GROUP_COLUMN]))
    if overlap:
        raise RuntimeError(f"Group leakage detected: {len(overlap)} overlapping channels")

    low_threshold, high_threshold = get_tier_thresholds(train["engagement_rate"])
    train["tier"] = make_tiers(train["engagement_rate"], low_threshold, high_threshold).to_numpy()
    test["tier"] = make_tiers(test["engagement_rate"], low_threshold, high_threshold).to_numpy()
    train["split"] = "Train"
    test["split"] = "Test"

    print(f"Rows: {len(data):,}")
    print(f"Unique channels: {data[GROUP_COLUMN].nunique():,}")
    print(f"Train rows: {len(train):,} | Test rows: {len(test):,}")
    print(f"Channel overlap: {len(overlap)}")
    print(f"Training-only thresholds: Low <= {low_threshold:.6f}; "
          f"Medium <= {high_threshold:.6f}; High > {high_threshold:.6f}")

    return train, test, {
        "rows_total": int(len(data)),
        "rows_train": int(len(train)),
        "rows_test": int(len(test)),
        "channels_total": int(data[GROUP_COLUMN].nunique()),
        "channels_train": int(train[GROUP_COLUMN].nunique()),
        "channels_test": int(test[GROUP_COLUMN].nunique()),
        "channel_overlap": int(len(overlap)),
        "split_stratification_low_threshold": float(split_low),
        "split_stratification_high_threshold": float(split_high),
        "training_only_low_threshold": float(low_threshold),
        "training_only_high_threshold": float(high_threshold),
    }


def build_engagement_stats(combined: pd.DataFrame) -> pd.DataFrame:
    """Summarize engagement-rate distribution by split and category."""
    grouped = combined.groupby(["split", CATEGORY_COLUMN], observed=True)
    stats = grouped.agg(
        video_count=("engagement_rate", "size"),
        channel_count=(GROUP_COLUMN, "nunique"),
        mean_engagement_rate=("engagement_rate", "mean"),
        std_engagement_rate=("engagement_rate", "std"),
        min_engagement_rate=("engagement_rate", "min"),
        median_engagement_rate=("engagement_rate", "median"),
        max_engagement_rate=("engagement_rate", "max"),
    ).reset_index()

    quantiles = (
        grouped["engagement_rate"]
        .quantile([0.25, 0.50, 0.75, 0.90])
        .unstack()
        .rename(columns={0.25: "q25_engagement_rate", 0.50: "q50_engagement_rate",
                         0.75: "q75_engagement_rate", 0.90: "q90_engagement_rate"})
        .reset_index()
    )
    return stats.merge(quantiles, on=["split", CATEGORY_COLUMN], how="left")


def build_tier_distribution(combined: pd.DataFrame) -> pd.DataFrame:
    """Return tier counts and percentages within each split/category."""
    categories = sorted(combined[CATEGORY_COLUMN].dropna().unique().tolist())
    splits = ["Train", "Test"]
    index = pd.MultiIndex.from_product(
        [splits, categories, CLASS_NAMES],
        names=["split", CATEGORY_COLUMN, "tier"],
    )
    counts = (
        combined.groupby(["split", CATEGORY_COLUMN, "tier"], observed=True)
        .size()
        .reindex(index, fill_value=0)
        .rename("video_count")
        .reset_index()
    )
    denominators = counts.groupby(["split", CATEGORY_COLUMN])["video_count"].transform("sum")
    counts["percentage_within_category"] = np.where(
        denominators > 0, counts["video_count"] / denominators * 100.0, 0.0
    )
    return counts


def main() -> None:
    print("\nYOUTUBE ENGAGEMENT CATEGORY DISTRIBUTION ANALYSIS")
    print("Purpose: inspect engagement-rate and tier distributions; no model training")

    configure_mlflow(experiment_name=EXPERIMENT_NAME)
    train, test, metadata = load_same_group_holdout()
    combined = pd.concat([train, test], ignore_index=True)

    engagement_stats = build_engagement_stats(combined)
    tier_distribution = build_tier_distribution(combined)

    print("\n========== ENGAGEMENT RATE BY CATEGORY AND SPLIT ==========")
    display_cols = [
        "split", CATEGORY_COLUMN, "video_count", "channel_count",
        "mean_engagement_rate", "median_engagement_rate", "q25_engagement_rate",
        "q75_engagement_rate", "q90_engagement_rate",
    ]
    print(engagement_stats[display_cols].to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    ))

    print("\n========== TIER DISTRIBUTION WITHIN EACH CATEGORY ==========")
    print(tier_distribution.to_string(
        index=False,
        formatters={"percentage_within_category": lambda value: f"{value:.2f}%"},
    ))

    print("\n========== OVERALL CATEGORY COUNTS ==========")
    overall = (
        combined.groupby(["split", CATEGORY_COLUMN], observed=True)
        .size().rename("video_count").reset_index()
    )
    print(overall.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stats_path = OUTPUT_DIR / "category_engagement_stats.csv"
    tiers_path = OUTPUT_DIR / "category_tier_distribution.csv"
    metadata_path = OUTPUT_DIR / "analysis_metadata.json"
    engagement_stats.to_csv(stats_path, index=False)
    tier_distribution.to_csv(tiers_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name="Category_Engagement_Distribution"):
        mlflow.set_tags({
            "task": "category_engagement_distribution_analysis",
            "evaluation": "same_stratified_group_holdout_as_group_validation",
            "model_training": "not_performed",
        })
        for key, value in metadata.items():
            mlflow.log_param(key, value)
        mlflow.log_artifact(str(stats_path), artifact_path="category_distribution")
        mlflow.log_artifact(str(tiers_path), artifact_path="category_distribution")
        mlflow.log_artifact(str(metadata_path), artifact_path="category_distribution")

    print(f"\nSaved: {stats_path}")
    print(f"Saved: {tiers_path}")
    print(f"Saved: {metadata_path}")
    print("\nCATEGORY DISTRIBUTION ANALYSIS: SUCCESS")


if __name__ == "__main__":
    main()
